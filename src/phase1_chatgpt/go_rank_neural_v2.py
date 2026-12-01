"""Go rank v2.2.0: regularized game-set MLP and calibration-only fusion.

Uses the versioned v1 feature extractor and v2 game-set data. All weights are
trained locally from scratch. This script never changes earlier submissions.
"""
from __future__ import annotations
import argparse
import copy
import datetime as dt
import gc
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import torch
from torch import nn
import go_rank_v1 as v1
import go_rank_v2 as v2

__version__ = '2.2.0'
ART = v1.HERE / 'artifacts_v2.2.0'
SEED = 20261109


class SetNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(len(v2.NAMES), 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Dropout(.35), nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Dropout(.25), nn.Linear(128, 10))

    def forward(self, x):
        return self.layers(x)


def normalization(x):
    mean = np.asarray(x.mean(axis=0), np.float32)
    std = np.asarray(x.std(axis=0), np.float32)
    std = np.maximum(std, .01)
    return mean, std


def as_tensor(x, mean, std):
    return torch.from_numpy(np.clip((np.asarray(x) - mean) / std, -8, 8).astype(np.float32)).cuda()


def predict_tensor(model, x):
    model.eval()
    result = []
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        for start in range(0, len(x), 2048):
            result.append(model(x[start:start + 2048]).float().softmax(dim=1).cpu().numpy())
    return np.concatenate(result)


def fit(name, epochs, mean=None, std=None, calibration=True):
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    x, meta = v2.load_sets(name)
    if mean is None:
        mean, std = normalization(x)
    tx = as_tensor(x, mean, std)
    target = torch.as_tensor(meta['y'], dtype=torch.long, device='cuda')
    del x
    gc.collect()
    if calibration:
        cx, cm = v2.load_sets('calibration')
        ctx = as_tensor(cx, mean, std)
        del cx
    counts = np.bincount(meta['y'], minlength=10)
    class_weight = torch.tensor(len(target) / (10 * counts), dtype=torch.float32, device='cuda')
    model = SetNetwork().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.05)
    scaler = torch.amp.GradScaler('cuda')
    # Refit uses the same learning-rate prefix as development even if the
    # selected checkpoint occurs before the maximum epoch count.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=.00005)
    history, best, best_state = [], {'score': -1., 'epoch': 0}, None
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(target), device='cuda')
        sum_loss = 0.
        for start in range(0, len(target), 2048):
            index = permutation[start:start + 2048]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = model(tx[index])
                loss = nn.functional.cross_entropy(logits, target[index], weight=class_weight, label_smoothing=.03)
                # A small ordinal penalty encourages sensible adjacent-rank errors.
                p = logits.float().softmax(dim=1)
                predicted_rank = (p * torch.arange(10, device='cuda')).sum(dim=1)
                loss = loss + .015 * (predicted_rank - target[index].float()).square().mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sum_loss += float(loss.detach()) * len(index)
        scheduler.step()
        item = {'epoch': epoch, 'loss': sum_loss / len(target)}
        if calibration:
            probability = predict_tensor(model, ctx)
            score = v1.competition_score(cm['y'], v1.utility_decision(probability))
            item['calibration_score'] = score
            if score > best['score']:
                best = {'score': score, 'epoch': epoch}
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                np.save(ART / 'calibration_mlp_probability.npy', probability)
        history.append(item)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            v1.log('SET MLP', name, item, 'seconds', round(time.time() - started, 1))
        if calibration and epoch >= best['epoch'] + 25:
            break
    if calibration:
        model.load_state_dict(best_state)
    else:
        best = {'epoch': epochs}
    checkpoint = {'version': __version__, 'state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                  'mean': torch.from_numpy(mean), 'std': torch.from_numpy(std), 'selected': best}
    destination = ART / ('set_mlp_development_v2.pt' if calibration else 'set_mlp_final_v2.pt')
    torch.save(checkpoint, destination)
    del tx, target, model, optimizer
    if calibration:
        del ctx
    torch.cuda.empty_cache()
    gc.collect()
    return best, history


def load_predict(path, x):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    mean, std = checkpoint['mean'].numpy(), checkpoint['std'].numpy()
    model = SetNetwork().cuda()
    model.load_state_dict(checkpoint['state_dict'])
    tensor = as_tensor(x, mean, std)
    probability = predict_tensor(model, tensor)
    del model, tensor
    torch.cuda.empty_cache()
    return probability


def develop():
    ART.mkdir(parents=True, exist_ok=True)
    best, history = fit('train', 100)
    report = {'version': __version__, 'best_mlp': best, 'history': history,
              'protocol': 'MLP epochs and fusion choices selected only on calibration players. Previously used player validation is a development audit, not an untouched external test.'}
    v1.save_json(ART / 'mlp_development_v2.json', report)


def calibrate():
    report = json.loads((ART / 'mlp_development_v2.json').read_text(encoding='utf-8'))
    group = json.loads((v2.ART / 'development_report_v2.json').read_text(encoding='utf-8'))
    cal_meta = np.load(v2.ART / 'calibration_meta.npz')
    group_probability = np.mean([np.load(v2.ART / f'{name}_cal_probability.npy') for name in group['selection']['models']], axis=0)
    group_probability = v2.temperature(group_probability, group['selection']['temperature'])
    probabilities = {'group': group_probability, 'mlp': np.load(ART / 'calibration_mlp_probability.npy')}
    # Include the tactical-pattern branch when its development checkpoint exists.
    import go_rank_patterns_v2 as patterns
    if (patterns.ART / 'pattern_development_v2.npz').exists():
        from scipy import sparse
        checkpoint = np.load(patterns.ART / 'pattern_development_v2.npz')
        cal_x = sparse.load_npz(patterns.ART / 'calibration_sets_v2.npz')
        probabilities['patterns'] = patterns.softmax(cal_x @ checkpoint['weight'] + checkpoint['bias'])
    grid = []
    for pattern_weight in ([0., .25, .5, .75, 1.] if 'patterns' in probabilities else [0.]):
        for mlp_weight in [0., .25, .5, .75, 1.]:
            group_weight = 1. - pattern_weight - mlp_weight
            if group_weight < 0:
                continue
            p = group_weight * probabilities['group'] + mlp_weight * probabilities['mlp']
            if 'patterns' in probabilities:
                p += pattern_weight * probabilities['patterns']
            for temp in [.6, .8, 1., 1.25]:
                score = v1.competition_score(cal_meta['y'], v1.utility_decision(v2.temperature(p, temp)))
                grid.append({'group': group_weight, 'mlp': mlp_weight, 'patterns': pattern_weight,
                             'temperature': temp, 'score': score})
    selected = max(grid, key=lambda candidate: candidate['score'])
    report['selection'], report['calibration_grid'] = selected, grid
    v1.save_json(ART / 'selection_frozen_v2.json', report)
    # Evaluate on development audit players after choices are fixed.
    val_x, val_meta = v2.load_sets('validation')
    val_mlp = load_predict(ART / 'set_mlp_development_v2.pt', val_x)
    np.save(ART / 'validation_mlp_probability.npy', val_mlp)
    p = selected['group'] * np.load(v2.ART / 'validation_v2_probability.npy') + selected['mlp'] * val_mlp
    if selected['patterns']:
        from scipy import sparse
        checkpoint = np.load(patterns.ART / 'pattern_development_v2.npz')
        val = sparse.load_npz(patterns.ART / 'validation_sets_v2.npz')
        p += selected['patterns'] * patterns.softmax(val @ checkpoint['weight'] + checkpoint['bias'])
    p = v2.temperature(p, selected['temperature'])
    report['validation_mlp'] = v2.scores(val_mlp, val_meta['y'], val_meta['indices'], val_meta['players'])
    report['validation_combined'] = v2.scores(p, val_meta['y'], val_meta['indices'], val_meta['players'])
    report['validation_v1_same_queries'] = group['validation_v1_same_queries']
    report['validation_group_only'] = group['validation_v2']
    v1.save_json(ART / 'development_report_v2.json', report)
    np.save(ART / 'validation_combined_probability_v2.npy', p)
    v1.log('SELECTED ENSEMBLE', selected, report['validation_combined'])


def fit_full():
    report = json.loads((ART / 'development_report_v2.json').read_text(encoding='utf-8'))
    if report['selection']['mlp']:
        best, history = fit('full', report['best_mlp']['epoch'], calibration=False)
        report['full_fit_mlp'] = {'epochs': best['epoch'], 'history': history}
        v1.save_json(ART / 'development_report_v2.json', report)


def predict():
    report = json.loads((ART / 'development_report_v2.json').read_text(encoding='utf-8'))
    selected = report['selection']
    group = np.load(v2.ART / 'test_predictions_v2.npz')
    probability = selected['group'] * group['probability']
    models = []
    if selected['mlp']:
        path = ART / 'set_mlp_final_v2.pt'
        probability += selected['mlp'] * load_predict(path, group['set_features'])
        models.append({'file': str(path), 'sha256': v1.file_sha(path)})
    if selected['patterns']:
        import go_rank_patterns_v2 as patterns
        pattern = np.load(patterns.ART / 'test_predictions_v2.npz')
        if not np.array_equal(pattern['question_id'], group['question_id']):
            raise ValueError('Question IDs differ between models')
        probability += selected['patterns'] * pattern['pattern_probability']
        models.append({'file': str(patterns.ART / 'pattern_final_v2.npz'),
                       'sha256': v1.file_sha(patterns.ART / 'pattern_final_v2.npz')})
    probability = v2.temperature(probability, selected['temperature'])
    prediction = v1.utility_decision(probability)
    lookup = {key: v1.RANKS[label] for key, label in zip(group['question_id'], prediction)}
    stamp = dt.datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    path = v1.SUBMIT / f'submission_rank_v{__version__}_{stamp}.csv'
    import csv
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['question_id', 'pred_rank'], lineterminator='\n')
        writer.writeheader()
        writer.writerows({'question_id': row['question_id'], 'pred_rank': lookup[row['question_id']]} for row in v1.rows(v1.TEST / 'sample_submission_rank.csv'))
    result = {'version': __version__, 'submission': str(path), 'checks': v1.check_submission(path, v1.TEST),
              'selection': selected, 'models': models, 'source_sha256': v1.file_sha(__file__)}
    np.savez_compressed(ART / 'test_predictions_v2.npz', question_id=group['question_id'], probability=probability, prediction=prediction)
    v1.save_json(ART / 'submission_report_v2.json', result)
    v1.log('FINAL ENSEMBLE SUBMISSION', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['develop', 'calibrate', 'fit', 'predict'], default='develop')
    args = parser.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    globals()[{'develop': 'develop', 'calibrate': 'calibrate', 'fit': 'fit_full', 'predict': 'predict'}[args.mode]]()


if __name__ == '__main__':
    main()
