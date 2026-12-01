"""v3.0.0 training and calibration for ordered-move / board-history Deep Sets."""
from __future__ import annotations
import argparse
import collections
import gc
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import go_rank_v1 as v1
import go_rank_v2 as v2
import go_rank_features_v3 as f3
from go_rank_model_v3 import RankSetModel

__version__ = '3.0.0'
SEED = 20261109
ART = f3.ART


def gpu_batch(store, indices):
    sequence, boards, numeric = store.fetch(indices)
    return (torch.from_numpy(sequence.astype(np.int32)).cuda(non_blocking=True),
            torch.from_numpy(boards).cuda(non_blocking=True), torch.from_numpy(numeric).cuda(non_blocking=True))


def grouped_games(labels, players, colors, mask):
    groups = collections.defaultdict(list)
    for i in np.flatnonzero(mask):
        groups[(str(players[i]), int(labels[i]), str(colors[i]))].append(int(i))
    return [(label, np.asarray(indices, np.int32)) for (_, label, _), indices in sorted(groups.items()) if len(indices) >= 5]


def sample_queries(groups, epoch, seed=SEED):
    rng = np.random.default_rng(seed + epoch)
    sets = np.full((len(groups), 20), -1, np.int32)
    labels = np.empty(len(groups), np.int64)
    for i, (label, indices) in enumerate(groups):
        sizes = [size for size in (5, 10, 15, 20) if size <= len(indices)]
        number = int(rng.choice(sizes))
        sets[i, :number] = rng.choice(indices, number, replace=False)
        labels[i] = label
    order = rng.permutation(len(groups))
    return sets[order], labels[order]


class QueryEvaluator:
    def __init__(self, sets):
        self.sets = sets
        self.unique = np.unique(sets[sets >= 0])
        self.query_index = torch.from_numpy(np.repeat(np.arange(len(sets)), (sets >= 0).sum(axis=1))).long().cuda()
        self.embedding_index = torch.from_numpy(np.searchsorted(self.unique, sets[sets >= 0])).long().cuda()

    def predict(self, model, store, symmetries=(0,), game_batch=512):
        model.eval()
        predictions = []
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
            for symmetry in symmetries:
                encoded = []
                for start in range(0, len(self.unique), game_batch):
                    batch = gpu_batch(store, self.unique[start:start + game_batch])
                    encoded.append(model.encode_games(*batch, symmetry=symmetry).float().cpu())
                embedding = torch.cat(encoded).cuda()
                probability = []
                # All calibration sets fit comfortably in the aggregation head.
                logits = model.aggregate(embedding[self.embedding_index], self.query_index, len(self.sets))
                probability = logits.float().softmax(dim=1).cpu().numpy()
                predictions.append(probability)
        return np.mean(predictions, axis=0)


def save_checkpoint(path, model, epoch, best, history, optimizer=None, scaler=None):
    checkpoint = {'version': __version__, 'state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                  'epoch': epoch, 'best': best, 'history': history,
                  'seed': SEED, 'architecture': 'temporal64_dilated4 + spatial32_residual3 + numeric96 -> game192 -> mean/std query128'}
    if optimizer is not None:
        checkpoint['optimizer'] = optimizer.state_dict()
        checkpoint['scaler'] = scaler.state_dict()
        checkpoint['torch_rng'] = torch.get_rng_state()
        checkpoint['cuda_rng'] = torch.cuda.get_rng_state()
    temporary = Path(str(path) + '.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = RankSetModel().cuda()
    model.load_state_dict(checkpoint['state_dict'])
    return model, checkpoint


def fit(full=False, max_epochs=60, query_batch=32, max_steps=None):
    ART.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    labels, players, hashes, colors = f3.metadata()
    train, calibration, validation, split = v1.split_players(labels, players, hashes)
    mask = np.ones(len(labels), bool) if full else train
    groups = grouped_games(labels, players, colors, mask)
    store = f3.FeatureStore()
    mean, std = store.numeric_normalization(mask)
    model = RankSetModel(mean, std).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.02)
    scaler = torch.amp.GradScaler('cuda')
    class_counts = np.bincount([label for label, _ in groups], minlength=10)
    class_weight = torch.as_tensor(len(groups) / (10 * class_counts), dtype=torch.float32, device='cuda')
    if not full:
        cal_meta = np.load(v2.ART / 'calibration_meta.npz')
        evaluator = QueryEvaluator(cal_meta['indices'])
    else:
        selected = json.loads((ART / 'selection_v3.json').read_text(encoding='utf-8'))
        max_epochs = selected['neural_epoch']
    best, history = {'score': -1., 'epoch': 0}, []
    used_games = np.zeros(len(labels), bool)
    started = time.time()
    for epoch in range(1, max_epochs + 1):
        epoch_started = time.time()
        model.train()
        query_sets, targets = sample_queries(groups, epoch, SEED + (2000 if full else 0))
        learning_rate = .0008 * (.1 + .9 * .5 * (1 + math.cos(math.pi * min(epoch, 60) / 60))) * min(1., epoch / 2)
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
        sum_loss, seen = 0., 0
        for step, start in enumerate(range(0, len(targets), query_batch)):
            if max_steps is not None and step >= max_steps:
                break
            sets = query_sets[start:start + query_batch]
            truth = torch.from_numpy(targets[start:start + query_batch]).long().cuda()
            indices = sets[sets >= 0]
            used_games[indices] = True
            query_index = torch.from_numpy(np.repeat(np.arange(len(sets)), (sets >= 0).sum(axis=1))).long().cuda()
            batch = gpu_batch(store, indices)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits, game_logits = model(*batch, query_index, len(sets), augment=True)
                loss = nn.functional.cross_entropy(logits, truth, weight=class_weight, label_smoothing=.025)
                loss = loss + .20 * nn.functional.cross_entropy(game_logits, truth[query_index], weight=class_weight, label_smoothing=.025)
                expected_rank = (logits.float().softmax(dim=1) * torch.arange(10, device='cuda')).sum(dim=1)
                loss = loss + .01 * (expected_rank - truth.float()).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            sum_loss += float(loss.detach()) * len(sets)
            seen += len(sets)
            if step and step % 150 == 0:
                v1.log('V3 TRAIN', 'full' if full else 'development', 'epoch', epoch, 'step', step,
                       'loss', round(sum_loss / seen, 4), 'seconds', round(time.time() - epoch_started, 1))
        item = {'epoch': epoch, 'loss': sum_loss / seen, 'learning_rate': learning_rate,
                'training_seconds': round(time.time() - epoch_started, 1), 'query_sets': seen}
        if not full and max_steps is None:
            probability = evaluator.predict(model, store)
            score = v1.competition_score(cal_meta['y'], v1.utility_decision(probability))
            item['calibration_score'] = score
            item['calibration_accuracy'] = float(np.mean(v1.utility_decision(probability) == cal_meta['y']))
            if score > best['score']:
                best = {'score': score, 'epoch': epoch}
                save_checkpoint(ART / 'rank_set_development_v3.pt', model, epoch, best, history + [item])
                np.save(ART / 'calibration_neural_identity_v3.npy', probability)
        history.append(item)
        v1.log('V3 EPOCH', 'full' if full else 'development', item, 'best', best)
        report = {'version': __version__, 'full': full, 'history': history, 'best': best, 'split': split,
                  'source_games': len(labels), 'eligible_player_color_groups': len(groups),
                  'distinct_supervised_games': int(used_games.sum()), 'parameters': sum(parameter.numel() for parameter in model.parameters()),
                  'elapsed_seconds': round(time.time() - started, 1), 'query_batch': query_batch,
                  'peak_cuda_allocated_mb': round(torch.cuda.max_memory_allocated() / 1024**2, 1),
                  'peak_cuda_reserved_mb': round(torch.cuda.max_memory_reserved() / 1024**2, 1)}
        v1.save_json(ART / ('full_fit_progress_v3.json' if full else 'development_progress_v3.json'), report)
        if epoch % 5 == 0:
            save_checkpoint(ART / ('last_full_v3.pt' if full else 'last_development_v3.pt'), model, epoch, best, history, optimizer, scaler)
        if not full and max_steps is None and epoch >= 15 and epoch >= best['epoch'] + 12:
            break
        if max_steps is not None:
            break
    if full:
        save_checkpoint(ART / 'rank_set_final_v3.pt', model, max_epochs, best, history)
    v1.save_json(ART / ('full_fit_report_v3.json' if full else 'training_report_v3.json'), report)
    del model, optimizer, store
    gc.collect()
    torch.cuda.empty_cache()
    return report


def calibration_probability_v2():
    import go_rank_neural_v2 as n2
    import go_rank_patterns_v2 as p2
    from scipy import sparse
    report = json.loads((n2.ART / 'development_report_v2.json').read_text(encoding='utf-8'))
    selected = report['selection']
    group = json.loads((v2.ART / 'development_report_v2.json').read_text(encoding='utf-8'))
    gp = np.mean([np.load(v2.ART / f'{name}_cal_probability.npy') for name in group['selection']['models']], axis=0)
    probability = selected['group'] * v2.temperature(gp, group['selection']['temperature'])
    probability += selected['mlp'] * np.load(n2.ART / 'calibration_mlp_probability.npy')
    pattern_model = np.load(p2.ART / 'pattern_development_v2.npz')
    x = sparse.load_npz(p2.ART / 'calibration_sets_v2.npz')
    probability += selected['patterns'] * p2.softmax(x @ pattern_model['weight'] + pattern_model['bias'])
    return v2.temperature(probability, selected['temperature'])


def select_and_evaluate():
    torch.set_num_threads(6)
    model, checkpoint = load_model(ART / 'rank_set_development_v3.pt')
    store = f3.FeatureStore()
    cal = np.load(v2.ART / 'calibration_meta.npz')
    evaluator = QueryEvaluator(cal['indices'])
    old_probability = calibration_probability_v2()
    neural_probabilities, choices = {}, []
    for symmetries in [(0,), (0, 3), (0, 3, 5, 6)]:
        probability = evaluator.predict(model, store, symmetries)
        key = ','.join(map(str, symmetries))
        neural_probabilities[key] = probability
        for weight in [0., .25, .5, .75, 1.]:
            for temperature in [.6, .8, 1., 1.25]:
                p = v2.temperature((1 - weight) * old_probability + weight * probability, temperature)
                score = v1.competition_score(cal['y'], v1.utility_decision(p))
                choices.append({'neural_weight': weight, 'temperature': temperature,
                                'symmetries': list(symmetries), 'score': score})
    chosen = max(choices, key=lambda item: item['score'])
    np.save(ART / 'calibration_neural_selected_v3.npy', neural_probabilities[','.join(map(str, chosen['symmetries']))])
    selection = {**chosen, 'neural_epoch': checkpoint['epoch'], 'version': __version__,
                 'selection_protocol': 'Checkpoint, TTA and fusion selected on calibration players only. Previously reused validation remains a development audit.'}
    v1.save_json(ART / 'selection_v3.json', selection)
    v1.save_json(ART / 'calibration_grid_v3.json', choices)
    validation = np.load(v2.ART / 'validation_meta.npz')
    evaluator = QueryEvaluator(validation['indices'])
    new_probability = evaluator.predict(model, store, tuple(chosen['symmetries']))
    old_probability = np.load(v1.HERE / 'artifacts_v2.2.0' / 'validation_combined_probability_v2.npy')
    combined = v2.temperature((1 - chosen['neural_weight']) * old_probability + chosen['neural_weight'] * new_probability, chosen['temperature'])
    report = {'version': __version__, 'selection': selection,
              'previous_same_queries': v2.scores(old_probability, validation['y'], validation['indices'], validation['players']),
              'neural_same_queries': v2.scores(new_probability, validation['y'], validation['indices'], validation['players']),
              'combined_same_queries': v2.scores(combined, validation['y'], validation['indices'], validation['players']),
              'user_reported_previous_public_score': .5325532, 'user_reported_rank': '69/102',
              'validation_note': 'These are local development scores, not Public/Private scores; repeated query windows are clustered by player.'}
    np.save(ART / 'validation_neural_probability_v3.npy', new_probability)
    np.save(ART / 'validation_combined_probability_v3.npy', combined)
    v1.save_json(ART / 'development_report_v3.json', report)
    v1.log('V3 FROZEN SELECTION', selection)
    v1.log('V3 PAIRED AUDIT', report['previous_same_queries'], report['combined_same_queries'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['develop', 'select', 'full', 'benchmark'], default='develop')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--query-batch', type=int, default=32)
    args = parser.parse_args()
    if args.mode == 'select':
        select_and_evaluate()
    else:
        fit(full=args.mode == 'full', max_epochs=args.epochs, query_batch=args.query_batch,
            max_steps=10 if args.mode == 'benchmark' else None)


if __name__ == '__main__':
    main()
