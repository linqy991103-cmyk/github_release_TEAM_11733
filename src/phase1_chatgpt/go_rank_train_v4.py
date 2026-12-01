"""v4.0.0: fit conditional policy heads without observed-move input leakage."""
from __future__ import annotations
import argparse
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
import go_rank_positions_v4 as p4
from go_rank_policy_v4 import ConditionalPolicy, FEATURES_PER_POSITION

__version__ = '4.0.0'
SEED = 20261109
MAX_EPOCHS = 12
ART = p4.ART
GAME_FEATURES = FEATURES_PER_POSITION * 2 + p4.SAMPLES * 10


def gpu_batch(store, games, positions):
    board, liberty, attr, context = store.fetch(games, positions)
    return (torch.from_numpy(board).cuda(), torch.from_numpy(liberty).cuda(),
            torch.from_numpy(attr.astype(np.int32)).cuda(), torch.from_numpy(context).cuda())


def summarize(quality):
    return np.concatenate((quality.mean(axis=1), quality.std(axis=1), quality[:, :, 42:52].reshape(len(quality), -1)), axis=1).astype(np.float32)


def extract(model, store, games, position_indices=None, position_batch=1024):
    position_indices = np.arange(p4.SAMPLES) if position_indices is None else np.asarray(position_indices)
    result = np.empty((len(games), len(position_indices), FEATURES_PER_POSITION), np.float32)
    games_per_batch = max(1, position_batch // len(position_indices))
    model.eval()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        for start in range(0, len(games), games_per_batch):
            selected = games[start:start + games_per_batch]
            flat_games = np.repeat(selected, len(position_indices))
            flat_positions = np.tile(position_indices, len(selected))
            _, _, quality, _ = model(*gpu_batch(store, flat_games, flat_positions))
            result[start:start + len(selected)] = quality.float().cpu().numpy().reshape(len(selected), len(position_indices), -1)
    return result


def calibration_metrics(model, store, cal_meta):
    sets = cal_meta['indices']
    games = np.unique(sets[sets >= 0])
    quality = extract(model, store, games, np.arange(0, p4.SAMPLES, 2))
    strength = quality[:, :, 32:42].mean(axis=1)
    log_likelihood = quality[:, :, 42:52].mean(axis=1)
    pooled_strength, pooled_likelihood = [], []
    for indices in sets:
        local = np.searchsorted(games, indices[indices >= 0])
        pooled_strength.append(strength[local].mean(axis=0))
        pooled_likelihood.append(log_likelihood[local].mean(axis=0))
    pooled_strength, pooled_likelihood = np.asarray(pooled_strength), np.asarray(pooled_likelihood)
    best = {'score': -1.}
    for scale in [1., 4., 12.]:
        raw = pooled_likelihood * scale
        policy_probability = np.exp(raw - raw.max(axis=1, keepdims=True))
        policy_probability /= policy_probability.sum(axis=1, keepdims=True)
        for mix in [0., .5, 1.]:
            probability = (1 - mix) * pooled_strength + mix * policy_probability
            score = v1.competition_score(cal_meta['y'], v1.utility_decision(probability))
            if score > best['score']:
                best = {'score': score, 'policy_weight': mix, 'policy_scale': scale}
    return best


def save_model(path, model, epoch, history, best, optimizer=None, scaler=None):
    checkpoint = {'version': __version__, 'epoch': epoch, 'history': history, 'best': best,
                  'state_dict': {name: value.detach().cpu() for name, value in model.state_dict().items()}}
    if optimizer is not None:
        checkpoint.update(optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                          torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    temporary = Path(str(path) + '.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = ConditionalPolicy().cuda()
    model.load_state_dict(checkpoint['state_dict'])
    return model, checkpoint


def fit(full=False, batch_size=1024, epochs=MAX_EPOCHS, benchmark=False):
    ART.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    labels, players, hashes, colors = f3.metadata()
    train, calibration, validation, split = v1.split_players(labels, players, hashes)
    games = np.arange(len(labels)) if full else np.flatnonzero(train)
    store = p4.PositionStore()
    model = ConditionalPolicy().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    scaler = torch.amp.GradScaler('cuda')
    count = np.bincount(labels[games], minlength=10)
    class_weight = torch.tensor(len(games) / (10 * count), dtype=torch.float32, device='cuda')
    if full:
        epochs = json.loads((ART / 'selection_v4.json').read_text(encoding='utf-8'))['policy_epoch']
    else:
        cal_meta = np.load(v2.ART / 'calibration_meta.npz')
    offset = np.random.default_rng(SEED).integers(0, p4.SAMPLES, size=len(labels))
    history, best, total_seen = [], {'score': -1., 'epoch': 0}, 0
    used = np.zeros((len(labels), p4.SAMPLES), bool)
    started = time.time()
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        order = np.random.default_rng(SEED + epoch + (1000 if full else 0)).permutation(games)
        lr = .001 * (.1 + .9 * .5 * (1 + math.cos(math.pi * (epoch - 1) / MAX_EPOCHS)))
        for group in optimizer.param_groups:
            group['lr'] = lr
        sum_loss, sum_policy, sum_rank, seen = 0., 0., 0., 0
        for step, start in enumerate(range(0, len(order), batch_size)):
            if benchmark and step >= 20:
                break
            game_ids = order[start:start + batch_size]
            positions = (offset[game_ids] + epoch - 1) % p4.SAMPLES
            used[game_ids, positions] = True
            truth = torch.from_numpy(labels[game_ids].astype(np.int64)).cuda()
            batch = gpu_batch(store, game_ids, positions)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                log_policy, rank_logits, _, observed = model(*batch, augment=True)
                selected = log_policy[torch.arange(len(truth), device='cuda'), truth, observed]
                policy_loss = (-selected * class_weight[truth]).mean()
                rank_loss = nn.functional.cross_entropy(rank_logits, truth, weight=class_weight, label_smoothing=.02)
                loss = policy_loss + .30 * rank_loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite policy loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            n = len(truth)
            sum_loss += float(loss.detach()) * n
            sum_policy += float(policy_loss.detach()) * n
            sum_rank += float(rank_loss.detach()) * n
            seen += n
            if step and step % 400 == 0:
                v1.log('V4 POLICY STEP', 'full' if full else 'development', 'epoch', epoch, 'step', step,
                       'policy_nll', round(sum_policy / seen, 4), 'seconds', round(time.time() - epoch_start, 1))
        total_seen += seen
        item = {'epoch': epoch, 'loss': sum_loss / seen, 'policy_nll': sum_policy / seen,
                'rank_loss': sum_rank / seen, 'training_positions': seen, 'training_seconds': round(time.time() - epoch_start, 1)}
        if not full and not benchmark and (epoch % 2 == 0 or epoch == epochs):
            metrics = calibration_metrics(model, store, cal_meta)
            item['calibration'] = metrics
            if metrics['score'] > best['score']:
                best = {**metrics, 'epoch': epoch}
                save_model(ART / 'policy_development_v4.pt', model, epoch, history + [item], best)
        history.append(item)
        report = {'version': __version__, 'full': full, 'best': best, 'history': history, 'split': split,
                  'batch_size': batch_size, 'total_position_updates': total_seen, 'distinct_positions_seen': int(used.sum()),
                  'elapsed_seconds': round(time.time() - started, 1),
                  'peak_cuda_allocated_mb': round(torch.cuda.max_memory_allocated() / 1024**2, 1),
                  'peak_cuda_reserved_mb': round(torch.cuda.max_memory_reserved() / 1024**2, 1)}
        v1.save_json(ART / ('policy_full_progress_v4.json' if full else 'policy_progress_v4.json'), report)
        v1.log('V4 POLICY EPOCH', 'full' if full else 'development', item, 'best', best)
        if not benchmark:
            save_model(ART / ('policy_last_full_v4.pt' if full else 'policy_last_development_v4.pt'), model, epoch, history, best, optimizer, scaler)
        if benchmark:
            break
    if full:
        save_model(ART / 'policy_final_v4.pt', model, epochs, history, best)
    v1.save_json(ART / ('policy_full_report_v4.json' if full else 'policy_training_report_v4.json'), report)
    del model, optimizer, store
    gc.collect()
    torch.cuda.empty_cache()
    return report


def encode_all(model, store, destination=None, batch_size=1024):
    count = len(store.boards[0]) if store.test else 1_000_000
    result = np.empty((count, GAME_FEATURES), np.float32) if destination is None else np.lib.format.open_memmap(destination,
        mode='w+', dtype=np.float32, shape=(count, GAME_FEATURES))
    games_per_chunk = 8192
    started = time.time()
    for start in range(0, count, games_per_chunk):
        games = np.arange(start, min(start + games_per_chunk, count))
        quality = extract(model, store, games, position_batch=batch_size)
        result[start:start + len(games)] = summarize(quality)
        if start and start % (8192 * 20) == 0:
            v1.log('V4 QUALITY FEATURES', start, '/', count, 'seconds', round(time.time() - started, 1))
    if destination is not None:
        result.flush()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['develop', 'full', 'benchmark'], default='develop')
    parser.add_argument('--batch-size', type=int, default=1024)
    args = parser.parse_args()
    fit(full=args.mode == 'full', batch_size=args.batch_size, benchmark=args.mode == 'benchmark')
