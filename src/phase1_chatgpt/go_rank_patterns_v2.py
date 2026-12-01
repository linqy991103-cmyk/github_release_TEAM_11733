"""Go rank v2.1.0: local tactical-pattern and opening distributions.

Independent implementation; only the supplied rank-prediction training files
are used. Player IDs form train/query groups, never classifier inputs.
"""
from __future__ import annotations
import argparse
import collections
import concurrent.futures
import datetime as dt
import gc
import json
import os
import time
from pathlib import Path
from zoneinfo import ZoneInfo
os.environ.setdefault('OMP_NUM_THREADS', '6')
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from numba import njit
import go_rank_v1 as v1
import go_rank_v2 as v2

__version__ = '2.1.0'
ART = v1.HERE / 'artifacts_v2.1.0'
DIM = 262144
SEED = 20261109


@njit(cache=True)
def hashed(typ, a, b=0):
    value = np.uint64(typ * 1000000007 + a * 9176 + b * 104729 + 12345)
    value = ((value ^ (value >> 16)) * np.uint64(2246822519)) & np.uint64(0xffffffff)
    value = ((value ^ (value >> 13)) * np.uint64(3266489917)) & np.uint64(0xffffffff)
    return int((value ^ (value >> 16)) & (DIM - 1))


@njit(cache=True)
def canonical_pattern(board, x, y, color):
    codes = np.zeros(8, np.int64)
    for transform in range(8):
        code = 0
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue
                tx, ty = dx, dy
                if transform & 1:
                    tx = -tx
                if transform & 2:
                    ty = -ty
                if transform & 4:
                    tx, ty = ty, tx
                nx, ny = x + tx, y + ty
                if nx < 0 or nx >= 19 or ny < 0 or ny >= 19:
                    value = 3
                else:
                    stone = board[nx * 19 + ny]
                    value = 0 if stone == 0 else 1 if stone == color else 2
                code = code * 4 + value
        codes[transform] = code
    return codes.min()


@njit(cache=True)
def tokenize(moves, target):
    indices = np.empty(len(moves) * 9 + 100, np.int32)
    values = np.empty(len(indices), np.float32)
    stages_out = np.full(len(indices), -1, np.int8)
    counts = np.zeros(4, np.int32)
    board = np.zeros(361, np.int8)
    previous = np.full((3, 2), -1, np.int16)
    last_x, last_y = -1, -1
    cursor, own_count = 0, 0
    first_x, first_y = 3, 3
    for i in range(len(moves)):
        if moves[i, 1] >= 0:
            first_x, first_y = moves[i, 1], moves[i, 2]
            break
    flip_x, flip_y = first_x > 9, first_y > 9
    first_x = 18 - first_x if flip_x else first_x
    first_y = 18 - first_y if flip_y else first_y
    swap = first_x > first_y
    for i in range(len(moves)):
        color, x, y = moves[i, 0], moves[i, 1], moves[i, 2]
        stage = 0 if i < 40 else 1 if i < 100 else 2 if i < 180 else 3
        if color == target:
            counts[stage] += 1
        if x < 0:
            if color == target:
                indices[cursor], values[cursor], stages_out[cursor] = hashed(10 + stage, 99), 1., stage
                cursor += 1
                own_count += 1
            last_x, last_y = -1, -1
            continue
        point = x * 19 + y
        if color == target:
            indices[cursor], values[cursor], stages_out[cursor] = hashed(20 + stage, canonical_pattern(board, x, y, color)), 1., stage
            cursor += 1
            if own_count < 24:
                cx, cy = (18 - x if flip_x else x), (18 - y if flip_y else y)
                if swap:
                    cx, cy = cy, cx
                indices[cursor], values[cursor] = hashed(40 + own_count, cx * 19 + cy), 0.5
                cursor += 1
            if previous[color, 0] >= 0:
                dx, dy = abs(x - previous[color, 0]), abs(y - previous[color, 1])
                a, b = min(dx, dy), max(dx, dy)
                indices[cursor], values[cursor], stages_out[cursor] = hashed(70 + stage, a * 19 + b), 1., stage
                cursor += 1
            if last_x >= 0:
                dx, dy = abs(x - last_x), abs(y - last_y)
                a, b = min(dx, dy), max(dx, dy)
                indices[cursor], values[cursor], stages_out[cursor] = hashed(80 + stage, a * 19 + b), 1., stage
                cursor += 1
            own_near, opp_near, own_adj, opp_adj = 0, 0, 0, 0
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    nx, ny = x + dx, y + dy
                    if nx < 0 or nx >= 19 or ny < 0 or ny >= 19 or (dx == 0 and dy == 0):
                        continue
                    value = board[nx * 19 + ny]
                    own_near += int(value == color)
                    opp_near += int(value == 3 - color)
                    if abs(dx) + abs(dy) == 1:
                        own_adj += int(value == color)
                        opp_adj += int(value == 3 - color)
            indices[cursor], values[cursor], stages_out[cursor] = hashed(90 + stage, own_near * 25 + opp_near), 1., stage
            cursor += 1
            indices[cursor], values[cursor], stages_out[cursor] = hashed(100 + stage, own_adj * 5 + opp_adj), 1., stage
            cursor += 1
        captured = 0
        if board[point] == 0:
            board[point] = color
            for direction in range(4):
                nx = x + (1 if direction == 0 else -1 if direction == 1 else 0)
                ny = y + (1 if direction == 2 else -1 if direction == 3 else 0)
                if nx < 0 or nx >= 19 or ny < 0 or ny >= 19:
                    continue
                nb = nx * 19 + ny
                if board[nb] == 3 - color:
                    liberties, stones, size = v1.group_info(board, nb, 1)
                    if liberties == 0:
                        captured += size
                        for j in range(size):
                            board[stones[j]] = 0
            if color == target:
                liberty, stones, size = v1.group_info(board, point, 6)
                indices[cursor], values[cursor], stages_out[cursor] = hashed(110 + stage, liberty), 1., stage
                cursor += 1
                indices[cursor], values[cursor], stages_out[cursor] = hashed(120 + stage, min(captured, 12)), 1., stage
                cursor += 1
        if color == target:
            own_count += 1
        previous[color, 0], previous[color, 1] = x, y
        last_x, last_y = x, y
    for j in range(cursor):
        if stages_out[j] >= 0:
            values[j] /= max(1, counts[stages_out[j]])
    return indices[:cursor], values[:cursor]


def game_features(sgf, color):
    parsed = v1.MOVE.findall(sgf)
    moves = np.empty((len(parsed), 3), np.int16)
    for i, (side, xy) in enumerate(parsed):
        if xy in ('', 'tt'):
            x = y = -1
        elif len(xy) == 2 and all('a' <= char <= 's' for char in xy):
            x, y = ord(xy[0]) - 97, ord(xy[1]) - 97
        else:
            raise ValueError(f'Invalid coordinate {xy!r}')
        moves[i] = (1 if side == 'B' else 2, x, y)
    return tokenize(moves, 1 if color == 'B' else 2)


def prepare_one(path):
    path = Path(path)
    destination = ART / 'cache' / f'{path.stem}_patterns_v2.npz'
    if destination.exists():
        return str(destination)
    start = time.time()
    indptr, indices, values = [0], [], []
    for row in v1.rows(path):
        idx, val = game_features(row['sgf_content'], row['color'])
        indices.append(idx)
        values.append(val)
        indptr.append(indptr[-1] + len(idx))
    matrix = sparse.csr_matrix((np.concatenate(values), np.concatenate(indices), np.asarray(indptr)),
                               shape=(len(indices), DIM), dtype=np.float32)
    del indices, values
    matrix.sum_duplicates()
    matrix.data = np.sqrt(matrix.data)
    matrix = normalize(matrix, copy=False).tocsr()
    sparse.save_npz(destination, matrix)
    v1.log('PATTERNS', path.name, matrix.shape, 'nonzero', matrix.nnz, 'seconds', round(time.time() - start, 2))
    return str(destination)


def prepare(workers=2):
    (ART / 'cache').mkdir(parents=True, exist_ok=True)
    game_features('(;SZ[19]HD[0];B[dd];W[pd])', 'B')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        files = list(pool.map(prepare_one, [v1.TRAIN / f'train_{rank}.csv' for rank in v1.RANKS]))
    matrix = sparse.vstack([sparse.load_npz(file) for file in files], format='csr')
    # IDF statistics are fitted on training-query source games only.
    meta = np.load(v2.ART / 'train_meta.npz')
    source_indices = np.unique(meta['indices'][meta['indices'] >= 0])
    frequency = np.bincount(matrix[source_indices].indices, minlength=DIM)
    idf = np.log(1 + len(source_indices) / (1 + frequency)).astype(np.float32)
    idf = np.minimum(idf, 8.)
    np.save(ART / 'development_idf_v2.npy', idf)
    for name in ['train', 'calibration', 'validation']:
        destination = ART / f'{name}_sets_v2.npz'
        if destination.exists():
            continue
        meta = np.load(v2.ART / f'{name}_meta.npz')
        pooled = pool_games(matrix, meta['indices'], idf)
        sparse.save_npz(destination, pooled)
        v1.log('POOLED PATTERNS', name, pooled.shape, pooled.nnz)
    v1.save_json(ART / 'feature_audit_v2.json', {'version': __version__, 'games': matrix.shape[0],
        'features': DIM, 'nonzero': matrix.nnz, 'training_only_idf_games': len(source_indices),
        'rank_order': v1.RANKS, 'training_files': [str(v1.TRAIN / f'train_{rank}.csv') for rank in v1.RANKS]})


def pool_games(matrix, sets, idf):
    lengths = (sets >= 0).sum(axis=1)
    rr = np.repeat(np.arange(len(sets)), lengths)
    cc = sets[sets >= 0]
    vv = np.repeat(1. / lengths, lengths).astype(np.float32)
    pool = sparse.csr_matrix((vv, (rr, cc)), shape=(len(sets), matrix.shape[0]))
    result = (pool @ matrix).tocsr()
    result.data *= idf[result.indices]
    return normalize(result, copy=False).tocsr()


def to_torch_csr(matrix, device='cuda'):
    import torch
    return torch.sparse_csr_tensor(torch.from_numpy(matrix.indptr.astype(np.int32)).to(device),
        torch.from_numpy(matrix.indices.astype(np.int32)).to(device),
        torch.from_numpy(matrix.data).to(device), size=matrix.shape, device=device)


def fit_linear(x, y, epochs, callback=None, seed=SEED):
    import torch
    torch.set_num_threads(6)
    torch.manual_seed(seed)
    target = torch.as_tensor(y, dtype=torch.long, device='cuda')
    weight = torch.nn.Parameter(torch.zeros((DIM, 10), device='cuda'))
    bias = torch.nn.Parameter(torch.zeros(10, device='cuda'))
    optimizer = torch.optim.AdamW([weight, bias], lr=0.10, weight_decay=0.02)
    counts = np.bincount(y, minlength=10)
    class_weight = torch.tensor(len(y) / (10 * counts), dtype=torch.float32, device='cuda')
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.
        # Accumulate the exact full-query weighted gradient in bounded chunks.
        # A full 191-million-entry CSR backward pass can exceed 10 GB VRAM.
        # Class weights sum to len(y), so reduction='sum'/len(y) preserves the
        # original full-batch objective and one optimizer step per epoch.
        for start in range(0, len(y), 4096):
            tx = to_torch_csr(x[start:start + 4096])
            logits = torch.sparse.mm(tx, weight) + bias
            loss = torch.nn.functional.cross_entropy(logits, target[start:start + 4096],
                weight=class_weight, reduction='sum') / len(y)
            loss.backward()
            total_loss += float(loss.detach().cpu())
            del tx, logits, loss
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            info = {'epoch': epoch, 'loss': total_loss, 'seconds': round(time.time() - started, 1)}
            if callback:
                info.update(callback(weight, bias, epoch))
            history.append(info)
            v1.log('PATTERN FIT', info)
    return weight.detach().cpu().numpy(), bias.detach().cpu().numpy(), history


def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    probability = np.exp(logits)
    return probability / probability.sum(axis=1, keepdims=True)


def develop():
    import torch
    x = sparse.load_npz(ART / 'train_sets_v2.npz')
    cal = sparse.load_npz(ART / 'calibration_sets_v2.npz')
    meta = np.load(v2.ART / 'train_meta.npz')
    cal_meta = np.load(v2.ART / 'calibration_meta.npz')
    best = {'score': -1.}
    best_parameters = None
    def callback(weight, bias, epoch):
        nonlocal best_parameters
        logits = cal @ weight.detach().cpu().numpy() + bias.detach().cpu().numpy()
        probability = softmax(logits)
        score = v1.competition_score(cal_meta['y'], v1.utility_decision(probability))
        if score > best['score']:
            best.update(score=score, epoch=epoch)
            best_parameters = (weight.detach().cpu().numpy().copy(), bias.detach().cpu().numpy().copy())
            np.savez_compressed(ART / 'pattern_development_checkpoint_v2.npz',
                weight=best_parameters[0], bias=best_parameters[1], epochs=np.array(epoch))
        v1.save_json(ART / 'pattern_progress_v2.json', {'epoch': epoch, 'score': score, 'best': best})
        return {'calibration_score': score}
    _, _, history = fit_linear(x, meta['y'], 180, callback)
    weight, bias = best_parameters
    np.savez_compressed(ART / 'pattern_development_v2.npz', weight=weight, bias=bias,
                        version=np.array(__version__), epochs=np.array(best['epoch']))
    cal_probability = softmax(cal @ weight + bias)
    # Select fusion with the previously frozen game-set ensemble on calibration.
    group_report = json.loads((v2.ART / 'development_report_v2.json').read_text(encoding='utf-8'))
    group_probability = np.mean([np.load(v2.ART / f'{name}_cal_probability.npy') for name in group_report['selection']['models']], axis=0)
    group_probability = v2.temperature(group_probability, group_report['selection']['temperature'])
    grid = []
    for mix in (0., .25, .5, .75, 1.):
        for temp in (.6, .8, 1., 1.25):
            combined = v2.temperature((1 - mix) * group_probability + mix * cal_probability, temp)
            score = v1.competition_score(cal_meta['y'], v1.utility_decision(combined))
            grid.append({'pattern_weight': mix, 'temperature': temp, 'score': score})
    selected = max(grid, key=lambda trial: trial['score'])
    report = {'version': __version__, 'selected_epoch': best, 'history': history,
              'calibration_grid': grid, 'selection': selected,
              'protocol': 'Patterns and fusion are selected only on calibration players; same player-disjoint validation as v2.0 is reported after freezing. This development audit has been reused across versions.'}
    v1.save_json(ART / 'selection_frozen_v2.json', report)
    del x, cal
    torch.cuda.empty_cache()
    gc.collect()
    val_meta = np.load(v2.ART / 'validation_meta.npz')
    val = sparse.load_npz(ART / 'validation_sets_v2.npz')
    val_probability = softmax(val @ weight + bias)
    group_val = np.load(v2.ART / 'validation_v2_probability.npy')
    combined = v2.temperature((1 - selected['pattern_weight']) * group_val + selected['pattern_weight'] * val_probability,
                              selected['temperature'])
    report['validation_pattern'] = v2.scores(val_probability, val_meta['y'], val_meta['indices'], val_meta['players'])
    report['validation_combined'] = v2.scores(combined, val_meta['y'], val_meta['indices'], val_meta['players'])
    report['validation_group_only'] = group_report['validation_v2']
    np.save(ART / 'validation_combined_probability_v2.npy', combined)
    v1.save_json(ART / 'development_report_v2.json', report)
    v1.log('PATTERN FINAL AUDIT', report['selection'], report['validation_combined'])


def fit_full(force=False):
    report = json.loads((ART / 'development_report_v2.json').read_text(encoding='utf-8'))
    if report['selection']['pattern_weight'] == 0 and not force:
        v1.log('Pattern branch rejected by calibration; use v2.0.0')
        return
    matrix = sparse.vstack([sparse.load_npz(ART / 'cache' / f'train_{rank}_patterns_v2.npz') for rank in v1.RANKS], format='csr')
    frequency = np.bincount(matrix.indices, minlength=DIM)
    idf = np.minimum(np.log(1 + len(matrix.indptr[:-1]) / (1 + frequency)), 8.).astype(np.float32)
    np.save(ART / 'final_idf_v2.npy', idf)
    meta = np.load(v2.ART / 'full_meta.npz')
    pooled = pool_games(matrix, meta['indices'], idf)
    del matrix
    gc.collect()
    weight, bias, history = fit_linear(pooled, meta['y'], report['selected_epoch']['epoch'])
    np.savez_compressed(ART / 'pattern_final_v2.npz', weight=weight, bias=bias, idf=idf,
                        version=np.array(__version__), epochs=np.array(report['selected_epoch']['epoch']))
    report['full_fit'] = {'games': 1_000_000, 'query_sets': pooled.shape[0], 'history': history}
    v1.save_json(ART / 'development_report_v2.json', report)


def pattern_test_probabilities():
    """Recompute test probabilities from the saved pattern model and SGFs."""
    model = np.load(ART / 'pattern_final_v2.npz')
    dictionaries, records, slices = [], [], []
    all_idx, all_val, indptr = [], [], [0]
    for split in ['public', 'private']:
        for row in v1.rows(v1.TEST / f'rank_prediction_test_{split}.csv'):
            start = len(indptr) - 1
            for i in range(1, int(row['num_games']) + 1):
                idx, val = game_features(row[f'sgf_{i}'], row[f'color_{i}'])
                all_idx.append(idx)
                all_val.append(val)
                indptr.append(indptr[-1] + len(idx))
            records.append(row['question_id'])
            slices.append((start, len(indptr) - 1))
    x = sparse.csr_matrix((np.concatenate(all_val), np.concatenate(all_idx), np.asarray(indptr)), shape=(len(indptr) - 1, DIM))
    x.sum_duplicates()
    x.data = np.sqrt(x.data)
    x = normalize(x, copy=False).tocsr()
    sets = np.full((len(slices), 20), -1, np.int32)
    for i, (start, end) in enumerate(slices):
        sets[i, :end - start] = np.arange(start, end)
    pooled = pool_games(x, sets, model['idf'])
    pattern_prob = softmax(pooled @ model['weight'] + model['bias'])
    return records, pattern_prob


def predict(force=False):
    report = json.loads((ART / 'development_report_v2.json').read_text(encoding='utf-8'))
    if report['selection']['pattern_weight'] == 0 and not force:
        return
    records, pattern_prob = pattern_test_probabilities()
    group = np.load(v2.ART / 'test_predictions_v2.npz')
    if records != group['question_id'].tolist():
        raise ValueError('Model prediction order mismatch')
    mix = report['selection']['pattern_weight']
    combined = v2.temperature((1 - mix) * group['probability'] + mix * pattern_prob, report['selection']['temperature'])
    prediction = v1.utility_decision(combined)
    lookup = {key: v1.RANKS[label] for key, label in zip(records, prediction)}
    stamp = dt.datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    path = v1.SUBMIT / f'submission_rank_v{__version__}_{stamp}.csv'
    import csv
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['question_id', 'pred_rank'], lineterminator='\n')
        writer.writeheader()
        writer.writerows({'question_id': row['question_id'], 'pred_rank': lookup[row['question_id']]} for row in v1.rows(v1.TEST / 'sample_submission_rank.csv'))
    result = {'version': __version__, 'submission': str(path), 'checks': v1.check_submission(path, v1.TEST),
              'selection': report['selection'], 'model_sha256': v1.file_sha(ART / 'pattern_final_v2.npz'),
              'source_sha256': v1.file_sha(__file__)}
    np.savez_compressed(ART / 'test_predictions_v2.npz', probability=combined, pattern_probability=pattern_prob,
                        question_id=np.array(records), prediction=prediction)
    v1.save_json(ART / 'submission_report_v2.json', result)
    v1.log('NEW SUBMISSION', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['all', 'prepare', 'develop', 'fit', 'predict'], default='all')
    parser.add_argument('--force', action='store_true', help='Fit/predict a pattern branch selected by a later ensemble')
    args = parser.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    if args.mode in ['all', 'prepare']:
        prepare()
    if args.mode in ['all', 'develop']:
        develop()
    if args.mode in ['all', 'fit']:
        fit_full(force=args.force)
    if args.mode in ['all', 'predict']:
        predict(force=args.force)


if __name__ == '__main__':
    main()
