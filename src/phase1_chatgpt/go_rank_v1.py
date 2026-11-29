"""AI CUP 2026 Task 2, Go playing-strength prediction, version 1.0.0.

SGF geometry and legal-board statistics -> CatBoost multiclass -> game-set
aggregation -> competition expected-utility decision. No player/game IDs are
model features. Only the supplied training corpus is used for model fitting.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault('OMP_NUM_THREADS', '8')
import numpy as np
from numba import njit

__version__ = '1.0.0'
SEED = 20261109
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
TRAIN = ROOT / 'Data_set' / '棋力預測' / 'train'
TEST = ROOT / 'Data_set' / '棋力預測' / 'test'
SUBMIT = HERE.parent / 'summit'
ARTIFACT = HERE / 'artifacts_v1.0.0'
RANKS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
MOVE = re.compile(r';([BW])\[([a-z]*)\]')
SIZE = re.compile(r'SZ\[(\d+)\]')
HANDICAP = re.compile(r'(?:HD|HA)\[(\d+)\]')
N_STATS = 35
N_OPEN = 16
N_FEATURES = 8 + 2 * N_OPEN * 4 + 2 * 4 * N_STATS


def log(*args):
    print(dt.datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds'), *args, flush=True)


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def feature_names():
    names = ['moves', 'target_color', 'handicap', 'own_moves', 'opponent_moves',
             'own_passes', 'opponent_passes', 'invalid_board_moves']
    for side in ['own', 'opponent']:
        for i in range(N_OPEN):
            names += [f'{side}_opening_{i}_{s}' for s in ['edge_min', 'edge_max', 'reply_distance', 'self_distance']]
    stats = ([f'edge_{i}' for i in range(9)]
             + [f'reply_distance_{i}' for i in range(4)]
             + [f'self_distance_{i}' for i in range(4)]
             + ['own_adjacent', 'opponent_adjacent', 'own_diagonal', 'opponent_diagonal',
                'capture_events', 'captured_stones', 'liberty_1', 'liberty_2', 'liberty_3_to_5',
                'liberty_6_plus', 'opponent_atari_neighbors', 'pass', 'edge_mean', 'edge_square',
                'reply_mean', 'self_mean', 'valid_coordinate', 'move_count'])
    assert len(stats) == N_STATS
    for side in ['own', 'opponent']:
        for stage in range(4):
            names += [f'{side}_stage_{stage}_{s}' for s in stats]
    assert len(names) == N_FEATURES
    return names


@njit(cache=True)
def group_info(board, start, cap):
    """Return capped liberties and a complete group only when cap not reached."""
    seen = np.zeros(361, np.uint8)
    seen_lib = np.zeros(361, np.uint8)
    stack = np.empty(361, np.int16)
    stones = np.empty(361, np.int16)
    stack[0] = start
    seen[start] = 1
    top, size, liberties = 1, 0, 0
    color = board[start]
    while top:
        top -= 1
        point = stack[top]
        stones[size] = point
        size += 1
        x, y = point // 19, point % 19
        for direction in range(4):
            nx = x + (1 if direction == 0 else -1 if direction == 1 else 0)
            ny = y + (1 if direction == 2 else -1 if direction == 3 else 0)
            if nx < 0 or nx >= 19 or ny < 0 or ny >= 19:
                continue
            nb = nx * 19 + ny
            if board[nb] == 0 and seen_lib[nb] == 0:
                liberties += 1
                seen_lib[nb] = 1
                if liberties >= cap:
                    return liberties, stones, size
            elif board[nb] == color and seen[nb] == 0:
                stack[top] = nb
                top += 1
                seen[nb] = 1
    return liberties, stones, size


@njit(cache=True)
def _features(moves, target, handicap):
    result = np.zeros(N_FEATURES, np.float32)
    result[0], result[1], result[2] = len(moves), target - 1, handicap
    # Missing opening positions have a distinct sentinel.
    result[8:8 + 2 * N_OPEN * 4] = -1
    board = np.zeros(361, np.int8)
    previous = np.full((3, 2), -1, np.int16)
    counts = np.zeros(3, np.int32)
    prev_x, prev_y = -1, -1
    for i in range(len(moves)):
        color, x, y = moves[i, 0], moves[i, 1], moves[i, 2]
        side = 0 if color == target else 1
        stage = 0 if i < 40 else 1 if i < 100 else 2 if i < 180 else 3
        offset = 8 + 2 * N_OPEN * 4 + (side * 4 + stage) * N_STATS
        result[3 + side] += 1
        result[offset + 34] += 1
        if x < 0 or y < 0:
            result[5 + side] += 1
            result[offset + 28] += 1
            counts[color] += 1
            prev_x, prev_y = -1, -1
            continue
        edge_x, edge_y = min(x, 18 - x), min(y, 18 - y)
        edge_min, edge_max = min(edge_x, edge_y), max(edge_x, edge_y)
        reply = abs(x - prev_x) + abs(y - prev_y) if prev_x >= 0 else -1
        self_dist = abs(x - previous[color, 0]) + abs(y - previous[color, 1]) if previous[color, 0] >= 0 else -1
        if counts[color] < N_OPEN:
            index = 8 + (side * N_OPEN + counts[color]) * 4
            result[index:index + 4] = np.array([edge_min, edge_max, reply, self_dist], dtype=np.float32)
        result[offset + edge_min] += 1
        if reply >= 0:
            bucket = 0 if reply <= 2 else 1 if reply <= 5 else 2 if reply <= 10 else 3
            result[offset + 9 + bucket] += 1
            result[offset + 31] += reply
        if self_dist >= 0:
            bucket = 0 if self_dist <= 2 else 1 if self_dist <= 5 else 2 if self_dist <= 10 else 3
            result[offset + 13 + bucket] += 1
            result[offset + 32] += self_dist
        result[offset + 29] += edge_min
        result[offset + 30] += edge_min * edge_min
        result[offset + 33] += 1
        point = x * 19 + y
        if board[point] != 0:
            result[7] += 1
            # Preserve move geometry but do not overwrite an occupied stone.
        else:
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if nx < 0 or nx >= 19 or ny < 0 or ny >= 19:
                        continue
                    value = board[nx * 19 + ny]
                    if value:
                        diagonal = 0 if abs(dx) + abs(dy) == 1 else 2
                        result[offset + 17 + diagonal + (0 if value == color else 1)] += 1
            board[point] = color
            captured = 0
            for direction in range(4):
                nx = x + (1 if direction == 0 else -1 if direction == 1 else 0)
                ny = y + (1 if direction == 2 else -1 if direction == 3 else 0)
                if nx < 0 or nx >= 19 or ny < 0 or ny >= 19:
                    continue
                nb = nx * 19 + ny
                if board[nb] == 3 - color:
                    liberties, stones, size = group_info(board, nb, 2)
                    if liberties == 0:
                        captured += size
                        for j in range(size):
                            board[stones[j]] = 0
                    elif liberties == 1:
                        result[offset + 27] += 1
            if captured:
                result[offset + 21] += 1
                result[offset + 22] += captured
            liberties, stones, size = group_info(board, point, 6)
            bucket = 0 if liberties <= 1 else 1 if liberties == 2 else 2 if liberties <= 5 else 3
            result[offset + 23 + bucket] += 1
            if liberties == 0:
                result[7] += 1
                for j in range(size):
                    board[stones[j]] = 0
        previous[color, 0], previous[color, 1] = x, y
        prev_x, prev_y = x, y
        counts[color] += 1
    for side in range(2):
        for stage in range(4):
            offset = 8 + 2 * N_OPEN * 4 + (side * 4 + stage) * N_STATS
            count = result[offset + 34]
            if count:
                for j in range(34):
                    result[offset + j] /= count
    return result


def features(sgf, color):
    if color not in ('B', 'W'):
        raise ValueError(f'Invalid target color: {color}')
    size = SIZE.search(sgf)
    if size is None or int(size.group(1)) != 19:
        raise ValueError('This version requires 19x19 SGF')
    if re.search(r'\b(?:AB|AW)\[', sgf):
        raise ValueError('Setup-stone SGFs require an explicit parser extension')
    parsed = MOVE.findall(sgf)
    if not parsed:
        raise ValueError('No moves in SGF')
    array = np.empty((len(parsed), 3), np.int16)
    for i, (side, xy) in enumerate(parsed):
        if xy in ('', 'tt'):
            x = y = -1
        elif len(xy) == 2 and all('a' <= value <= 's' for value in xy):
            x, y = ord(xy[0]) - 97, ord(xy[1]) - 97
        else:
            raise ValueError(f'Unsupported coordinate: {xy!r}')
        array[i] = (1 if side == 'B' else 2, x, y)
    hd = HANDICAP.search(sgf)
    return _features(array, 1 if color == 'B' else 2, int(hd.group(1)) if hd else 0)


def cache_one(input_path, cache_dir):
    path, cache_dir = Path(input_path), Path(cache_dir)
    stat = path.stat()
    signature = {'version': __version__, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                 'code_sha256': file_sha(__file__)}
    prefix = cache_dir / path.stem
    meta_path = Path(str(prefix) + '_meta.json')
    if meta_path.exists() and json.loads(meta_path.read_text(encoding='utf-8')).get('signature') == signature:
        return json.loads(meta_path.read_text(encoding='utf-8'))
    started = time.time()
    # Each official file has 100,000 rows. Use list accumulation for robustness.
    feature_rows, players, hashes, colors = [], [], [], []
    stats = collections.Counter()
    label = path.stem.removeprefix('train_')
    for row in rows(path):
        if row['rank'] != label:
            raise ValueError(f'Filename/label mismatch: {path}')
        sgf, color = row['sgf_content'], row['color']
        feature_rows.append(features(sgf, color))
        players.append(row['player_id'])
        hashes.append(int.from_bytes(hashlib.blake2b(sgf.encode(), digest_size=8).digest(), 'little'))
        colors.append(color)
        stats[color] += 1
        stats['has_handicap'] += int(HANDICAP.search(sgf) is not None)
    x = np.asarray(feature_rows, np.float32)
    np.save(str(prefix) + '_X.npy', x)
    np.savez_compressed(str(prefix) + '_meta.npz', player=np.asarray(players),
                        game_hash=np.asarray(hashes, np.uint64), color=np.asarray(colors))
    report = {'signature': signature, 'file': str(path), 'sha256': file_sha(path),
              'rank': label, 'rows': len(x), 'unique_players': len(set(players)),
              'statistics': dict(stats), 'features': x.shape[1],
              'invalid_board_games': int((x[:, 7] > 0).sum()),
              'seconds': round(time.time() - started, 2)}
    save_json(meta_path, report)
    log('FEATURES', path.name, len(x), 'games', report['seconds'], 'seconds')
    return report


def prepare(train_dir, artifact_dir, workers=4):
    cache_dir = artifact_dir / 'feature_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = [train_dir / f'train_{rank}.csv' for rank in RANKS]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    # Warm the JIT cache once before starting workers to avoid compilation races.
    features('(;SZ[19]HD[0];B[pd];W[dd])', 'B')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        reports = list(executor.map(cache_one, files, [cache_dir] * len(files)))
    save_json(artifact_dir / 'data_audit_v1.json', {'version': __version__, 'files': reports})
    return reports


def load_training(artifact_dir):
    xs, ys, players, hashes, colors = [], [], [], [], []
    for label, rank in enumerate(RANKS):
        prefix = artifact_dir / 'feature_cache' / f'train_{rank}'
        x = np.load(str(prefix) + '_X.npy')
        meta = np.load(str(prefix) + '_meta.npz')
        xs.append(x)
        ys.append(np.full(len(x), label, np.int8))
        players.append(meta['player'])
        hashes.append(meta['game_hash'])
        colors.append(meta['color'])
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(players),
            np.concatenate(hashes), np.concatenate(colors))


def split_players(y, players, hashes):
    """90% train, 5% calibration, 5% validation, disjoint players and SGFs."""
    unique, inverse = np.unique(players, return_inverse=True)
    rng = np.random.default_rng(SEED)
    roles = np.zeros(len(unique), np.int8)
    # First observed rank only determines stratification, never a model input.
    first = np.full(len(unique), -1, np.int8)
    for label in range(len(RANKS)):
        player_idx = np.unique(inverse[y == label])
        first[player_idx[first[player_idx] < 0]] = label
    for label in range(len(RANKS)):
        selected = np.flatnonzero(first == label)
        rng.shuffle(selected)
        n_holdout = max(1, int(len(selected) * 0.05))
        roles[selected[:n_holdout]] = 1
        roles[selected[n_holdout:2 * n_holdout]] = 2
    row_role = roles[inverse]
    # Opponents can have a second row with the same SGF; purge those games.
    held_hashes = np.unique(hashes[row_role > 0])
    train = (row_role == 0) & ~np.isin(hashes, held_hashes)
    # Purge shared SGFs from validation if also in calibration.
    calibration = row_role == 1
    valid = (row_role == 2) & ~np.isin(hashes, hashes[calibration])
    if len(np.unique(y[train])) != len(RANKS):
        raise ValueError('Split lost a training class')
    report = {'train_games': int(train.sum()), 'calibration_games': int(calibration.sum()),
              'validation_games': int(valid.sum()), 'train_players': len(np.unique(players[train])),
              'calibration_players': len(np.unique(players[calibration])),
              'validation_players': len(np.unique(players[valid])),
              'purged_training_games': int(((row_role == 0) & ~train).sum()),
              'shared_train_validation_players': len(np.intersect1d(players[train], players[valid])),
              'shared_train_validation_sgf': len(np.intersect1d(hashes[train], hashes[valid])),
              'shared_train_calibration_sgf': len(np.intersect1d(hashes[train], hashes[calibration])),
              'shared_calibration_validation_sgf': len(np.intersect1d(hashes[calibration], hashes[valid]))}
    return train, calibration, valid, report


def utility_decision(probabilities):
    utility = probabilities.copy()
    utility[..., 1:] += np.exp(-1) * probabilities[..., :-1]
    utility[..., :-1] += np.exp(-1) * probabilities[..., 1:]
    return utility.argmax(axis=-1)


def competition_score(truth, prediction):
    difference = np.abs(np.asarray(truth, int) - np.asarray(prediction, int))
    return float(np.mean((difference == 0) + np.exp(-1) * (difference == 1)))


def aggregate(probabilities, geometric_weight=0.5, temperature=1.0):
    p = np.clip(probabilities, 1e-9, 1)
    arithmetic = p.mean(axis=0)
    geometric = np.exp(np.log(p).mean(axis=0))
    geometric /= geometric.sum()
    result = (1 - geometric_weight) * arithmetic + geometric_weight * geometric
    result = np.maximum(result, 1e-9) ** (1 / temperature)
    return result / result.sum()


def make_queries(probabilities, y, players, colors, seed):
    """Nonoverlapping pseudo queries within player/rank/color groups."""
    rng = np.random.default_rng(seed)
    groups = collections.defaultdict(list)
    for index, (player, label, color) in enumerate(zip(players, y, colors)):
        groups[(str(player), int(label), str(color))].append(index)
    queries = []
    for key, indices in sorted(groups.items()):
        rng.shuffle(indices)
        cursor = 0
        while len(indices) - cursor >= 5:
            choices = [size for size in (5, 10, 15, 20) if size <= len(indices) - cursor]
            size = int(rng.choice(choices))
            idx = indices[cursor:cursor + size]
            queries.append((key[1], probabilities[idx], key[0], key[2]))
            cursor += size
    if not queries:
        raise ValueError('No validation players have five games of the same color')
    return queries


def evaluate_queries(queries, weight, temperature):
    truth = np.array([query[0] for query in queries])
    prob = np.array([aggregate(query[1], weight, temperature) for query in queries])
    prediction = utility_decision(prob)
    breakdown = {}
    for size in [5, 10, 15, 20]:
        mask = np.array([len(query[1]) == size for query in queries])
        if mask.any():
            breakdown[str(size)] = {'queries': int(mask.sum()),
                                    'accuracy': float(np.mean(prediction[mask] == truth[mask])),
                                    'competition_score': competition_score(truth[mask], prediction[mask])}
    return {'queries': len(truth), 'accuracy': float(np.mean(prediction == truth)),
            'competition_score': competition_score(truth, prediction), 'by_num_games': breakdown,
            'confusion_matrix': np.bincount(truth * 10 + prediction, minlength=100).reshape(10, 10).tolist()}


def train(artifact_dir, iterations=650, task_type='GPU'):
    import catboost
    from catboost import CatBoostClassifier, Pool
    started = time.time()
    x, y, players, hashes, colors = load_training(artifact_dir)
    log('TRAINING MATRIX', x.shape, 'GB', round(x.nbytes / 1e9, 2))
    train_mask, cal_mask, val_mask, split_report = split_players(y, players, hashes)
    save_json(artifact_dir / 'split_audit_v1.json', split_report)
    log('PLAYER SPLIT', split_report)
    params = dict(loss_function='MultiClass', iterations=iterations, depth=6,
                  learning_rate=0.10, l2_leaf_reg=6, random_seed=SEED,
                  thread_count=8, task_type=task_type, border_count=64,
                  allow_writing_files=False, verbose=50)
    if task_type == 'GPU':
        params.update(devices='0', gpu_ram_part=0.70)
    model = CatBoostClassifier(**params)
    pool_train = Pool(x[train_mask], y[train_mask], feature_names=feature_names())
    pool_valid = Pool(x[val_mask], y[val_mask], feature_names=feature_names())
    model.fit(pool_train, eval_set=pool_valid, early_stopping_rounds=80)
    model.save_model(str(artifact_dir / 'validation_model_v1.cbm'))
    cal_prob = model.predict_proba(x[cal_mask])
    val_prob = model.predict_proba(x[val_mask])
    cal_queries = make_queries(cal_prob, y[cal_mask], players[cal_mask], colors[cal_mask], SEED + 1)
    val_queries = make_queries(val_prob, y[val_mask], players[val_mask], colors[val_mask], SEED + 2)
    candidates = []
    for weight in (0., 0.25, 0.5, 0.75, 1.):
        for temperature in (0.6, 0.8, 1., 1.25):
            evaluation = evaluate_queries(cal_queries, weight, temperature)
            candidates.append({'geometric_weight': weight, 'temperature': temperature,
                               'score': evaluation['competition_score']})
    best = max(candidates, key=lambda candidate: candidate['score'])
    final_iterations = max(100, int(model.tree_count_))
    report = {'version': __version__, 'seed': SEED, 'ranks': RANKS, 'split': split_report,
              'validation_single_game_accuracy': float(np.mean(val_prob.argmax(axis=1) == y[val_mask])),
              'calibration': best, 'calibration_grid': candidates,
              'validation_query': evaluate_queries(val_queries, best['geometric_weight'], best['temperature']),
              'validation_note': 'Players and SGFs are disjoint. Validation loss is monitored for early stopping. Query aggregation is tuned only on separate calibration players. This is a local estimate, not the leaderboard score.',
              'best_iterations': final_iterations, 'parameters': params,
              'environment': {'python': sys.version, 'numpy': np.__version__, 'catboost': catboost.__version__,
                              'platform': platform.platform(), 'python_executable': sys.executable}}
    np.savez_compressed(artifact_dir / 'validation_predictions_v1.npz', probability=val_prob,
                        truth=y[val_mask], player=players[val_mask], color=colors[val_mask])
    feature_importance = sorted(zip(feature_names(), model.feature_importances_.tolist()), key=lambda item: -item[1])
    report['top_features'] = feature_importance[:40]
    save_json(artifact_dir / 'training_report_v1.json', report)
    save_json(artifact_dir / 'aggregation_v1.json', best)
    log('VALIDATION', report['validation_query'])
    log('REFIT ALL GAMES', len(x), 'iterations', final_iterations)
    del pool_train, pool_valid, model, cal_prob, val_prob
    import gc
    gc.collect()
    params['iterations'] = final_iterations
    final = CatBoostClassifier(**params)
    final.fit(Pool(x, y, feature_names=feature_names()))
    final.save_model(str(artifact_dir / 'rank_model_v1.cbm'))
    report['total_training_seconds'] = round(time.time() - started, 2)
    report['final_training_games'] = len(x)
    report['model_sha256'] = file_sha(artifact_dir / 'rank_model_v1.cbm')
    save_json(artifact_dir / 'training_report_v1.json', report)
    return report


def load_test(test_dir):
    records, game_features, question_slices = [], [], []
    input_audit = []
    for split in ('public', 'private'):
        path = test_dir / f'rank_prediction_test_{split}.csv'
        count = 0
        for row in rows(path):
            question_id = row['question_id']
            if not question_id.startswith('pub_' if split == 'public' else 'priv_'):
                raise ValueError(f'Unexpected ID prefix {question_id}')
            number = int(row['num_games'])
            if number not in (5, 10, 15, 20):
                raise ValueError(f'Unexpected num_games: {number}')
            start = len(game_features)
            target_colors = set()
            for i in range(1, 21):
                sgf, color = row[f'sgf_{i}'], row[f'color_{i}']
                if i <= number:
                    target_colors.add(color)
                    game_features.append(features(sgf, color))
                elif sgf or color:
                    raise ValueError(f'Nonempty padded SGF/color in {question_id}')
            if len(target_colors) != 1:
                raise ValueError(f'Mixed target colors within {question_id}')
            records.append({'question_id': question_id, 'num_games': number,
                            'color': next(iter(target_colors)), 'split': split})
            question_slices.append((start, len(game_features)))
            count += 1
        input_audit.append({'file': str(path), 'sha256': file_sha(path), 'questions': count})
    return records, np.asarray(game_features, np.float32), question_slices, input_audit


def check_submission(path, test_dir):
    expected = list(rows(test_dir / 'sample_submission_rank.csv'))
    actual = list(rows(path))
    if not actual or list(actual[0]) != ['question_id', 'pred_rank']:
        raise ValueError('Invalid CSV headers')
    ids = [row['question_id'] for row in actual]
    expected_ids = [row['question_id'] for row in expected]
    test_ids = []
    for split in ('public', 'private'):
        test_ids.extend(row['question_id'] for row in rows(test_dir / f'rank_prediction_test_{split}.csv'))
    if len(set(expected_ids)) != len(expected_ids) or set(expected_ids) != set(test_ids):
        raise ValueError('Template/test ID mismatch')
    if ids != expected_ids or len(set(ids)) != len(ids):
        raise ValueError('Submission IDs/order differ from official template')
    if any(row['pred_rank'] not in RANKS for row in actual):
        raise ValueError('Invalid output rank')
    if len(actual) != 800:
        raise ValueError(f'Expected 800 questions, got {len(actual)}')
    return {'valid': True, 'rows': len(actual), 'public': sum(q.startswith('pub_') for q in ids),
            'private': sum(q.startswith('priv_') for q in ids),
            'rank_counts': dict(collections.Counter(row['pred_rank'] for row in actual)),
            'sha256': file_sha(path)}


def predict(test_dir, artifact_dir, submit_dir):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier()
    model.load_model(str(artifact_dir / 'rank_model_v1.cbm'))
    settings = json.loads((artifact_dir / 'aggregation_v1.json').read_text(encoding='utf-8'))
    records, x, slices, input_audit = load_test(test_dir)
    probabilities = model.predict_proba(x, thread_count=8)
    predictions, diagnostics = {}, []
    for record, (start, end) in zip(records, slices):
        prob = aggregate(probabilities[start:end], settings['geometric_weight'], settings['temperature'])
        label = int(utility_decision(prob))
        predictions[record['question_id']] = RANKS[label]
        diagnostics.append({**record, 'pred_rank': RANKS[label], 'probabilities': prob.tolist()})
    if len(predictions) != len(records):
        raise ValueError('Duplicate test question IDs')
    template = list(rows(test_dir / 'sample_submission_rank.csv'))
    if set(predictions) != {row['question_id'] for row in template}:
        raise ValueError('Test IDs differ from official template')
    submit_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    path = submit_dir / f'submission_rank_v{__version__}_{stamp}.csv'
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['question_id', 'pred_rank'], lineterminator='\n')
        writer.writeheader()
        for row in template:
            writer.writerow({'question_id': row['question_id'], 'pred_rank': predictions[row['question_id']]})
    report = {'version': __version__, 'created_at': dt.datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
              'submission': str(path), 'inputs': input_audit, 'validation': check_submission(path, test_dir),
              'model_sha256': file_sha(artifact_dir / 'rank_model_v1.cbm'),
              'code_sha256': file_sha(__file__), 'aggregation': settings}
    save_json(artifact_dir / 'submission_check_v1.json', report)
    save_json(artifact_dir / 'query_diagnostics_v1.json', diagnostics)
    log('SUBMISSION', path, report['validation'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', action='version', version=__version__)
    parser.add_argument('--mode', choices=['all', 'prepare', 'train', 'predict', 'check'], default='all')
    parser.add_argument('--train-dir', type=Path, default=TRAIN)
    parser.add_argument('--test-dir', type=Path, default=TEST)
    parser.add_argument('--artifact-dir', type=Path, default=ARTIFACT)
    parser.add_argument('--submit-dir', type=Path, default=SUBMIT)
    parser.add_argument('--submission', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--iterations', type=int, default=650)
    parser.add_argument('--task-type', choices=['GPU', 'CPU'], default='GPU')
    args = parser.parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    feature_names()
    if args.mode in ('all', 'prepare'):
        prepare(args.train_dir, args.artifact_dir, args.workers)
    if args.mode in ('all', 'train'):
        train(args.artifact_dir, args.iterations, args.task_type)
    if args.mode in ('all', 'predict'):
        predict(args.test_dir, args.artifact_dir, args.submit_dir)
    if args.mode == 'check':
        if args.submission is None:
            parser.error('--submission is required in check mode')
        log(check_submission(args.submission, args.test_dir))


if __name__ == '__main__':
    main()
