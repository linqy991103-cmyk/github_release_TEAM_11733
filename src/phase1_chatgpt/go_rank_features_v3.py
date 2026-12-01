"""Version 3.0.0: ordered moves and packed board histories for Go rank sets."""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from numba import njit
import go_rank_v1 as v1

__version__ = '3.0.0'
ART = v1.HERE / 'artifacts_v3.0.0'
MAX_MOVES = 160
N_ATTRIBUTES = 12
SNAP_STEPS = (16, 32, 64, 96, 128, 160, 224)
ATTR_SIZES = [363, 363, 363, 363, 65536, 626, 8, 14, 6, 6, 5, 65536]
ATTR_NAMES = ['own_coordinate', 'previous_opponent_coordinate', 'self_delta', 'reply_delta',
              'local_pattern', 'neighborhood_density', 'liberties', 'captures',
              'own_contact', 'opponent_contact', 'phase', 'opponent_pattern']


@njit(cache=True)
def local_pattern(board, x, y, color):
    best = 65535
    for transformation in range(8):
        code = 0
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue
                tx, ty = dx, dy
                if transformation & 1:
                    tx = -tx
                if transformation & 2:
                    ty = -ty
                if transformation & 4:
                    tx, ty = ty, tx
                nx, ny = x + tx, y + ty
                if nx < 0 or nx >= 19 or ny < 0 or ny >= 19:
                    value = 3
                else:
                    stone = board[nx * 19 + ny]
                    value = 0 if stone == 0 else 1 if stone == color else 2
                code = code * 4 + value
        best = min(best, code)
    return best % 65535 + 1


@njit(cache=True)
def pack_board(board, target):
    packed = np.zeros(91, np.uint8)
    for point in range(361):
        value = 0 if board[point] == 0 else 1 if board[point] == target else 2
        packed[point // 4] |= value << (2 * (point % 4))
    return packed


@njit(cache=True)
def encode_moves(moves, target):
    sequence = np.zeros((MAX_MOVES, N_ATTRIBUTES), np.uint16)
    snapshots = np.zeros((8, 91), np.uint8)
    snapshot_filled = np.zeros(7, np.uint8)
    board = np.zeros(361, np.int8)
    previous = np.full((3, 2), -1, np.int16)
    last_x, last_y = -1, -1
    last_opponent_coord, last_opponent_pattern = 0, 0
    own_count = 0
    for i in range(len(moves)):
        color, x, y = moves[i, 0], moves[i, 1], moves[i, 2]
        stage = 1 if i < 40 else 2 if i < 100 else 3 if i < 180 else 4
        captured, liberty, own_adj, opp_adj = 0, 0, 0, 0
        pattern = 0
        if x >= 0:
            point = x * 19 + y
            pattern = local_pattern(board, x, y, color)
            if color == target and own_count < MAX_MOVES:
                sequence[own_count, 0] = point + 1
                sequence[own_count, 1] = last_opponent_coord
                if previous[color, 0] >= 0:
                    dx, dy = abs(x - previous[color, 0]), abs(y - previous[color, 1])
                    sequence[own_count, 2] = min(dx, dy) * 19 + max(dx, dy) + 1
                if last_x >= 0:
                    dx, dy = abs(x - last_x), abs(y - last_y)
                    sequence[own_count, 3] = min(dx, dy) * 19 + max(dx, dy) + 1
                sequence[own_count, 4] = pattern
                own_near, opp_near = 0, 0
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
                sequence[own_count, 5] = own_near * 25 + opp_near + 1
                sequence[own_count, 8] = own_adj + 1
                sequence[own_count, 9] = opp_adj + 1
            if board[point] != 0:
                raise ValueError('SGF plays on an occupied point')
            board[point] = color
            for direction in range(4):
                nx = x + (1 if direction == 0 else -1 if direction == 1 else 0)
                ny = y + (1 if direction == 2 else -1 if direction == 3 else 0)
                if nx < 0 or nx >= 19 or ny < 0 or ny >= 19:
                    continue
                nb = nx * 19 + ny
                if board[nb] == 3 - color:
                    libs, stones, count = v1.group_info(board, nb, 1)
                    if libs == 0:
                        captured += count
                        for j in range(count):
                            board[stones[j]] = 0
            if color == target and own_count < MAX_MOVES:
                liberty, stones, count = v1.group_info(board, point, 6)
                if liberty == 0:
                    raise ValueError('SGF contains a suicide move')
                sequence[own_count, 6] = liberty + 1
                sequence[own_count, 7] = min(captured, 12) + 1
            previous[color, 0], previous[color, 1] = x, y
        elif color == target and own_count < MAX_MOVES:
            sequence[own_count, 0] = 362
            sequence[own_count, 1] = last_opponent_coord
        if color == target:
            if own_count < MAX_MOVES:
                sequence[own_count, 10] = stage
                sequence[own_count, 11] = last_opponent_pattern
            own_count += 1
        else:
            last_opponent_coord = x * 19 + y + 1 if x >= 0 else 362
            last_opponent_pattern = pattern
        last_x, last_y = x, y
        for snap in range(7):
            if i + 1 == SNAP_STEPS[snap]:
                snapshots[snap] = pack_board(board, target)
                snapshot_filled[snap] = 1
    last_board = pack_board(board, target)
    for snap in range(7):
        if not snapshot_filled[snap]:
            snapshots[snap] = last_board
    snapshots[7] = last_board
    return sequence, snapshots


def encode(sgf, color):
    if color not in ('B', 'W'):
        raise ValueError('Invalid target color')
    sz = v1.SIZE.search(sgf)
    if sz is None or sz.group(1) != '19' or 'AB[' in sgf or 'AW[' in sgf:
        raise ValueError('Expected 19x19 single-sequence SGF without setup stones')
    parsed = v1.MOVE.findall(sgf)
    if not parsed:
        raise ValueError('No moves')
    moves = np.empty((len(parsed), 3), np.int16)
    for i, (side, coordinate) in enumerate(parsed):
        if coordinate in ('', 'tt'):
            x = y = -1
        elif len(coordinate) == 2 and all('a' <= char <= 's' for char in coordinate):
            x, y = ord(coordinate[0]) - 97, ord(coordinate[1]) - 97
        else:
            raise ValueError(f'Invalid coordinate {coordinate!r}')
        moves[i] = (1 if side == 'B' else 2, x, y)
    return encode_moves(moves, 1 if color == 'B' else 2)


def prepare_rank(path):
    path = Path(path)
    prefix = ART / 'cache' / path.stem
    stamp = {'version': __version__, 'source_size': path.stat().st_size,
             'source_mtime_ns': path.stat().st_mtime_ns, 'encoder_sha256': v1.file_sha(__file__)}
    report_path = Path(str(prefix) + '_report.json')
    if report_path.exists():
        old = json.loads(report_path.read_text(encoding='utf-8'))
        if old['signature'] == stamp:
            return old
    started = time.time()
    seq = np.lib.format.open_memmap(str(prefix) + '_sequence.npy', mode='w+', dtype=np.uint16,
                                   shape=(100000, MAX_MOVES, N_ATTRIBUTES))
    boards = np.lib.format.open_memmap(str(prefix) + '_boards.npy', mode='w+', dtype=np.uint8, shape=(100000, 8, 91))
    rank = path.stem.removeprefix('train_')
    count = 0
    for row in v1.rows(path):
        if row['rank'] != rank or count >= 100000:
            raise ValueError('Unexpected training file structure')
        seq[count], boards[count] = encode(row['sgf_content'], row['color'])
        count += 1
    if count != 100000:
        raise ValueError('Expected 100000 rows per rank')
    seq.flush()
    boards.flush()
    report = {'signature': stamp, 'rank': rank, 'rows': count, 'source_sha256': v1.file_sha(path),
              'sequence_shape': list(seq.shape), 'board_shape': list(boards.shape),
              'seconds': round(time.time() - started, 2)}
    v1.save_json(report_path, report)
    v1.log('V3 FEATURES', rank, count, 'seconds', report['seconds'])
    return report


def prepare(workers=4):
    (ART / 'cache').mkdir(parents=True, exist_ok=True)
    encode('(;SZ[19]HD[0];B[dd];W[pp])', 'B')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        reports = list(executor.map(prepare_rank, [v1.TRAIN / f'train_{rank}.csv' for rank in v1.RANKS]))
    v1.save_json(ART / 'feature_audit_v3.json', {'version': __version__, 'files': reports,
        'snapshot_steps': list(SNAP_STEPS) + ['final'], 'max_target_moves': MAX_MOVES,
        'attributes': ATTR_NAMES, 'attribute_vocabularies': ATTR_SIZES,
        'board_encoding': 'Two bits per point: 0 empty, 1 target, 2 opponent. Eight 91-byte boards per game.'})


def metadata():
    labels, players, hashes, colors = [], [], [], []
    for i, rank in enumerate(v1.RANKS):
        meta = np.load(v1.ARTIFACT / 'feature_cache' / f'train_{rank}_meta.npz')
        labels.append(np.full(len(meta['player']), i, np.int8))
        players.append(meta['player'])
        hashes.append(meta['game_hash'])
        colors.append(meta['color'])
    return tuple(np.concatenate(values) for values in [labels, players, hashes, colors])


class FeatureStore:
    def __init__(self, test=False):
        self.test = test
        if test:
            self.sequences = [np.load(ART / 'test_sequence_v3.npy', mmap_mode='r')]
            self.boards = [np.load(ART / 'test_boards_v3.npy', mmap_mode='r')]
            self.numeric = [np.load(ART / 'test_numeric_v3.npy', mmap_mode='r')]
        else:
            self.sequences = [np.load(ART / 'cache' / f'train_{rank}_sequence.npy', mmap_mode='r') for rank in v1.RANKS]
            self.boards = [np.load(ART / 'cache' / f'train_{rank}_boards.npy', mmap_mode='r') for rank in v1.RANKS]
            self.numeric = [np.load(v1.ARTIFACT / 'feature_cache' / f'train_{rank}_X.npy', mmap_mode='r') for rank in v1.RANKS]

    def fetch(self, indices):
        indices = np.asarray(indices)
        if self.test:
            return self.sequences[0][indices], self.boards[0][indices], self.numeric[0][indices]
        seq = np.empty((len(indices), MAX_MOVES, N_ATTRIBUTES), np.uint16)
        boards = np.empty((len(indices), 8, 91), np.uint8)
        numeric = np.empty((len(indices), v1.N_FEATURES), np.float32)
        for rank in range(10):
            selected = np.flatnonzero(indices // 100000 == rank)
            if len(selected):
                local = indices[selected] % 100000
                seq[selected] = self.sequences[rank][local]
                boards[selected] = self.boards[rank][local]
                numeric[selected] = self.numeric[rank][local]
        return seq, boards, numeric

    def numeric_normalization(self, mask):
        total, square, count = np.zeros(v1.N_FEATURES), np.zeros(v1.N_FEATURES), 0
        for i, matrix in enumerate(self.numeric):
            chunk = np.asarray(matrix[mask[i * 100000:(i + 1) * 100000]], dtype=np.float64)
            total += chunk.sum(axis=0)
            square += (chunk * chunk).sum(axis=0)
            count += len(chunk)
        mean = total / count
        std = np.sqrt(np.maximum(square / count - mean * mean, 1e-4))
        return mean.astype(np.float32), std.astype(np.float32)


def prepare_test():
    records, sequences, snapshots, numeric, sets = [], [], [], [], []
    for split in ['public', 'private']:
        path = v1.TEST / f'rank_prediction_test_{split}.csv'
        for row in v1.rows(path):
            start = len(sequences)
            number = int(row['num_games'])
            for i in range(1, number + 1):
                seq, boards = encode(row[f'sgf_{i}'], row[f'color_{i}'])
                sequences.append(seq)
                snapshots.append(boards)
                numeric.append(v1.features(row[f'sgf_{i}'], row[f'color_{i}']))
            idx = np.full(20, -1, np.int32)
            idx[:number] = np.arange(start, len(sequences))
            sets.append(idx)
            records.append({'question_id': row['question_id'], 'num_games': number, 'split': split})
    np.save(ART / 'test_sequence_v3.npy', np.asarray(sequences))
    np.save(ART / 'test_boards_v3.npy', np.asarray(snapshots))
    np.save(ART / 'test_numeric_v3.npy', np.asarray(numeric))
    np.save(ART / 'test_sets_v3.npy', np.asarray(sets))
    v1.save_json(ART / 'test_records_v3.json', records)
    v1.log('V3 TEST FEATURES', len(records), 'questions', len(sequences), 'games')


if __name__ == '__main__':
    prepare()
    prepare_test()
