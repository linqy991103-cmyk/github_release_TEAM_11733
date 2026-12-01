"""v4.0.0: sampled pre-move boards, exact group liberties and observed moves.

The actual move is a prediction target, not an input to the policy network.
No rank, player ID, game ID or question ID enters the board input features.
"""
from __future__ import annotations
import concurrent.futures
import json
import time
from pathlib import Path
import numpy as np
from numba import njit
import go_rank_v1 as v1
import go_rank_features_v3 as f3

__version__ = '4.0.0'
ART = v1.HERE / 'artifacts_v4.0.0'
SAMPLES = 12


@njit(cache=True)
def packed_liberties(board):
    visited = np.zeros(361, np.uint8)
    result = np.zeros(361, np.uint8)
    stack = np.empty(361, np.int16)
    stones = np.empty(361, np.int16)
    for start in range(361):
        if board[start] == 0 or visited[start]:
            continue
        liberty_seen = np.zeros(361, np.uint8)
        top, size, liberty_count = 1, 0, 0
        stack[0], visited[start] = start, 1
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
                if board[nb] == 0 and liberty_seen[nb] == 0:
                    liberty_seen[nb] = 1
                    liberty_count += 1
                elif board[nb] == color and visited[nb] == 0:
                    visited[nb] = 1
                    stack[top] = nb
                    top += 1
        for j in range(size):
            result[stones[j]] = min(liberty_count, 3)
    packed = np.zeros(91, np.uint8)
    for point in range(361):
        packed[point // 4] |= result[point] << (2 * (point % 4))
    return packed


@njit(cache=True)
def encode_positions(moves, target):
    count_own = 0
    for i in range(len(moves)):
        count_own += int(moves[i, 0] == target)
    if count_own == 0:
        raise ValueError('No target moves')
    selected = np.empty(SAMPLES, np.int32)
    for j in range(SAMPLES):
        selected[j] = min(count_own - 1, int((j + .5) * count_own / SAMPLES))
    boards = np.zeros((SAMPLES, 91), np.uint8)
    liberties = np.zeros((SAMPLES, 91), np.uint8)
    attributes = np.zeros((SAMPLES, 5), np.uint16)
    board = np.zeros(361, np.int8)
    previous = np.zeros(3, np.int16)  # SGF coordinates 1..361, 362 pass, 0 absent.
    own_index, cursor = 0, 0
    for i in range(len(moves)):
        color, x, y = moves[i, 0], moves[i, 1], moves[i, 2]
        coordinate = x * 19 + y + 1 if x >= 0 else 362
        if color == target:
            if cursor < SAMPLES and selected[cursor] == own_index:
                packed = f3.pack_board(board, target)
                lib = packed_liberties(board)
                while cursor < SAMPLES and selected[cursor] == own_index:
                    boards[cursor], liberties[cursor] = packed, lib
                    attributes[cursor, 0] = coordinate - 1  # 0..360 point, 361 pass.
                    attributes[cursor, 1] = previous[color]
                    attributes[cursor, 2] = previous[3 - color]
                    attributes[cursor, 3] = i
                    attributes[cursor, 4] = own_index
                    cursor += 1
            own_index += 1
        if x >= 0:
            point = x * 19 + y
            if board[point] != 0:
                raise ValueError('Occupied SGF move')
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
                        for j in range(count):
                            board[stones[j]] = 0
        previous[color] = coordinate
    if cursor != SAMPLES:
        raise ValueError('Incomplete position samples')
    return boards, liberties, attributes


def encode(sgf, color):
    size = v1.SIZE.search(sgf)
    if size is None or size.group(1) != '19' or 'AB[' in sgf or 'AW[' in sgf or color not in ('B', 'W'):
        raise ValueError('Unsupported SGF')
    parsed = v1.MOVE.findall(sgf)
    moves = np.empty((len(parsed), 3), np.int16)
    for i, (side, point) in enumerate(parsed):
        if point in ('', 'tt'):
            x = y = -1
        elif len(point) == 2 and all('a' <= char <= 's' for char in point):
            x, y = ord(point[0]) - 97, ord(point[1]) - 97
        else:
            raise ValueError('Invalid coordinate')
        moves[i] = (1 if side == 'B' else 2, x, y)
    return encode_positions(moves, 1 if color == 'B' else 2)


def prepare_one(path):
    path = Path(path)
    prefix = ART / 'cache' / path.stem
    signature = {'version': __version__, 'source_size': path.stat().st_size,
                 'source_mtime_ns': path.stat().st_mtime_ns, 'encoder_sha256': v1.file_sha(__file__)}
    report_path = Path(str(prefix) + '_report.json')
    if report_path.exists():
        old = json.loads(report_path.read_text(encoding='utf-8'))
        if old['signature'] == signature:
            return old
    started = time.time()
    boards = np.lib.format.open_memmap(str(prefix) + '_boards.npy', mode='w+', dtype=np.uint8, shape=(100000, SAMPLES, 91))
    liberties = np.lib.format.open_memmap(str(prefix) + '_liberties.npy', mode='w+', dtype=np.uint8, shape=(100000, SAMPLES, 91))
    attributes = np.lib.format.open_memmap(str(prefix) + '_attributes.npy', mode='w+', dtype=np.uint16, shape=(100000, SAMPLES, 5))
    context = np.lib.format.open_memmap(str(prefix) + '_context.npy', mode='w+', dtype=np.float32, shape=(100000, 2))
    rank = path.stem.removeprefix('train_')
    count = 0
    for row in v1.rows(path):
        if count >= 100000 or row['rank'] != rank:
            raise ValueError('Unexpected training rows')
        boards[count], liberties[count], attributes[count] = encode(row['sgf_content'], row['color'])
        hd = v1.HANDICAP.search(row['sgf_content'])
        context[count] = (int(row['color'] == 'W'), min(9, int(hd.group(1))) / 9 if hd else 0)
        count += 1
    if count != 100000:
        raise ValueError('Expected 100000 games')
    for array in [boards, liberties, attributes, context]:
        array.flush()
    report = {'version': __version__, 'signature': signature, 'rank': rank, 'games': count,
              'positions': count * SAMPLES, 'source_sha256': v1.file_sha(path), 'seconds': round(time.time() - started, 1)}
    v1.save_json(report_path, report)
    v1.log('V4 POSITION FEATURES', rank, report['positions'], 'seconds', report['seconds'])
    return report


def prepare(workers=4):
    (ART / 'cache').mkdir(parents=True, exist_ok=True)
    encode('(;SZ[19]HD[0];B[dd];W[pp])', 'B')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        reports = list(pool.map(prepare_one, [v1.TRAIN / f'train_{rank}.csv' for rank in v1.RANKS]))
    v1.save_json(ART / 'feature_audit_v4.json', {'version': __version__, 'games': sum(r['games'] for r in reports),
        'positions': sum(r['positions'] for r in reports), 'samples_per_game': SAMPLES, 'files': reports,
        'attributes': ['observed_move_0_to_361', 'last_own_coordinate', 'last_opponent_coordinate', 'ply', 'own_turn'],
        'sampling': '12 midpoint quantiles of target-player moves; all boards captured before the observed move.'})


class PositionStore:
    def __init__(self, test=False):
        self.test = test
        names = ['test'] if test else [f'train_{rank}' for rank in v1.RANKS]
        self.boards = [np.load(ART / 'cache' / f'{name}_boards.npy', mmap_mode='r') for name in names]
        self.liberties = [np.load(ART / 'cache' / f'{name}_liberties.npy', mmap_mode='r') for name in names]
        self.attributes = [np.load(ART / 'cache' / f'{name}_attributes.npy', mmap_mode='r') for name in names]
        self.context = [np.load(ART / 'cache' / f'{name}_context.npy', mmap_mode='r') for name in names]

    def fetch(self, games, positions):
        games, positions = np.asarray(games), np.asarray(positions)
        if self.test:
            return self.boards[0][games, positions], self.liberties[0][games, positions], self.attributes[0][games, positions], self.context[0][games]
        board, lib = np.empty((len(games), 91), np.uint8), np.empty((len(games), 91), np.uint8)
        attr, context = np.empty((len(games), 5), np.int32), np.empty((len(games), 2), np.float32)
        for rank in range(10):
            selected = np.flatnonzero(games // 100000 == rank)
            if len(selected):
                local, sample = games[selected] % 100000, positions[selected]
                board[selected] = self.boards[rank][local, sample]
                lib[selected] = self.liberties[rank][local, sample]
                attr[selected] = self.attributes[rank][local, sample]
                context[selected] = self.context[rank][local]
        return board, lib, attr, context


def prepare_test():
    records, boards, liberties, attributes, contexts, sets = [], [], [], [], [], []
    for split in ['public', 'private']:
        for row in v1.rows(v1.TEST / f'rank_prediction_test_{split}.csv'):
            start = len(boards)
            number = int(row['num_games'])
            for i in range(1, number + 1):
                b, lib, attr = encode(row[f'sgf_{i}'], row[f'color_{i}'])
                boards.append(b); liberties.append(lib); attributes.append(attr)
                hd = v1.HANDICAP.search(row[f'sgf_{i}'])
                contexts.append((int(row[f'color_{i}'] == 'W'), min(9, int(hd.group(1))) / 9 if hd else 0))
            indices = np.full(20, -1, np.int32)
            indices[:number] = np.arange(start, len(boards))
            sets.append(indices)
            records.append({'question_id': row['question_id'], 'num_games': number, 'split': split})
    for name, value, dtype in [('boards', boards, np.uint8), ('liberties', liberties, np.uint8),
                               ('attributes', attributes, np.uint16), ('context', contexts, np.float32)]:
        np.save(ART / 'cache' / f'test_{name}.npy', np.asarray(value, dtype))
    np.save(ART / 'test_sets_v4.npy', np.asarray(sets))
    v1.save_json(ART / 'test_records_v4.json', records)
    v1.log('V4 TEST POSITIONS', len(boards) * SAMPLES)


if __name__ == '__main__':
    prepare()
    prepare_test()
