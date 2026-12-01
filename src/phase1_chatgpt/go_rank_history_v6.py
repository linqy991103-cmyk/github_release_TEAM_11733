"""v6.0.0: lossless pre/post-move board trajectories for strength estimators.

Canonical storage is absolute black/white, SGF top-left row-major. Model-specific
channel order and coordinate conversion are separate from this trajectory cache.
"""
import hashlib
import json
import sqlite3
import zlib
from pathlib import Path
import numpy as np
from numba import njit
import go_rank_v1 as v1
import go_rank_engine_v5 as normalizer
import go_rank_teacher_v5 as source

__version__ = '6.0.0'
HERE = Path(__file__).resolve().parent
ART = HERE / 'artifacts_v6.0.0'


@njit(cache=True)
def pack(board):
    out = np.zeros(91, np.uint8)
    for i in range(361):
        out[i//4] |= board[i] << (2*(i%4))
    return out


@njit(cache=True)
def replay(moves, initial):
    board = initial.copy()
    states = np.empty((len(moves)+1, 91), np.uint8)
    states[0] = pack(board)
    for turn in range(len(moves)):
        color, point = moves[turn, 0], moves[turn, 1]
        if point < 361:
            if board[point] != 0:
                raise ValueError('Occupied move while preparing SE trajectory')
            board[point] = color
            x, y = point//19, point%19
            for axis in range(4):
                nx = x+(1 if axis == 0 else -1 if axis == 1 else 0)
                ny = y+(1 if axis == 2 else -1 if axis == 3 else 0)
                if nx < 0 or nx >= 19 or ny < 0 or ny >= 19:
                    continue
                neighbor = nx*19+ny
                if board[neighbor] == 3-color:
                    liberties, stones, count = v1.group_info(board, neighbor, 1)
                    if liberties == 0:
                        for j in range(count):
                            board[stones[j]] = 0
            liberties, _, _ = v1.group_info(board, point, 1)
            if liberties == 0:
                raise ValueError('Suicide in Japanese-rule SE trajectory')
        states[turn+1] = pack(board)
    return states


def unpack(states):
    ids = np.arange(361)
    return (np.asarray(states)[..., ids//4] >> (2*(ids%4))) & 3


def parse(sgf, color):
    game = normalizer.parse_game(sgf, color, 100000, 'raw')
    alternate = normalizer.parse_game(sgf, color, 100000, 'actual') if game['handicap'] >= 2 else None
    moves = np.asarray([(1 if move[0] == 'B' else 2, point) for move, point in zip(game['moves'], game['indices'])], np.int16)
    initial = np.zeros(361, np.int8)
    for side, point in game['initialStones']:
        x = normalizer.COLUMNS.index(point[0])
        y = 19-int(point[1:])
        initial[y*19+x] = 1 if side == 'B' else 2
    info = {'handicap': game['handicap'], 'target': 1 if game['color'] == 'B' else 2,
        'plies': game['plies'], 'alternate_plies': alternate['plies'] if alternate else [],
        'komi': game['komi'], 'own_moves': game['own_move_count']}
    return moves, initial, info


class TrajectoryCache:
    def __init__(self, path=None):
        ART.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path or ART/'trajectories_v6.sqlite3')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA cache_size=-131072')
        self.db.execute('CREATE TABLE IF NOT EXISTS trajectories (key TEXT PRIMARY KEY, moves BLOB, states BLOB, count INTEGER)')
        self.tag = hashlib.sha256(('absolute_sgf_yx_v1'+normalizer.sha256(__file__)+normalizer.sha256(normalizer.__file__)).encode()).hexdigest()

    def get(self, sgf, color):
        moves, initial, info = parse(sgf, color)
        key = hashlib.sha256(self.tag.encode()+moves.tobytes()+initial.tobytes()).hexdigest()
        cached = self.db.execute('SELECT states,count FROM trajectories WHERE key=?',(key,)).fetchone()
        if cached is None:
            states = replay(moves, initial)
            self.db.execute('INSERT INTO trajectories VALUES (?,?,?,?)',
                (key, moves.tobytes(), zlib.compress(states.tobytes(), 1), len(moves)))
        else:
            states = np.frombuffer(zlib.decompress(cached[0]), np.uint8).reshape(cached[1]+1, 91)
        return moves, states, info

    def close(self):
        self.db.commit()
        self.db.close()


def prepare(parts=('train','calibration','validation','test')):
    ids = source.required_ids(parts)
    cache = TrajectoryCache()
    total = 0
    try:
        for gid, sgf, color in source.source_rows(ids):
            cache.get(sgf, color)
            total += 1
            if total % 2000 == 0:
                cache.db.commit()
                print('V6 TRAJECTORIES',total,'/',len(ids),flush=True)
    finally:
        cache.close()
    normalizer.write_json(ART/'trajectory_audit_v6.json',{'version':__version__,'games':total,'parts':list(parts),
        'schema':'absolute B/W packed 2bits, SGF top-left row-major, index0 initial board then board after each move',
        'normalizer_sha256':normalizer.sha256(normalizer.__file__),'encoder_sha256':normalizer.sha256(__file__)})


if __name__ == '__main__':
    prepare()
