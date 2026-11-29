"""v5.0.0: batched pretrained-teacher features with resumable position cache.

HumanSL is evaluated at representative skill conditions. The separate strong model
provides fixed-BLACK before/after evaluations. Both provisional handicap target-color
interpretations are retained as primary and alternate-difference features.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import sqlite3
import time
from pathlib import Path
import numpy as np
import go_rank_engine_v5 as legacy
import go_rank_teacher_statistics_v5 as statistics
from prepare_teacher_v5 import ART, HERE

__version__ = '5.0.0'
PROFILES = ['rank_8k', 'rank_9d']
AUXILIARY_PROFILES = ['rank_2k', 'rank_1d']
AUXILIARY_SAMPLES = 4
ALL_HUMAN_PROFILES = PROFILES + AUXILIARY_PROFILES
SAMPLES = 16
VISITS = 1
FRACTIONS = [.25, .75, .5, .125, .875, .375, .625, .0625, .9375,
             .1875, .8125, .3125, .6875, .4375, .5625, .03125,
             .96875, .09375, .90625, .15625, .84375, .21875, .78125,
             .28125, .71875, .34375, .65625, .40625, .59375, .46875, .53125]
STATS = ['logp_mean', 'logp_std', 'geomean', 'entropy_mean', 'surprisal_q90']
BASE_NAMES = ([f'{p}_{s}' for p in PROFILES for s in STATS]
    + [f'logp_vs_9d_{p}' for p in PROFILES[:-1]]
    + ['sample_count', 'own_move_count', 'handicap', 'is_white', 'has_strong', 'komi'] + legacy.QUALITY_STATS
    + statistics.EXTRA_NAMES
    + [f'aux_{p}_{s}' for p in AUXILIARY_PROFILES for s in STATS + ['logp_vs_9d']])
FEATURE_NAMES = BASE_NAMES + ['alternate_delta_' + name for name in BASE_NAMES]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def protocol(samples=SAMPLES, visits=VISITS):
    if not 1 <= samples <= len(FRACTIONS) or visits < 1:
        raise ValueError('Sampling must be 1..31 positions and strong visits must be positive')
    paths = legacy.resource_paths()
    paths['config'] = ART / 'analysis_v5.cfg'
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing teacher resources: ' + ', '.join(missing))
    hashes = {name: legacy.sha256(path) for name, path in paths.items()}
    value = {'version': __version__, 'profiles': PROFILES, 'samples': samples, 'strong_visits': visits,
        'auxiliary_profiles': AUXILIARY_PROFILES, 'auxiliary_samples': min(samples, AUXILIARY_SAMPLES),
        'fractions': FRACTIONS[:samples], 'normalization': 'Japanese, komi 6.5/0.5; provisional Q13 stones and move-color swap; both target interpretations',
        'normalizer_sha256': legacy.sha256(legacy.__file__), 'files': hashes,
        'summarizer_sha256': legacy.sha256(__file__), 'statistics_sha256': legacy.sha256(statistics.__file__),
        'position_schema': 'nll_entropy_gap_root_black_v1', 'feature_names': FEATURE_NAMES}
    # Position tags omit sample count/profile list so subsequent denser experiments reuse evaluations.
    common = {'normalizer': value['normalizer_sha256'], 'config': hashes['config'], 'engine': hashes['engine'],
              'schema': value['position_schema']}
    value['human_tag'] = digest({**common, 'model': hashes['human_model'], 'visits': 1})
    value['strong_tag'] = digest({**common, 'model': hashes['strong_model'], 'visits': visits})
    value['signature'] = digest(value)
    return value, paths


def variants(sgf, color, samples=SAMPLES):
    primary = legacy.parse_game(sgf, color, 100000, 'raw')
    alternate = legacy.parse_game(sgf, color, 100000, 'actual') if primary['handicap'] >= 2 else None
    for game in [primary] + ([alternate] if alternate else []):
        pool = game['plies']
        selected = []
        for fraction in FRACTIONS:
            point = pool[min(len(pool)-1, int(len(pool)*fraction))]
            if point not in selected:
                selected.append(point)
            if len(selected) >= min(samples, len(pool)):
                break
        if len(selected) < min(samples, len(pool)):
            selected.extend(p for p in pool if p not in selected)
        game['plies'] = sorted(selected[:min(samples, len(pool))])
        game['aux_plies'] = sorted(selected[:min(samples, AUXILIARY_SAMPLES, len(pool))])
    primary['all_plies'] = sorted(set(primary['plies']) | (set(alternate['plies']) if alternate else set()))
    primary['all_aux_plies'] = sorted(set(primary['aux_plies']) | (set(alternate['aux_plies']) if alternate else set()))
    primary['board_key'] = digest({key: primary[key] for key in ['moves', 'initialStones', 'komi', 'rules']})
    return primary, alternate


def game_key(signature, sgf, color):
    return hashlib.sha256((signature + '\0' + sgf + '\0' + color).encode()).hexdigest()


def position_key(tag, board_key, profile, turn):
    return hashlib.sha256(f'{tag}:{board_key}:{profile}:{turn}'.encode()).hexdigest()


def pack_result(result, game, turn, strong=False):
    root = result['rootInfo']
    if turn < len(game['moves']):
        logp, entropy = legacy.policy_at(result, game['indices'][turn], game['moves'][turn][0])
        p = np.asarray(result['policy'])
        gap = logp - np.log(max(float(p.max()), 1e-15))
    else:
        logp, entropy, gap = 0., 0., 0.
    values = [logp, entropy, gap]
    if strong:
        values += [float(root['scoreLead']), float(root['rawLead']), float(root['winrate'])]
    array = np.asarray(values, np.float32)
    if not np.isfinite(array).all():
        raise FloatingPointError('Nonfinite pretrained-teacher output')
    return array


def summarize_variant(game, human, strong):
    values, means = [], []
    for profile in PROFILES:
        data = np.asarray([human[(profile, p)] for p in game['plies']])
        logp, entropy = data[:, 0], data[:, 1]
        means.append(float(logp.mean()))
        values.extend([logp.mean(), logp.std(), np.exp(logp.mean()), entropy.mean(), np.quantile(-logp, .9)])
    values.extend(np.asarray(means[:-1]) - means[-1])
    values.extend([len(game['plies']), game['own_move_count'], game['handicap'], game['color'] == 'W', 1., game['komi']])
    sign = 1. if game['color'] == 'B' else -1.
    before = np.asarray([strong[p] for p in game['plies']])
    after = np.asarray([strong[p+1] for p in game['plies']])
    loss = sign * (before[:, 3] - after[:, 3])
    early = loss[np.asarray(game['plies']) < 100]
    values.extend([loss.mean(), np.median(loss), loss.std(), np.quantile(loss, .9),
        early.mean() if len(early) else 0., len(early), (sign * (before[:, 4]-after[:, 4])).mean(),
        (sign * (before[:, 5]-after[:, 5])).mean(), before[:, 0].mean(), np.abs(before[:, 3]).mean()])
    values.extend(statistics.summarize(game, human, strong, PROFILES))
    reference = np.asarray([human[(PROFILES[-1], p)][0] for p in game['aux_plies']])
    for profile in AUXILIARY_PROFILES:
        data = np.asarray([human[(profile, p)] for p in game['aux_plies']])
        logp, entropy = data[:, 0], data[:, 1]
        values.extend([logp.mean(), logp.std(), np.exp(logp.mean()), entropy.mean(), np.quantile(-logp, .9),
            (logp-reference).mean()])
    return np.asarray(values, np.float32)


def summarize(primary, alternate, human, strong):
    first = summarize_variant(primary, human, strong)
    second = summarize_variant(alternate, human, strong) - first if alternate else np.zeros_like(first)
    result = np.concatenate((first, second))
    if result.shape != (len(FEATURE_NAMES),) or not np.isfinite(result).all():
        raise ValueError('Invalid teacher feature dimensions/order')
    return result


class FeatureCache:
    def __init__(self, path=None):
        self.db = sqlite3.connect(path or ART / 'teacher_cache_v5.sqlite3')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA cache_size=-131072')
        self.db.execute('CREATE TABLE IF NOT EXISTS positions (key TEXT PRIMARY KEY, value BLOB NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS games (key TEXT PRIMARY KEY, value BLOB NOT NULL)')

    def get(self, table, key):
        if table not in ('positions', 'games'):
            raise ValueError('Invalid cache table')
        row = self.db.execute(f'SELECT value FROM {table} WHERE key=?', (key,)).fetchone()
        return None if row is None else np.frombuffer(row[0], np.float32)

    def put(self, table, key, value):
        if table not in ('positions', 'games'):
            raise ValueError('Invalid cache table')
        self.db.execute(f'INSERT OR REPLACE INTO {table} VALUES (?,?)', (key, np.asarray(value, np.float32).tobytes()))

    def close(self):
        self.db.commit()
        self.db.close()


def required_ids(parts):
    indices = []
    for name in parts:
        if name == 'test':
            indices.append(np.load(ART / 'test_sets_v5.npy'))
        else:
            indices.append(np.load(ART / f'{name}_meta_v5.npz')['indices'])
    flat = np.concatenate([a.ravel() for a in indices])
    return np.unique(flat[flat >= 0])


def source_rows(ids):
    db = sqlite3.connect(ART / 'source_games_v5.sqlite3')
    try:
        for start in range(0, len(ids), 512):
            selected = [int(i) for i in ids[start:start+512]]
            result = list(db.execute('SELECT gid,sgf,color FROM records WHERE gid IN (' + ','.join('?' for _ in selected) + ') ORDER BY gid', selected))
            if len(result) != len(selected):
                raise ValueError('Source index is missing required raw games')
            yield from result
    finally:
        db.close()


def engine_metadata(engine, human):
    engine.proc.stdin.write(json.dumps({'id': 'metadata', 'action': 'query_models'}) + '\n')
    engine.proc.stdin.flush()
    data = engine.events.get(timeout=600)
    models = data.get('models', [])
    if len(models) != 1 or models[0].get('usesHumanSLProfile') != human:
        raise ValueError(f'Unexpected pretrained model metadata: {data}')
    return data


def extract(parts, samples=SAMPLES, visits=VISITS, batch_games=128, limit=0, force=False, cache_path=None):
    value, paths = protocol(samples, visits)
    signature = value['signature']
    legacy.write_json(ART / 'teacher_protocol_v5.json', value)
    ids = required_ids(parts)
    if limit:
        ids = ids[:limit]
    cache = FeatureCache(cache_path)
    completed = reused = human_positions = strong_positions = 0
    started = time.monotonic()
    metadata = {}
    try:
        with contextlib.ExitStack() as stack:
            h = legacy.AnalysisEngine(paths['engine'], paths['human_model'], paths['config'], ART / 'human_v5.log', timeout=600)
            stack.callback(h.close)
            metadata['human'] = engine_metadata(h, True)
            s = legacy.AnalysisEngine(paths['engine'], paths['strong_model'], paths['config'], ART / 'strong_v5.log', timeout=600)
            stack.callback(s.close)
            metadata['strong'] = engine_metadata(s, False)
            rows = iter(source_rows(ids))
            while True:
                chunk = []
                for _ in range(batch_games):
                    row = next(rows, None)
                    if row is None:
                        break
                    gid, sgf, color = row
                    key = game_key(signature, sgf, color)
                    existing = None if force else cache.get('games', key)
                    if existing is not None:
                        reused += 1
                        completed += 1
                        continue
                    primary, alternate = variants(sgf, color, samples)
                    chunk.append((gid, key, primary, alternate))
                if not chunk:
                    if row is None:
                        break
                    continue
                human_data, strong_data, h_requests, s_requests, h_lookup, s_lookup = {}, {}, [], [], {}, {}
                for local, (gid, key, game, alternate) in enumerate(chunk):
                    human_data[gid], strong_data[gid] = {}, {}
                    common = {k: game[k] for k in ['moves', 'initialStones', 'rules', 'komi']}
                    common.update(boardXSize=19, boardYSize=19, initialPlayer=game['moves'][0][0], includePolicy=True)
                    for profile in ALL_HUMAN_PROFILES:
                        missing = []
                        for turn in (game['all_plies'] if profile in PROFILES else game['all_aux_plies']):
                            pk = position_key(value['human_tag'], game['board_key'], profile, turn)
                            record = None if force else cache.get('positions', pk)
                            if record is None:
                                missing.append(turn)
                            else:
                                human_data[gid][profile, turn] = record
                        if missing:
                            token = f'h{local}_{profile}'
                            h_requests.append({**common, 'id': token, 'moves': game['moves'][:max(missing)],
                                'analyzeTurns': missing, 'maxVisits': 1,
                                'overrideSettings': {'humanSLProfile': profile, 'ignorePreRootHistory': False}})
                            h_lookup[token] = (gid, game, profile)
                    missing = []
                    for turn in sorted({p for i in game['all_plies'] for p in (i, i+1)}):
                        pk = position_key(value['strong_tag'], game['board_key'], 'strong', turn)
                        record = None if force else cache.get('positions', pk)
                        if record is None:
                            missing.append(turn)
                        else:
                            strong_data[gid][turn] = record
                    if missing:
                        token = f's{local}'
                        s_requests.append({**common, 'id': token, 'moves': game['moves'][:max(missing)],
                            'analyzeTurns': missing, 'maxVisits': visits,
                            'overrideSettings': {'ignorePreRootHistory': False}})
                        s_lookup[token] = (gid, game)
                if h_requests:
                    output = h.analyze(h_requests)
                    for (token, turn), response in output.items():
                        gid, game, profile = h_lookup[token]
                        record = pack_result(response, game, turn)
                        human_data[gid][profile, turn] = record
                        cache.put('positions', position_key(value['human_tag'], game['board_key'], profile, turn), record)
                    human_positions += len(output)
                if s_requests:
                    output = s.analyze(s_requests)
                    for (token, turn), response in output.items():
                        gid, game = s_lookup[token]
                        record = pack_result(response, game, turn, strong=True)
                        strong_data[gid][turn] = record
                        cache.put('positions', position_key(value['strong_tag'], game['board_key'], 'strong', turn), record)
                    strong_positions += len(output)
                for gid, key, primary, alternate in chunk:
                    result = summarize(primary, alternate, human_data[gid], strong_data[gid])
                    cache.put('games', key, result)
                    completed += 1
                cache.db.commit()
                seconds = time.monotonic()-started
                print(f'V5 TEACHERS {parts} games={completed}/{len(ids)} cached={reused} human_positions={human_positions} strong_positions={strong_positions} seconds={seconds:.1f}', flush=True)
                if row is None:
                    break
    finally:
        cache.close()
    result = {'version': __version__, 'parts': parts, 'games': completed, 'reused_games': reused,
        'human_positions': human_positions, 'strong_positions': strong_positions,
        'seconds': time.monotonic()-started, 'metadata': metadata, 'protocol_signature': signature,
        'samples': samples, 'strong_visits': visits, 'force_recomputed': force}
    legacy.write_json(ART / ('extraction_' + '_'.join(parts) + ('_forced' if force else '') + '_v5.json'), result)
    return result


def feature_matrix(ids, samples=SAMPLES, visits=VISITS, cache_path=None):
    value, _ = protocol(samples, visits)
    cache = FeatureCache(cache_path)
    output = []
    try:
        for gid, sgf, color in source_rows(ids):
            key = game_key(value['signature'], sgf, color)
            row = cache.get('games', key)
            if row is None:
                raise ValueError(f'Teacher features not yet extracted for source row {gid}')
            output.append(row)
    finally:
        cache.close()
    array = np.asarray(output, np.float32)
    if array.shape != (len(ids), len(FEATURE_NAMES)) or not np.isfinite(array).all():
        raise ValueError('Incomplete teacher feature matrix')
    return array


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parts', nargs='+', choices=['train', 'calibration', 'validation', 'test'], default=['train', 'calibration'])
    parser.add_argument('--samples', type=int, default=SAMPLES)
    parser.add_argument('--visits', type=int, default=VISITS)
    parser.add_argument('--batch-games', type=int, default=128)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    print(json.dumps(extract(args.parts, args.samples, args.visits, args.batch_games, args.limit, args.force), indent=2), flush=True)
