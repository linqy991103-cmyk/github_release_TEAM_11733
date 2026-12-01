"""v5.0.0-alpha.1: external-teacher feature prototype, not a trained submission.

Protocol reference: https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md
The human model's scores are never used as strong-engine move-quality scores.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import queue
import re
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
import numpy as np

__version__ = '5.0.0-alpha.1'
HERE = Path(__file__).resolve().parent
ART = HERE / 'artifacts_v5.0.0-alpha.1'
EXTERNAL = ART / 'external'
PROFILES = ['rank_' + rank for rank in ['10k', '8k', '6k', '4k', '2k', '1d', '3d', '5d', '7d', '9d']]
POLICY_STATS = ['logp_mean', 'logp_std', 'geomean', 'entropy_mean', 'surprisal_q90']
QUALITY_STATS = ['loss_mean', 'loss_median', 'loss_std', 'loss_q90', 'loss_first100_mean',
                 'loss_first100_count', 'raw_loss_mean', 'winrate_drop_mean',
                 'strong_policy_logp_mean', 'before_abs_scorelead_mean']
FEATURE_NAMES = ([f'{p}_{s}' for p in PROFILES for s in POLICY_STATS]
    + [f'logp_vs_9d_{p}' for p in PROFILES[:-1]]
    + ['sample_count', 'own_move_count', 'handicap', 'is_white', 'has_strong', 'reference_komi']
    + QUALITY_STATS)
MOVE = re.compile(r';\s*([BW])\[([a-s]{2}|tt|)\]')
COLUMNS = 'ABCDEFGHJKLMNOPQRST'
HANDICAP_STONES = {2: ['pd', 'dp'], 3: ['pd', 'dp', 'dd'], 4: ['pd', 'dp', 'dd', 'pp'],
    5: ['pd', 'dp', 'dd', 'pp', 'jj'], 6: ['pd', 'dp', 'dd', 'pp', 'dj', 'pj'],
    7: ['pd', 'dp', 'dd', 'pp', 'dj', 'pj', 'jj'],
    8: ['pd', 'dp', 'dd', 'pp', 'dj', 'pj', 'jd', 'jp'],
    9: ['pd', 'dp', 'dd', 'pp', 'dj', 'pj', 'jd', 'jp', 'jj']}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def coordinate(sgf_point):
    """SGF aa is top-left A19; policy index is y*19+x, not v4's x*19+y."""
    if sgf_point in ('', 'tt'):
        return 'pass', 361
    if len(sgf_point) != 2 or not all('a' <= c <= 's' for c in sgf_point):
        raise ValueError(f'Invalid 19x19 SGF point: {sgf_point!r}')
    x, y = ord(sgf_point[0]) - 97, ord(sgf_point[1]) - 97
    return f'{COLUMNS[x]}{19-y}', y * 19 + x


def parse_game(sgf, color, samples=12, handicap_color_mode=None):
    if color not in ('B', 'W') or samples < 1:
        raise ValueError('Color must be B/W and samples must be positive')
    if sgf.count('(') != 1 or sgf.count(')') != 1:
        raise ValueError('Only a single main-line SGF is supported')
    if 'SZ[19]' not in sgf or re.search(r'\b(?:AB|AW)\[', sgf):
        raise ValueError('Requires supplied 19x19 dataset format without AB/AW; restoration uses the provisional official Q13 table')
    hd = re.search(r'(?:HD|HA)\[(\d+)\]', sgf)
    handicap = int(hd.group(1)) if hd else 0
    if not 0 <= handicap <= 9:
        raise ValueError('Unsupported handicap count')
    if handicap_color_mode not in (None, 'raw', 'actual'):
        raise ValueError('handicap_color_mode must be raw or actual')
    if handicap >= 2 and handicap_color_mode is None:
        raise ValueError('Official Q13 has unresolved alternatives for color: explicitly choose raw or actual; no silent inference')
    if handicap >= 2 and handicap_color_mode == 'raw':
        color = 'W' if color == 'B' else 'B'
    found = MOVE.findall(sgf)
    if len(found) != len(re.findall(r';\s*[BW]\[', sgf)):
        raise ValueError('Unparsed SGF move')
    moves, indices = [], []
    for player, point in found:
        if handicap >= 2:
            player = 'W' if player == 'B' else 'B'
        gtp, index = coordinate(point)
        moves.append([player, gtp])
        indices.append(index)
    own = [p for p, (player, _) in enumerate(moves) if player == color]
    # Exclude consecutive-color setup placements and ambiguous turn boundaries.
    eligible = [p for p in own if (p == 0 or moves[p-1][0] != color)
                and (p+1 == len(moves) or moves[p+1][0] != color)]
    if not eligible:
        raise ValueError('No eligible target moves')
    count = min(samples, len(eligible))
    take = np.floor((np.arange(count) + .5) * len(eligible) / count).astype(int)
    plies = [eligible[i] for i in take]
    initial = [['B', coordinate(point)[0]] for point in HANDICAP_STONES.get(handicap, [])]
    return {'moves': moves, 'indices': indices, 'plies': plies, 'color': color,
            'own_move_count': len(own), 'handicap': handicap, 'initialStones': initial,
            'rules': 'japanese', 'komi': 6.5 if handicap == 0 else .5,
            'handicap_color_mode': handicap_color_mode}


def requests_for_game(game, token, komi=None, visits=32, strong=True):
    komi = game['komi'] if komi is None else komi
    common = {'boardXSize': 19, 'boardYSize': 19, 'rules': game['rules'], 'komi': komi,
              'initialStones': game['initialStones'],
              'initialPlayer': game['moves'][0][0], 'includePolicy': True}
    human = []
    for profile in PROFILES:
        human.append({**common, 'id': f'{token}:human:{profile}',
            'moves': game['moves'][:max(game['plies'])], 'analyzeTurns': game['plies'], 'maxVisits': 1,
            'overrideSettings': {'humanSLProfile': profile, 'ignorePreRootHistory': False}})
    turns = sorted({p for i in game['plies'] for p in (i, i+1)})
    quality = {**common, 'id': f'{token}:strong', 'moves': game['moves'][:max(turns)],
               'analyzeTurns': turns, 'maxVisits': visits,
               'overrideSettings': {'ignorePreRootHistory': False}}
    return human, quality if strong else None


def policy_at(result, index, target):
    if result.get('rootInfo', {}).get('currentPlayer') != target:
        raise ValueError('Engine player-to-move differs from the target player')
    policy = np.asarray(result['policy'], dtype=np.float64)
    if policy.shape != (362,) or not np.isfinite(policy).all():
        raise ValueError('Invalid engine policy')
    if policy[index] < 0:
        raise ValueError('Observed move is illegal according to the engine; do not silently clip it')
    positive = policy[policy > 0]
    if abs(positive.sum() - 1.) > .005:
        raise ValueError('Policy does not sum to one')
    return float(np.log(max(policy[index], 1e-15))), float(-(positive * np.log(positive)).sum())


def features_from_results(game, token, human_results, strong_results=None, komi=None):
    komi = game['komi'] if komi is None else komi
    values, log_means = [], []
    for profile in PROFILES:
        rows = [human_results[(f'{token}:human:{profile}', p)] for p in game['plies']]
        measured = [policy_at(row, game['indices'][p], game['color']) for row, p in zip(rows, game['plies'])]
        logp, entropy = np.asarray(measured).T
        log_means.append(logp.mean())
        values.extend([logp.mean(), logp.std(), np.exp(logp.mean()), entropy.mean(), np.quantile(-logp, .9)])
    values.extend(np.asarray(log_means[:-1]) - log_means[-1])
    values.extend([len(game['plies']), game['own_move_count'], game['handicap'], game['color'] == 'W',
                   strong_results is not None, komi])
    if strong_results is None:
        values.extend(np.zeros(len(QUALITY_STATS)))
    else:
        loss, raw_loss, win_drop, priors, leads = [], [], [], [], []
        sign = 1 if game['color'] == 'B' else -1
        for p in game['plies']:
            before = strong_results[(f'{token}:strong', p)]
            after = strong_results[(f'{token}:strong', p+1)]
            b, a = before['rootInfo'], after['rootInfo']
            priors.append(policy_at(before, game['indices'][p], game['color'])[0])
            # Engine config fixes BOTH evaluations to BLACK perspective.
            # Negative losses are retained: shallow-search evaluations can be noisy.
            loss.append(sign * (float(b['scoreLead']) - float(a['scoreLead'])))
            raw_loss.append(sign * (float(b['rawLead']) - float(a['rawLead'])))
            win_drop.append(sign * (float(b['winrate']) - float(a['winrate'])))
            leads.append(abs(float(b['scoreLead'])))
        loss = np.asarray(loss)
        early = loss[np.asarray(game['plies']) < 100]
        values.extend([loss.mean(), np.median(loss), loss.std(), np.quantile(loss, .9),
                       early.mean() if len(early) else 0., len(early), np.mean(raw_loss),
                       np.mean(win_drop), np.mean(priors), np.mean(leads)])
    features = np.asarray(values, np.float32)
    if features.shape != (len(FEATURE_NAMES),) or not np.isfinite(features).all():
        raise ValueError('Nonfinite or misordered external-teacher features')
    return features


class AnalysisEngine:
    """Bounded asynchronous JSONL transport; no shell, no network, no rank labels."""
    def __init__(self, executable, model, config, log_path, timeout=240):
        self.events, self.timeout = queue.Queue(), timeout
        self.stderr = Path(log_path).open('ab')
        self.proc = subprocess.Popen([str(executable), 'analysis', '-config', str(config), '-model', str(model)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
            text=True, encoding='utf-8', bufsize=1, cwd=Path(executable).parent,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        def reader():
            try:
                for line in self.proc.stdout:
                    try:
                        self.events.put(json.loads(line))
                    except json.JSONDecodeError:
                        self.events.put({'transport_error': line[:400]})
            finally:
                self.events.put({'transport_error': 'engine stdout closed'})
        self.reader = threading.Thread(target=reader, daemon=True)
        self.reader.start()

    def analyze(self, requests):
        expected = {(q['id'], turn) for q in requests for turn in q['analyzeTurns']}
        results = {}
        for request in requests:
            self.proc.stdin.write(json.dumps(request, separators=(',', ':')) + '\n')
        self.proc.stdin.flush()
        deadline = time.monotonic() + self.timeout
        while len(results) < len(expected):
            try:
                result = self.events.get(timeout=max(.01, deadline - time.monotonic()))
            except queue.Empty as error:
                raise TimeoutError('KataGo analysis timed out; inspect the engine stderr log') from error
            if 'error' in result or 'transport_error' in result:
                raise RuntimeError(f'KataGo: {result}')
            if 'warning' in result:
                raise RuntimeError(f'Unsupported or ambiguous engine settings: {result}')
            if result.get('isDuringSearch', False):
                continue
            key = (result.get('id'), result.get('turnNumber'))
            if key not in expected or key in results:
                raise ValueError(f'Unexpected or duplicate engine response: {key}')
            results[key] = result
        return results

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait(timeout=15)
        finally:
            self.stderr.close()


def resource_paths():
    return {'engine': EXTERNAL / 'engine' / 'katago.exe',
            'human_model': EXTERNAL / 'b18c384nbt-humanv0.bin.gz',
            'strong_model': EXTERNAL / 'strong.bin.gz', 'config': ART / 'analysis_v5.cfg'}


def check_resources(human_only=False):
    ART.mkdir(parents=True, exist_ok=True)
    resources = resource_paths()
    required = [key for key in resources if key != 'strong_model' or not human_only]
    missing = [str(resources[key]) for key in required if not resources[key].is_file()]
    if resources['config'].is_file() and not re.search(r'^\s*reportAnalysisWinratesAs\s*=\s*BLACK\s*$',
            resources['config'].read_text(encoding='utf-8'), re.MULTILINE):
        raise ValueError('Score-loss features require reportAnalysisWinratesAs = BLACK')
    result = {'version': __version__, 'status': 'blocked_missing_resources' if missing else 'ready_for_engine_smoke_test',
              'missing': missing, 'feature_count': len(FEATURE_NAMES), 'profiles': PROFILES,
              'trained': False, 'competition_submission_created': False,
              'note': 'Unit tests use protocol fixtures; real engine validation and benchmark require downloaded weights.'}
    write_json(ART / 'resource_check_v5.json', result)
    return result


def extract_csv(source, limit, samples=12, human_only=False, handicap_color_mode=None):
    if limit < 0:
        raise ValueError('limit must be nonnegative')
    status = check_resources(human_only)
    if status['missing']:
        raise FileNotFoundError('Required external resources are missing: ' + '; '.join(status['missing']))
    paths = resource_paths()
    fingerprint = {'version': __version__, 'samples': samples, 'profiles': PROFILES,
        'extractor_source_sha256': sha256(__file__),
        'komi_even': 6.5, 'komi_handicap': .5, 'rules': 'japanese',
        'handicap_color_mode': handicap_color_mode,
        'handicap_interpretation_source': 'Official Q&A Q11-Q14; Q13/color definition remains provisional.',
        'strong_visits': 32, 'human_only': human_only,
        'files': {key: sha256(value) for key, value in paths.items() if key != 'strong_model' or not human_only}}
    run_key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    write_json(ART / f'feature_protocol_{run_key[:16]}.json', fingerprint)
    cache = sqlite3.connect(ART / 'teacher_features_v5.sqlite3')
    cache.execute('CREATE TABLE IF NOT EXISTS features (key TEXT PRIMARY KEY, value BLOB NOT NULL)')
    human = AnalysisEngine(paths['engine'], paths['human_model'], paths['config'], ART / 'human_engine_v5.log')
    strong = None
    try:
        if not human_only:
            strong = AnalysisEngine(paths['engine'], paths['strong_model'], paths['config'], ART / 'strong_engine_v5.log')
        started, completed, reused = time.monotonic(), 0, 0
        with Path(source).open(encoding='utf-8-sig', newline='') as stream:
            for row_index, row in enumerate(csv.DictReader(stream)):
                if limit and completed >= limit:
                    break
                if 'sgf_content' not in row or 'color' not in row:
                    raise ValueError('Prototype input must be a training-format CSV with sgf_content,color')
                # Rank, player ID and game ID deliberately excluded from the model cache key and requests.
                key = hashlib.sha256((run_key + '\0' + row['sgf_content'] + '\0' + row['color']).encode()).hexdigest()
                if cache.execute('SELECT 1 FROM features WHERE key=?', (key,)).fetchone():
                    reused += 1
                else:
                    game = parse_game(row['sgf_content'], row['color'], samples, handicap_color_mode)
                    requests, quality_request = requests_for_game(game, key, strong=not human_only)
                    hp = human.analyze(requests)
                    sp = strong.analyze([quality_request]) if strong else None
                    vector = features_from_results(game, key, hp, sp)
                    cache.execute('INSERT INTO features VALUES (?,?)', (key, vector.tobytes()))
                    cache.commit()
                completed += 1
                print(f'v{__version__} rows={completed} cached={reused} seconds={time.monotonic()-started:.1f}', flush=True)
        write_json(ART / 'extraction_run_v5.json', {'version': __version__, 'source': str(Path(source).resolve()),
            'source_sha256': sha256(source), 'protocol_key': run_key, 'rows': completed, 'cached': reused,
            'seconds': time.monotonic()-started, 'training_or_submission': False})
    finally:
        human.close()
        if strong:
            strong.close()
        cache.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--limit', type=int, default=2, help='Pilot limit; 0 means entire CSV')
    parser.add_argument('--samples', type=int, default=12)
    parser.add_argument('--human-only', action='store_true')
    parser.add_argument('--handicap-color-mode', choices=['raw', 'actual'], help='Explicitly resolve provisional official Q13 color alternatives for HD>=2')
    args = parser.parse_args()
    if args.check or not args.source:
        print(json.dumps(check_resources(args.human_only), indent=2, ensure_ascii=False))
    else:
        extract_csv(args.source, args.limit, args.samples, args.human_only, args.handicap_color_mode)
