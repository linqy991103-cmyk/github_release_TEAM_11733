"""Go rank prediction v2.0.0: supervised, permutation-invariant game-set models.

Player IDs define split/group boundaries only; no IDs, filenames or row numbers
enter the model. Calibration players select models; validation players are
evaluated only after selection. v1.0.0 artifacts remain unchanged.
"""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import gc
import json
import os
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo
os.environ.setdefault('OMP_NUM_THREADS', '8')
import numpy as np
from catboost import CatBoostClassifier, Pool
import go_rank_v1 as v1

__version__ = '2.0.0'
SEED = 20261109
ART = v1.HERE / 'artifacts_v2.0.0'
STATS = ['mean', 'std', 'q25', 'q50', 'q75']
NAMES = ['num_games'] + [f'{stat}__{name}' for stat in STATS for name in v1.feature_names()]
CONFIGS = [dict(name='set_depth6', depth=6, iterations=2000, learning_rate=0.07, l2_leaf_reg=10),
           dict(name='set_depth8', depth=8, iterations=2000, learning_rate=0.06, l2_leaf_reg=15),
           dict(name='set_depth7_seed2', depth=7, iterations=2200, learning_rate=0.06, l2_leaf_reg=12)]


def set_features(x):
    if not 1 <= len(x) <= 20:
        raise ValueError('A query must contain 1..20 games')
    quantiles = np.quantile(x, [.25, .5, .75], axis=0)
    return np.concatenate(([len(x)], x.mean(axis=0), x.std(axis=0), quantiles.ravel())).astype(np.float32)


def build_sets(x, y, players, colors, mask, repeats, seed):
    rng = np.random.default_rng(seed)
    groups = collections.defaultdict(list)
    for index in np.flatnonzero(mask):
        groups[(str(players[index]), int(y[index]), str(colors[index]))].append(int(index))
    count = sum(sum(len(indices) >= n for n in [5, 10, 15, 20]) for indices in groups.values()) * repeats
    result = np.empty((count, len(NAMES)), np.float32)
    indices_out = np.full((count, 20), -1, np.int32)
    labels = np.empty(count, np.int8)
    owners = np.empty(count, dtype=players.dtype)
    cursor = 0
    for (player, label, color), indices in sorted(groups.items()):
        for number in (5, 10, 15, 20):
            if len(indices) < number:
                continue
            for _ in range(repeats):
                selected = rng.choice(indices, number, replace=False)
                result[cursor] = set_features(x[selected])
                indices_out[cursor, :number] = selected
                labels[cursor], owners[cursor] = label, player
                cursor += 1
        if cursor and cursor % 20000 < 12:
            v1.log('GAME SETS', cursor, '/', count)
    return result, labels, indices_out, owners


def save_sets(name, result):
    x, y, indices, players = result
    np.save(ART / f'{name}_X.npy', x)
    np.savez_compressed(ART / f'{name}_meta.npz', y=y, indices=indices, players=players)
    v1.log('SAVED', name, x.shape)


def prepare():
    ART.mkdir(parents=True, exist_ok=True)
    x, y, players, hashes, colors = v1.load_training(v1.ARTIFACT)
    train, calibration, validation, split = v1.split_players(y, players, hashes)
    for name, mask, repeats, seed in [('train', train, 3, SEED + 101),
                                      ('calibration', calibration, 2, SEED + 102),
                                      ('validation', validation, 2, SEED + 103)]:
        if not (ART / f'{name}_meta.npz').exists():
            save_sets(name, build_sets(x, y, players, colors, mask, repeats, seed))
    v1.save_json(ART / 'split_audit_v2.json', {**split, 'version': __version__,
        'protocol': 'Same v1 player split. Repeated balanced player/color queries of size 5/10/15/20. Query windows may overlap within a split, never across players or SGF partitions.'})
    # Freeze v1 baseline probabilities for exactly the same generated queries.
    model = CatBoostClassifier()
    model.load_model(str(v1.ARTIFACT / 'validation_model_v1.cbm'))
    for name in ['calibration', 'validation']:
        meta = np.load(ART / f'{name}_meta.npz')
        included = np.unique(meta['indices'][meta['indices'] >= 0])
        game_prob = model.predict_proba(x[included], thread_count=8)
        position = np.full(len(x), -1, np.int32)
        position[included] = np.arange(len(included))
        baseline = []
        for idx in meta['indices']:
            selected = idx[idx >= 0]
            baseline.append(v1.aggregate(game_prob[position[selected]], 1.0, 0.6))
        np.save(ART / f'{name}_v1_probability.npy', np.asarray(baseline))
    v1.log('PREPARE COMPLETE')


def load_sets(name):
    return np.load(ART / f'{name}_X.npy', mmap_mode='r'), np.load(ART / f'{name}_meta.npz')


def scores(probability, truth, indices, players):
    prediction = v1.utility_decision(probability)
    count = (indices >= 0).sum(axis=1)
    result = {'queries': len(truth), 'players': len(np.unique(players)),
              'exact_accuracy': float(np.mean(prediction == truth)),
              'competition_score': v1.competition_score(truth, prediction),
              'by_num_games': {}, 'by_rank': {}}
    for number in [5, 10, 15, 20]:
        mask = count == number
        if mask.any():
            result['by_num_games'][str(number)] = {'queries': int(mask.sum()),
                'accuracy': float(np.mean(prediction[mask] == truth[mask])),
                'score': v1.competition_score(truth[mask], prediction[mask])}
    for label, rank in enumerate(v1.RANKS):
        mask = truth == label
        if mask.any():
            result['by_rank'][rank] = {'queries': int(mask.sum()),
                'score': v1.competition_score(truth[mask], prediction[mask])}
    return result


def temperature(probability, value):
    p = np.maximum(probability, 1e-9) ** (1. / value)
    return p / p.sum(axis=1, keepdims=True)


def parameters(config, final=False):
    params = {key: value for key, value in config.items() if key != 'name'}
    params.update(loss_function='MultiClass', task_type='GPU', devices='0', gpu_ram_part=0.70,
                  thread_count=8, random_seed=SEED + (1 if config['name'].endswith('seed2') else 0),
                  border_count=64, auto_class_weights='Balanced', allow_writing_files=False, verbose=200)
    return params


def develop():
    train_x, train_meta = load_sets('train')
    cal_x, cal_meta = load_sets('calibration')
    train_pool = Pool(train_x, train_meta['y'], feature_names=NAMES)
    cal_pool = Pool(cal_x, cal_meta['y'], feature_names=NAMES)
    report = {'version': __version__, 'seed': SEED, 'feature_dimension': len(NAMES),
              'user_reported_v1_public_score': 0.4456881,
              'user_reported_leader_score': 0.7685244,
              'selection_protocol': 'All model, iteration, ensemble and temperature choices use calibration players only. Validation players are evaluated after selection is frozen.',
              'candidates': []}
    probabilities = {}
    for config in CONFIGS:
        path = ART / f"{config['name']}_development_v2.cbm"
        model = CatBoostClassifier(**parameters(config))
        v1.log('DEVELOP', config)
        model.fit(train_pool, eval_set=cal_pool, early_stopping_rounds=140)
        model.save_model(str(path))
        prob = model.predict_proba(cal_pool)
        probabilities[config['name']] = prob
        np.save(ART / f"{config['name']}_cal_probability.npy", prob)
        item = {**config, 'selected_iterations': int(model.tree_count_),
                'calibration': scores(prob, cal_meta['y'], cal_meta['indices'], cal_meta['players'])}
        report['candidates'].append(item)
        v1.save_json(ART / 'development_progress_v2.json', report)
        v1.log('CALIBRATION', config['name'], item['calibration'])
        del model
        gc.collect()
    # Test ensembles only on calibration, preserving the independent player audit.
    import itertools
    choices = []
    names = list(probabilities)
    for count in range(1, len(names) + 1):
        for selected in itertools.combinations(names, count):
            p = np.mean([probabilities[name] for name in selected], axis=0)
            for t in (0.6, 0.8, 1., 1.25, 1.5):
                pred = v1.utility_decision(temperature(p, t))
                choices.append({'models': list(selected), 'temperature': t,
                                'score': v1.competition_score(cal_meta['y'], pred)})
    chosen = max(choices, key=lambda trial: trial['score'])
    report['selection_grid'] = choices
    report['selection'] = chosen
    # Freeze choices on disk before reading validation labels or probabilities.
    v1.save_json(ART / 'selection_frozen_v2.json', report)
    del train_pool, cal_pool, train_x, train_meta
    gc.collect()
    val_x, val_meta = load_sets('validation')
    val_prob = []
    for name in chosen['models']:
        model = CatBoostClassifier()
        model.load_model(str(ART / f'{name}_development_v2.cbm'))
        val_prob.append(model.predict_proba(val_x, thread_count=8))
    new_probability = temperature(np.mean(val_prob, axis=0), chosen['temperature'])
    old_probability = np.load(ART / 'validation_v1_probability.npy')
    report['validation_v1_same_queries'] = scores(old_probability, val_meta['y'], val_meta['indices'], val_meta['players'])
    report['validation_v2'] = scores(new_probability, val_meta['y'], val_meta['indices'], val_meta['players'])
    np.save(ART / 'validation_v2_probability.npy', new_probability)
    old_pred, new_pred = v1.utility_decision(old_probability), v1.utility_decision(new_probability)
    truth = val_meta['y']
    old_diff, new_diff = np.abs(old_pred - truth), np.abs(new_pred - truth)
    delta = ((new_diff == 0) + np.exp(-1) * (new_diff == 1)) - ((old_diff == 0) + np.exp(-1) * (old_diff == 1))
    unique = np.unique(val_meta['players'])
    per_player = np.array([delta[val_meta['players'] == player].mean() for player in unique])
    rng = np.random.default_rng(SEED + 104)
    bootstrap = np.array([rng.choice(per_player, len(per_player), replace=True).mean() for _ in range(2000)])
    report['paired_player_audit'] = {'mean_score_delta': float(delta.mean()),
        'equal_player_delta': float(per_player.mean()), 'player_bootstrap_95_percent': np.quantile(bootstrap, [.025, .975]).tolist(),
        'note': 'Overlapping query windows are clustered by player; this is not a leaderboard estimate or independent external test.'}
    report['validation_improves_v1'] = report['validation_v2']['competition_score'] > report['validation_v1_same_queries']['competition_score']
    v1.save_json(ART / 'development_report_v2.json', report)
    v1.log('FINAL AUDIT', {key: report[key] for key in ['selection', 'validation_v1_same_queries', 'validation_v2', 'paired_player_audit']})
    return report


def fit_full():
    report = json.loads((ART / 'development_report_v2.json').read_text(encoding='utf-8'))
    x, y, players, hashes, colors = v1.load_training(v1.ARTIFACT)
    if not (ART / 'full_meta.npz').exists():
        save_sets('full', build_sets(x, y, players, colors, np.ones(len(x), bool), 3, SEED + 105))
    del x, y, players, hashes, colors
    gc.collect()
    full_x, full_meta = load_sets('full')
    pool = Pool(full_x, full_meta['y'], feature_names=NAMES)
    for name in report['selection']['models']:
        config = next(item for item in CONFIGS if item['name'] == name).copy()
        config['iterations'] = next(item['selected_iterations'] for item in report['candidates'] if item['name'] == name)
        model = CatBoostClassifier(**parameters(config, final=True))
        v1.log('FULL REFIT', config, 'query_sets', len(full_x))
        model.fit(pool)
        model.save_model(str(ART / f'{name}_final_v2.cbm'))
    report['full_refit'] = {'source_games': 1_000_000, 'training_sets': len(full_x),
                           'training_players': len(np.unique(full_meta['players']))}
    v1.save_json(ART / 'development_report_v2.json', report)


def predict():
    report = json.loads((ART / 'development_report_v2.json').read_text(encoding='utf-8'))
    records, x, slices, inputs = v1.load_test(v1.TEST)
    set_x = np.asarray([set_features(x[start:end]) for start, end in slices], np.float32)
    probabilities = []
    models = []
    for name in report['selection']['models']:
        path = ART / f'{name}_final_v2.cbm'
        model = CatBoostClassifier()
        model.load_model(str(path))
        probabilities.append(model.predict_proba(set_x, thread_count=8))
        models.append({'file': str(path), 'sha256': v1.file_sha(path)})
    probability = temperature(np.mean(probabilities, axis=0), report['selection']['temperature'])
    predictions = v1.utility_decision(probability)
    lookup = {record['question_id']: v1.RANKS[label] for record, label in zip(records, predictions)}
    template = list(v1.rows(v1.TEST / 'sample_submission_rank.csv'))
    stamp = dt.datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    path = v1.SUBMIT / f'submission_rank_v{__version__}_{stamp}.csv'
    import csv
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['question_id', 'pred_rank'], lineterminator='\n')
        writer.writeheader()
        writer.writerows({'question_id': row['question_id'], 'pred_rank': lookup[row['question_id']]} for row in template)
    check = v1.check_submission(path, v1.TEST)
    np.savez_compressed(ART / 'test_predictions_v2.npz', question_id=np.array([row['question_id'] for row in records]),
                        probability=probability, set_features=set_x, prediction=predictions)
    result = {'version': __version__, 'submission': str(path), 'check': check, 'models': models,
              'selection': report['selection'], 'inputs': inputs,
              'source_sha256': v1.file_sha(__file__), 'v1_source_sha256': v1.file_sha(v1.__file__)}
    v1.save_json(ART / 'submission_report_v2.json', result)
    v1.log('SUBMISSION READY', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['all', 'prepare', 'develop', 'fit', 'predict'], default='all')
    args = parser.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    if args.mode in ('all', 'prepare'):
        prepare()
    if args.mode in ('all', 'develop'):
        develop()
    if args.mode in ('all', 'fit'):
        fit_full()
    if args.mode in ('all', 'predict'):
        predict()


if __name__ == '__main__':
    main()
