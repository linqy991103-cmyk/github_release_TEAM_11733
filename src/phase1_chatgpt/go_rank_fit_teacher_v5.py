"""v5.0.0: supervised teacher-feature query models and frozen-v4 fusion.

All model/fusion choices use calibration players. Validation is evaluated only
after the choice is saved. The reused validation audit is not a new blind test.
"""
import argparse
import gc
import json
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
import go_rank_v1 as v1
import go_rank_v2 as v2
import go_rank_engine_v5 as legacy
import go_rank_teacher_v5 as teacher
import go_rank_native_features_v5 as native
import go_rank_game_strength_v5 as game_strength

__version__ = '5.0.0'
ART = teacher.ART
TEACHER_SET_NAMES = ['num_games'] + [f'{stat}__{name}' for stat in ['mean', 'std', 'q25', 'q50', 'q75'] for name in teacher.FEATURE_NAMES]
SET_NAMES = TEACHER_SET_NAMES + native.NAMES
GAME_DATA = {}
CONFIGS = [dict(name='metadata_depth3', group='metadata', diagnostic_only=True, depth=3, iterations=1500, learning_rate=.05, l2_leaf_reg=20),
    dict(name='human_depth4', group='human', depth=4, iterations=2000, learning_rate=.05, l2_leaf_reg=20),
    dict(name='quality_depth4', group='quality', depth=4, iterations=2000, learning_rate=.05, l2_leaf_reg=20),
    dict(name='combined_depth4', group='all', depth=4, iterations=2500, learning_rate=.05, l2_leaf_reg=20),
    dict(name='combined_depth6', group='all', depth=6, iterations=2500, learning_rate=.04, l2_leaf_reg=30),
    dict(name='ordinal_depth4', group='all', regression=True, depth=4, iterations=2500, learning_rate=.04, l2_leaf_reg=20),
    dict(name='native_depth6_control', group='native', diagnostic_only=True, depth=6, iterations=2500, learning_rate=.04, l2_leaf_reg=30),
    dict(name='joint_depth4', group='joint', depth=4, iterations=2500, learning_rate=.04, l2_leaf_reg=30),
    dict(name='joint_depth6', group='joint', depth=6, iterations=2500, learning_rate=.04, l2_leaf_reg=30)]


def pool_games(games, indices, global_ids):
    global_ids = np.asarray(global_ids)
    output = np.empty((len(indices), len(TEACHER_SET_NAMES)), np.float32)
    for i, query in enumerate(indices):
        selected = query[query >= 0]
        local = np.searchsorted(global_ids, selected)
        if np.any(local >= len(global_ids)) or not np.array_equal(global_ids[local], selected):
            raise ValueError('Game features do not cover every query member')
        output[i] = v2.set_features(games[local])
    return output


def set_columns(group):
    if group == 'all':
        return np.arange(len(TEACHER_SET_NAMES))
    if group == 'joint':
        return np.arange(len(SET_NAMES))
    if group == 'native':
        return np.asarray([0] + list(range(len(TEACHER_SET_NAMES), len(SET_NAMES))))
    width = len(teacher.BASE_NAMES)
    human_count = len(teacher.PROFILES) * len(teacher.STATS) + len(teacher.PROFILES)-1
    metadata = set(range(human_count, human_count+6))
    if group not in ('human', 'quality', 'metadata'):
        raise ValueError('Unknown feature ablation group')
    human_ids = set(range(human_count)) | {i for i, name in enumerate(teacher.BASE_NAMES)
        if name.startswith(('human_gap_', 'ratio_', 'aux_')) or name.endswith('_likelihood_ratio')}
    quality_ids = set(range(human_count+6, width)) - human_ids
    feature_ids = human_ids if group == 'human' else (quality_ids if group == 'quality' else set())
    feature_ids |= metadata
    feature_ids |= {i+width for i in tuple(feature_ids)}
    return np.asarray([0] + [1 + stat*len(teacher.FEATURE_NAMES)+i for stat in range(5) for i in sorted(feature_ids)])


def prepare_set(name):
    meta = np.load(ART / f'{name}_meta_v5.npz')
    ids = np.unique(meta['indices'][meta['indices'] >= 0])
    active = json.loads((ART / 'teacher_protocol_v5.json').read_text(encoding='utf-8'))
    games = teacher.feature_matrix(ids, samples=active['samples'], visits=active['strong_visits'])
    GAME_DATA[name] = (games, meta['indices'], ids)
    output = pool_games(games, meta['indices'], ids)
    np.save(ART / f'{name}_X_teacher_v5.npy', output)
    return np.concatenate((output, native.development(name, meta)), axis=1), meta


def prior_calibration():
    old = teacher.HERE / 'artifacts_v4.0.0'
    selection = json.loads((old / 'selection_v4.json').read_text(encoding='utf-8'))
    previous = np.load(old / 'previous_calibration_v4.npy')
    probability = (1-selection['new_weight']) * previous
    probability += selection['new_weight'] * np.mean([np.load(old / f'{name}_cal_probability_v4.npy')
        for name in selection['models']], axis=0)
    probability = v2.temperature(probability, selection['temperature'])
    truth = np.load(ART / 'calibration_meta_v5.npz')['y']
    if abs(v1.competition_score(truth, v1.utility_decision(probability)) - selection['score']) > 1e-8:
        raise ValueError('Saved v4 calibration artifacts differ from their frozen selection')
    return probability


def ordinal_probability(value, sigma):
    raw = -.5 * ((np.asarray(value)[:, None] - np.arange(10)[None]) / sigma)**2
    raw -= raw.max(axis=1, keepdims=True)
    p = np.exp(raw)
    return p / p.sum(axis=1, keepdims=True)


def params(config, iterations=None):
    result = {key: value for key, value in config.items() if key in ['depth', 'iterations', 'learning_rate', 'l2_leaf_reg']}
    if iterations:
        result['iterations'] = iterations
    result.update(loss_function='RMSE' if config.get('regression') else 'MultiClass', task_type='GPU', devices='0',
        gpu_ram_part=.65, thread_count=6, random_seed=20261109, border_count=64, allow_writing_files=False, verbose=400)
    if not config.get('regression'):
        result['auto_class_weights'] = 'Balanced'
    return result


def model_for(config):
    return CatBoostRegressor() if config.get('regression') else CatBoostClassifier()


def develop():
    train, train_meta = prepare_set('train')
    cal, cal_meta = prepare_set('calibration')
    probabilities, records = {}, []
    for config in CONFIGS:
        columns = set_columns(config['group'])
        names = [SET_NAMES[i] for i in columns]
        cls = CatBoostRegressor if config.get('regression') else CatBoostClassifier
        model = cls(**params(config))
        print('V5 DEVELOP', config, 'columns', len(columns), flush=True)
        model.fit(Pool(train[:, columns], train_meta['y'], feature_names=names),
                  eval_set=Pool(cal[:, columns], cal_meta['y'], feature_names=names), early_stopping_rounds=120)
        model.save_model(str(ART / f"{config['name']}_development_v5.cbm"))
        record = {**config, 'selected_iterations': int(model.tree_count_), 'columns': columns.tolist()}
        if config.get('regression'):
            value = model.predict(cal[:, columns])
            sigma = max([.5, .75, 1., 1.25, 1.5], key=lambda s: v1.competition_score(cal_meta['y'], v1.utility_decision(ordinal_probability(value, s))))
            record['sigma'] = sigma
            probability = ordinal_probability(value, sigma)
        else:
            if model.classes_.tolist() != list(range(10)):
                raise ValueError('Unexpected classifier class order')
            probability = model.predict_proba(cal[:, columns])
        records.append(record)
        probabilities[config['name']] = probability
        np.save(ART / f"{config['name']}_cal_probability_v5.npy", probability)
        record['calibration'] = v2.scores(probability, cal_meta['y'], cal_meta['indices'], cal_meta['players'])
        important = np.argsort(model.feature_importances_)[-15:][::-1]
        record['top_features'] = [{'feature': names[i], 'importance': float(model.feature_importances_[i])} for i in important]
        print('V5 CALIBRATION', config['name'], record['calibration']['competition_score'], flush=True)
    game_records, game_probabilities = game_strength.develop(GAME_DATA['train'], GAME_DATA['calibration'], cal_meta, params)
    records.extend(game_records)
    probabilities.update(game_probabilities)
    previous = prior_calibration()
    combinations = [[item['name']] for item in records if not item.get('diagnostic_only')] + [
        ['combined_depth4', 'combined_depth6'], ['combined_depth4', 'ordinal_depth4'],
        ['combined_depth4', 'combined_depth6', 'ordinal_depth4'], ['joint_depth4', 'joint_depth6'],
        ['joint_depth6', 'combined_depth6'], ['game_arithmetic', 'game_geometric'],
        ['joint_depth6', 'game_geometric'], ['combined_depth6', 'game_geometric']]
    choices = []
    for names in combinations:
        probability = np.mean([probabilities[name] for name in names], axis=0)
        for weight in [0., .25, .5, .75, 1.]:
            for temperature in [.6, .8, 1., 1.25]:
                combined = v2.temperature((1-weight)*previous + weight*probability, temperature)
                choices.append({'models': names, 'teacher_weight': weight, 'temperature': temperature,
                    'score': v1.competition_score(cal_meta['y'], v1.utility_decision(combined))})
    selected = max(choices, key=lambda item: item['score'])
    report = {'version': __version__, 'selection': selected, 'candidates': records, 'calibration_grid': choices,
              'previous_calibration': v2.scores(previous, cal_meta['y'], cal_meta['indices'], cal_meta['players']),
              'protocol': 'All new choices selected on fixed player-disjoint calibration. Save this selection before extracting/evaluating validation.'}
    report['inference_sources'] = {str(path): legacy.sha256(path) for path in [__file__, native.__file__, game_strength.__file__]}
    active = json.loads((ART / 'teacher_protocol_v5.json').read_text(encoding='utf-8'))
    frozen, _ = teacher.protocol(active['samples'], active['strong_visits'])
    report['teacher_protocol_signature'] = frozen['signature']
    legacy.write_json(ART / 'teacher_protocol_frozen_v5.json', frozen)
    legacy.write_json(ART / 'selection_frozen_v5.json', report)
    legacy.write_json(ART / 'selection_v5.json', selected)
    print('V5 FROZEN CALIBRATION SELECTION', selected, flush=True)
    return report


def predicted_models(features, report, full=False, game_data=None):
    result = []
    suffix = 'final' if full else 'development'
    for name in report['selection']['models']:
        config = next(item for item in report['candidates'] if item['name'] == name)
        model = model_for(config)
        stem = config.get('file_stem', name)
        model.load_model(str(ART / f'{stem}_{suffix}_v5.cbm'))
        if config['group'] == 'game':
            if game_data is None:
                raise ValueError('Per-game model requires its actual game features')
            result.append(game_strength.predict(model, game_data, config['aggregation']))
            continue
        subset = features[:, config['columns']]
        p = ordinal_probability(model.predict(subset), config['sigma']) if config.get('regression') else model.predict_proba(subset, thread_count=6)
        result.append(p)
    return np.mean(result, axis=0)


def evaluate():
    report = json.loads((ART / 'selection_frozen_v5.json').read_text(encoding='utf-8'))
    features, meta = prepare_set('validation')
    new = predicted_models(features, report, game_data=GAME_DATA['validation'])
    previous = np.load(teacher.HERE / 'artifacts_v4.0.0' / 'validation_final_probability_v4.npy')
    selected = report['selection']
    combined = v2.temperature((1-selected['teacher_weight'])*previous + selected['teacher_weight']*new, selected['temperature'])
    report['previous_same_queries'] = v2.scores(previous, meta['y'], meta['indices'], meta['players'])
    report['teacher_same_queries'] = v2.scores(new, meta['y'], meta['indices'], meta['players'])
    report['combined_same_queries'] = v2.scores(combined, meta['y'], meta['indices'], meta['players'])
    np.save(ART / 'validation_final_probability_v5.npy', combined)
    legacy.write_json(ART / 'development_report_v5.json', report)
    print('V5 PAIRED VALIDATION', report['previous_same_queries'], report['combined_same_queries'], flush=True)
    return report


def fit_full():
    report = json.loads((ART / 'development_report_v5.json').read_text(encoding='utf-8'))
    if report['selection']['teacher_weight'] <= 0:
        raise RuntimeError('Calibration did not select a new teacher model; do not relabel the v4 CSV as v5')
    if report['combined_same_queries']['competition_score'] <= report['previous_same_queries']['competition_score']:
        raise RuntimeError('No paired development-audit improvement to recommend')
    parts = ['train', 'calibration', 'validation']
    has_native = any(next(c for c in report['candidates'] if c['name'] == name)['group'] == 'joint'
                     for name in report['selection']['models'])
    arrays = []
    for name in parts:
        data = np.load(ART / f'{name}_X_teacher_v5.npy')
        if has_native:
            meta = np.load(ART / f'{name}_meta_v5.npz')
            data = np.concatenate((data, native.final(name, meta)), axis=1)
        arrays.append(data)
    features = np.concatenate(arrays)
    truth = np.concatenate([np.load(ART / f'{name}_meta_v5.npz')['y'] for name in parts])
    game_models, game_count = set(), 0
    for name in report['selection']['models']:
        config = next(item for item in report['candidates'] if item['name'] == name)
        if config['group'] == 'game':
            if config['file_stem'] not in game_models:
                data = []
                active = json.loads((ART / 'teacher_protocol_frozen_v5.json').read_text(encoding='utf-8'))
                for part in parts:
                    meta = np.load(ART / f'{part}_meta_v5.npz')
                    ids = np.unique(meta['indices'][meta['indices'] >= 0])
                    data.append((teacher.feature_matrix(ids, active['samples'], active['strong_visits']), meta['indices'], ids))
                game_count = game_strength.final(config, data, params)
                game_models.add(config['file_stem'])
            continue
        cls = CatBoostRegressor if config.get('regression') else CatBoostClassifier
        model = cls(**params(config, config['selected_iterations']))
        columns = config['columns']
        print('V5 FULL META MODEL', name, 'queries', len(truth), 'iterations', config['selected_iterations'], flush=True)
        model.fit(Pool(features[:, columns], truth, feature_names=[SET_NAMES[i] for i in columns]))
        model.save_model(str(ART / f'{name}_final_v5.cbm'))
    legacy.write_json(ART / 'full_fit_report_v5.json', {'version': __version__, 'queries': len(truth),
        'models': report['selection']['models'], 'per_game_models': sorted(game_models), 'per_game_full_fit_games': game_count,
        'source_game_counts': json.loads((ART / 'source_audit_v5.json').read_text(encoding='utf-8'))['unique_games'],
        'note': 'Meta-model refit includes extracted train/calibration/validation games. The rest of the million-game source is not re-encoded in this v5 run; external pretrained teachers remain fixed.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['develop', 'evaluate', 'full'], default='develop')
    args = parser.parse_args()
    {'develop': develop, 'evaluate': evaluate, 'full': fit_full}[args.mode]()
