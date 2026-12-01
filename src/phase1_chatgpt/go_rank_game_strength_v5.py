"""v5.0.0: learn per-game strength before aggregating a player's game set.

Training games and calibration games come from disjoint players. No second-stage
learner is trained on in-sample game probabilities; only held-out calibration
chooses an aggregation and a mixture with the frozen previous model.
"""
import numpy as np
from catboost import CatBoostClassifier, Pool
import go_rank_v1 as v1
import go_rank_v2 as v2
import go_rank_teacher_v5 as teacher

__version__ = '5.0.0'
CONFIG = dict(name='game_strength', group='game', depth=6, iterations=2500, learning_rate=.04, l2_leaf_reg=40)


def pool_probability(probability, indices, ids, aggregation):
    ids = np.asarray(ids)
    result = []
    for query in indices:
        members = query[query >= 0]
        local = np.searchsorted(ids, members)
        if np.any(local >= len(ids)) or not np.array_equal(ids[local], members):
            raise ValueError('Game posterior does not cover every query member')
        p = probability[local]
        if aggregation == 'arithmetic':
            p = p.mean(axis=0)
        elif aggregation == 'geometric':
            logp = np.log(np.maximum(p, 1e-15)).mean(axis=0)
            p = np.exp(logp-logp.max())
        else:
            raise ValueError('Unknown game-posterior aggregation')
        result.append(p / p.sum())
    return np.asarray(result)


def predict(model, data, aggregation):
    games, indices, ids = data
    if model.classes_.tolist() != list(range(10)):
        raise ValueError('Per-game rank class order differs')
    return pool_probability(model.predict_proba(games, thread_count=6), indices, ids, aggregation)


def develop(train_data, cal_data, cal_meta, parameters):
    train_games, _, train_ids = train_data
    cal_games, _, cal_ids = cal_data
    if np.any(train_ids >= 1_000_000) or np.any(cal_ids >= 1_000_000):
        raise ValueError('Unlabeled test source entered game training')
    model = CatBoostClassifier(**parameters(CONFIG))
    print('V5 GAME STRENGTH', len(train_ids), 'training games', len(cal_ids), 'calibration games', flush=True)
    model.fit(Pool(train_games, train_ids // 100000, feature_names=teacher.FEATURE_NAMES),
        eval_set=Pool(cal_games, cal_ids // 100000, feature_names=teacher.FEATURE_NAMES), early_stopping_rounds=120)
    model.save_model(str(teacher.ART / 'game_strength_development_v5.cbm'))
    probabilities, records = {}, []
    for aggregation in ['arithmetic', 'geometric']:
        name = 'game_' + aggregation
        p = predict(model, cal_data, aggregation)
        important = np.argsort(model.feature_importances_)[-15:][::-1]
        record = {**CONFIG, 'name': name, 'file_stem': 'game_strength', 'aggregation': aggregation,
            'selected_iterations': int(model.tree_count_), 'columns': list(range(len(teacher.FEATURE_NAMES))),
            'calibration': v2.scores(p, cal_meta['y'], cal_meta['indices'], cal_meta['players']),
            'top_features': [{'feature': 'game__' + teacher.FEATURE_NAMES[i], 'importance': float(model.feature_importances_[i])} for i in important]}
        records.append(record)
        probabilities[name] = p
        np.save(teacher.ART / f'{name}_cal_probability_v5.npy', p)
        print('V5 GAME CALIBRATION', name, record['calibration']['competition_score'], flush=True)
    return records, probabilities


def final(config, data, parameters):
    games = np.concatenate([part[0] for part in data])
    ids = np.concatenate([part[2] for part in data])
    if len(np.unique(ids)) != len(ids) or np.any(ids >= 1_000_000):
        raise ValueError('Duplicated or unlabeled source in full per-game fit')
    model = CatBoostClassifier(**parameters(config, config['selected_iterations']))
    print('V5 FULL GAME STRENGTH', len(ids), 'games', flush=True)
    model.fit(Pool(games, ids // 100000, feature_names=teacher.FEATURE_NAMES))
    model.save_model(str(teacher.ART / 'game_strength_final_v5.cbm'))
    return len(ids)
