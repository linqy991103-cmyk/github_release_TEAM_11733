"""v4.0.0: conditional-policy compatibility features with frozen-v3 stacking."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import torch
from catboost import CatBoostClassifier, Pool
import go_rank_v1 as v1
import go_rank_v2 as v2
import go_rank_features_v3 as f3
import go_rank_train_v3 as t3
import go_rank_booster_v3 as b3
import go_rank_positions_v4 as p4
import go_rank_train_v4 as t4

__version__ = '4.0.0'
ART = p4.ART
NAMES = b3.NAMES + [f'policy_quality_{stat}_{i}' for stat in ['mean', 'std', 'max'] for i in range(t4.GAME_FEATURES)]
CONFIGS = [dict(name='compatibility_depth6', depth=6, iterations=1800, learning_rate=.055, l2_leaf_reg=20),
           dict(name='compatibility_depth7', depth=7, iterations=1800, learning_rate=.045, l2_leaf_reg=25)]


def previous_calibration():
    selected = json.loads((f3.ART / 'selection_final_v3.json').read_text(encoding='utf-8'))
    probability = selected['previous_weight'] * t3.calibration_probability_v2()
    if selected['neural_weight']:
        probability += selected['neural_weight'] * np.load(f3.ART / 'calibration_neural_selected_v3.npy')
    if selected['booster_weight']:
        probability += selected['booster_weight'] * np.mean([
            np.load(f3.ART / f'{name}_cal_probability_v3.npy') for name in selected['booster_models']], axis=0)
    probability = v2.temperature(probability, selected['temperature'])
    cal = np.load(v2.ART / 'calibration_meta.npz')
    if abs(v1.competition_score(cal['y'], v1.utility_decision(probability)) - selected['score']) > 1e-8:
        raise ValueError('Frozen v3 calibration artifacts do not match their selection report')
    return probability


def base_features(name):
    path = f3.ART / f'learned_{name}_X_v3.npy'
    if path.exists():
        return np.load(path, mmap_mode='r')
    # Rebuild an absent intermediate cache without modifying v3 code/weights.
    full = name == 'full'
    model, _ = t3.load_model(f3.ART / ('rank_set_final_v3.pt' if full else 'rank_set_development_v3.pt'))
    embedding = b3.encode_all(model, f3.FeatureStore(), ART / f'rebuilt_v3_{name}_embeddings.npy')
    result, _ = b3.prepare_sets(name, embedding, ART / f'rebuilt_v3_{name}_X.npy')
    del model
    torch.cuda.empty_cache()
    return result


def prepare_sets(name, quality):
    base = base_features(name)
    meta = np.load(v2.ART / f'{name}_meta.npz')
    out = np.lib.format.open_memmap(ART / f'compatibility_{name}_X_v4.npy', mode='w+', dtype=np.float32,
                                   shape=(len(base), len(NAMES)))
    out[:, :len(b3.NAMES)] = base
    for start in range(0, len(base), 2048):
        out[start:start + 2048, len(b3.NAMES):] = b3.pooled_embedding(quality, meta['indices'][start:start + 2048])
    out.flush()
    return out, meta


def parameters(config):
    return {**{key: value for key, value in config.items() if key != 'name'},
        'loss_function': 'MultiClass', 'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': .65,
        'thread_count': 8, 'random_seed': t4.SEED, 'border_count': 64, 'auto_class_weights': 'Balanced',
        'allow_writing_files': False, 'verbose': 300}


def develop():
    torch.set_num_threads(6)
    policy, checkpoint = t4.load_model(ART / 'policy_development_v4.pt')
    quality = t4.encode_all(policy, p4.PositionStore(), ART / 'quality_development_v4.npy')
    del policy
    torch.cuda.empty_cache()
    gc.collect()
    x, meta = prepare_sets('train', quality)
    cal_x, cal_meta = prepare_sets('calibration', quality)
    train_pool, cal_pool = Pool(x, meta['y'], feature_names=NAMES), Pool(cal_x, cal_meta['y'], feature_names=NAMES)
    report = {'version': __version__, 'policy_epoch': checkpoint['epoch'], 'candidates': [],
        'protocol': 'Policy checkpoint, boosters and fusion selected on calibration players. Previously reused player-disjoint validation is development evidence.'}
    probabilities = {}
    for config in CONFIGS:
        v1.log('V4 COMPATIBILITY BOOSTER', config)
        model = CatBoostClassifier(**parameters(config))
        model.fit(train_pool, eval_set=cal_pool, early_stopping_rounds=120)
        model.save_model(str(ART / f"{config['name']}_development_v4.cbm"))
        probabilities[config['name']] = model.predict_proba(cal_pool)
        np.save(ART / f"{config['name']}_cal_probability_v4.npy", probabilities[config['name']])
        report['candidates'].append({**config, 'selected_iterations': int(model.tree_count_)})
    previous = previous_calibration()
    np.save(ART / 'previous_calibration_v4.npy', previous)
    choices = []
    for names in [[name] for name in probabilities] + [list(probabilities)]:
        probability = np.mean([probabilities[name] for name in names], axis=0)
        for weight in [0., .25, .5, .75, 1.]:
            for temperature in [.6, .8, 1., 1.25]:
                combined = v2.temperature((1 - weight) * previous + weight * probability, temperature)
                score = v1.competition_score(cal_meta['y'], v1.utility_decision(combined))
                choices.append({'new_weight': weight, 'temperature': temperature, 'models': names, 'score': score})
    chosen = max(choices, key=lambda candidate: candidate['score'])
    selection = {**chosen, 'policy_epoch': checkpoint['epoch'], 'version': __version__}
    report.update(selection=selection, calibration_grid=choices)
    v1.save_json(ART / 'selection_v4.json', selection)
    v1.save_json(ART / 'selection_frozen_v4.json', report)
    del train_pool, cal_pool, x, cal_x
    gc.collect()
    val_x, val_meta = prepare_sets('validation', quality)
    prediction = []
    for name in chosen['models']:
        model = CatBoostClassifier()
        model.load_model(str(ART / f'{name}_development_v4.cbm'))
        prediction.append(model.predict_proba(val_x, thread_count=8))
    new_probability = np.mean(prediction, axis=0)
    previous = np.load(f3.ART / 'validation_final_probability_v3.npy')
    combined = v2.temperature((1 - chosen['new_weight']) * previous + chosen['new_weight'] * new_probability, chosen['temperature'])
    report['previous_same_queries'] = v2.scores(previous, val_meta['y'], val_meta['indices'], val_meta['players'])
    report['new_same_queries'] = v2.scores(combined, val_meta['y'], val_meta['indices'], val_meta['players'])
    report['booster_same_queries'] = v2.scores(new_probability, val_meta['y'], val_meta['indices'], val_meta['players'])
    np.save(ART / 'validation_final_probability_v4.npy', combined)
    v1.save_json(ART / 'development_report_v4.json', report)
    v1.log('V4 FROZEN SELECTION', selection)
    v1.log('V4 PAIRED VALIDATION', report['previous_same_queries'], report['new_same_queries'])


def fit_full():
    report = json.loads((ART / 'development_report_v4.json').read_text(encoding='utf-8'))
    if report['selection']['new_weight'] == 0:
        raise RuntimeError('No v4 improvement selected on calibration; do not replace the v3 submission')
    policy, _ = t4.load_model(ART / 'policy_final_v4.pt')
    quality = t4.encode_all(policy, p4.PositionStore(), ART / 'quality_full_v4.npy')
    del policy
    torch.cuda.empty_cache()
    gc.collect()
    x, meta = prepare_sets('full', quality)
    pool = Pool(x, meta['y'], feature_names=NAMES)
    for name in report['selection']['models']:
        config = next(item for item in CONFIGS if item['name'] == name).copy()
        config['iterations'] = next(item['selected_iterations'] for item in report['candidates'] if item['name'] == name)
        v1.log('V4 FULL BOOSTER', config)
        model = CatBoostClassifier(**parameters(config))
        model.fit(pool)
        model.save_model(str(ART / f'{name}_final_v4.cbm'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['develop', 'full'], default='develop')
    args = parser.parse_args()
    develop() if args.mode == 'develop' else fit_full()
