"""v3.0.0: game-set boosting over learned temporal/board embeddings."""
from __future__ import annotations
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import torch
from catboost import CatBoostClassifier, Pool
import go_rank_v1 as v1
import go_rank_v2 as v2
import go_rank_features_v3 as f3
import go_rank_train_v3 as train

__version__ = '3.0.0'
ART = f3.ART
NAMES = v2.NAMES + [f'learned_{stat}_{i}' for stat in ['mean', 'std', 'max'] for i in range(192)]
CONFIGURATIONS = [dict(name='learned_depth6', depth=6, iterations=1800, learning_rate=.06, l2_leaf_reg=15),
                  dict(name='learned_depth7', depth=7, iterations=1800, learning_rate=.05, l2_leaf_reg=20)]


def encode_all(model, store, destination=None):
    count = len(store.sequences[0]) if store.test else 1_000_000
    if destination is None:
        result = np.empty((count, 192), np.float32)
    else:
        result = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32, shape=(count, 192))
    model.eval()
    started = time.time()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        for start in range(0, count, 512):
            indices = np.arange(start, min(start + 512, count))
            result[start:start + len(indices)] = model.encode_games(*train.gpu_batch(store, indices), symmetry=0).float().cpu().numpy()
            if start and start % (512 * 400) == 0:
                v1.log('ENCODE LEARNED FEATURES', start, '/', count, 'seconds', round(time.time() - started, 1))
    if destination is not None:
        result.flush()
    v1.log('LEARNED FEATURES COMPLETE', count, 'seconds', round(time.time() - started, 1))
    return result


def pooled_embedding(embedding, sets):
    valid = sets >= 0
    count = valid.sum(axis=1)[:, None]
    values = np.asarray(embedding[np.maximum(sets, 0)], np.float32)
    values *= valid[:, :, None]
    mean = values.sum(axis=1) / count
    std = np.sqrt(np.maximum((values * values).sum(axis=1) / count - mean * mean, 0))
    maximum = np.where(valid[:, :, None], values, -1e4).max(axis=1)
    return np.concatenate((mean, std, maximum), axis=1).astype(np.float32)


def prepare_sets(name, embedding, destination):
    base = np.load(v2.ART / f'{name}_X.npy', mmap_mode='r')
    meta = np.load(v2.ART / f'{name}_meta.npz')
    out = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32, shape=(len(base), len(NAMES)))
    out[:, :len(v2.NAMES)] = base
    for start in range(0, len(base), 2048):
        out[start:start + 2048, len(v2.NAMES):] = pooled_embedding(embedding, meta['indices'][start:start + 2048])
    out.flush()
    return out, meta


def parameters(config):
    return {**{key: value for key, value in config.items() if key != 'name'},
        'loss_function': 'MultiClass', 'task_type': 'GPU', 'devices': '0', 'gpu_ram_part': .65,
        'thread_count': 8, 'random_seed': train.SEED, 'border_count': 64,
        'auto_class_weights': 'Balanced', 'allow_writing_files': False, 'verbose': 300}


def develop():
    torch.set_num_threads(6)
    neural, checkpoint = train.load_model(ART / 'rank_set_development_v3.pt')
    store = f3.FeatureStore()
    embedding = encode_all(neural, store, ART / 'development_embeddings_v3.npy')
    del neural, store
    torch.cuda.empty_cache()
    gc.collect()
    train_x, train_meta = prepare_sets('train', embedding, ART / 'learned_train_X_v3.npy')
    cal_x, cal_meta = prepare_sets('calibration', embedding, ART / 'learned_calibration_X_v3.npy')
    train_pool, cal_pool = Pool(train_x, train_meta['y'], feature_names=NAMES), Pool(cal_x, cal_meta['y'], feature_names=NAMES)
    report = {'version': __version__, 'neural_epoch': checkpoint['epoch'], 'candidates': [],
              'protocol': 'Neural checkpoint, boosters and fusion use calibration players only. Validation is reused development evidence, not an external test.'}
    probabilities = {}
    for config in CONFIGURATIONS:
        model = CatBoostClassifier(**parameters(config))
        v1.log('LEARNED BOOSTER', config)
        model.fit(train_pool, eval_set=cal_pool, early_stopping_rounds=120)
        model.save_model(str(ART / f"{config['name']}_development_v3.cbm"))
        probabilities[config['name']] = model.predict_proba(cal_pool)
        np.save(ART / f"{config['name']}_cal_probability_v3.npy", probabilities[config['name']])
        report['candidates'].append({**config, 'selected_iterations': model.tree_count_})
    previous = train.calibration_probability_v2()
    neural_probability = np.load(ART / 'calibration_neural_selected_v3.npy')
    neural_selection = json.loads((ART / 'selection_v3.json').read_text(encoding='utf-8'))
    choices = []
    combinations = [[name] for name in probabilities] + [list(probabilities)]
    for selected in combinations:
        booster_probability = np.mean([probabilities[name] for name in selected], axis=0)
        for booster_weight in [0., .25, .5, .75, 1.]:
            for neural_weight in [0., .25, .5, .75, 1.]:
                old_weight = 1. - booster_weight - neural_weight
                if old_weight < 0:
                    continue
                probability = old_weight * previous + neural_weight * neural_probability + booster_weight * booster_probability
                for temperature in [.6, .8, 1., 1.25]:
                    value = v1.competition_score(cal_meta['y'], v1.utility_decision(v2.temperature(probability, temperature)))
                    choices.append({'previous_weight': old_weight, 'neural_weight': neural_weight,
                        'booster_weight': booster_weight, 'booster_models': selected,
                        'temperature': temperature, 'score': value})
    chosen = max(choices, key=lambda item: item['score'])
    selection = {**chosen, 'symmetries': neural_selection['symmetries'], 'neural_epoch': checkpoint['epoch'], 'version': __version__}
    report['selection'] = selection
    report['calibration_grid'] = choices
    v1.save_json(ART / 'selection_final_v3.json', selection)
    v1.save_json(ART / 'selection_booster_frozen_v3.json', report)
    del train_pool, cal_pool, train_x, cal_x
    gc.collect()
    val_x, val_meta = prepare_sets('validation', embedding, ART / 'learned_validation_X_v3.npy')
    val_probabilities = []
    for name in chosen['booster_models']:
        model = CatBoostClassifier()
        model.load_model(str(ART / f'{name}_development_v3.cbm'))
        val_probabilities.append(model.predict_proba(val_x, thread_count=8))
    val_booster = np.mean(val_probabilities, axis=0)
    previous = np.load(v1.HERE / 'artifacts_v2.2.0' / 'validation_combined_probability_v2.npy')
    neural_probability = np.load(ART / 'validation_neural_probability_v3.npy')
    combined = v2.temperature(chosen['previous_weight'] * previous + chosen['neural_weight'] * neural_probability
                             + chosen['booster_weight'] * val_booster, chosen['temperature'])
    report['previous_same_queries'] = v2.scores(previous, val_meta['y'], val_meta['indices'], val_meta['players'])
    report['booster_same_queries'] = v2.scores(val_booster, val_meta['y'], val_meta['indices'], val_meta['players'])
    report['combined_same_queries'] = v2.scores(combined, val_meta['y'], val_meta['indices'], val_meta['players'])
    np.save(ART / 'validation_final_probability_v3.npy', combined)
    v1.save_json(ART / 'development_final_report_v3.json', report)
    v1.log('FINAL V3 SELECTION', selection)
    v1.log('FINAL V3 VALIDATION', report['previous_same_queries'], report['combined_same_queries'])


def fit_full():
    report = json.loads((ART / 'development_final_report_v3.json').read_text(encoding='utf-8'))
    selected = report['selection']
    if not selected['booster_weight']:
        return
    torch.set_num_threads(6)
    neural, checkpoint = train.load_model(ART / 'rank_set_final_v3.pt')
    store = f3.FeatureStore()
    embedding = encode_all(neural, store, ART / 'full_embeddings_v3.npy')
    del neural, store
    torch.cuda.empty_cache()
    gc.collect()
    x, meta = prepare_sets('full', embedding, ART / 'learned_full_X_v3.npy')
    pool = Pool(x, meta['y'], feature_names=NAMES)
    for name in selected['booster_models']:
        config = next(config for config in CONFIGURATIONS if config['name'] == name).copy()
        config['iterations'] = next(config['selected_iterations'] for config in report['candidates'] if config['name'] == name)
        model = CatBoostClassifier(**parameters(config))
        v1.log('FULL LEARNED BOOSTER', config)
        model.fit(pool)
        model.save_model(str(ART / f'{name}_final_v3.cbm'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['develop', 'full'], default='develop')
    args = parser.parse_args()
    develop() if args.mode == 'develop' else fit_full()
