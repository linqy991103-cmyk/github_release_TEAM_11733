"""v5.0.0: join teachers with the frozen native board/sequence representation.

Development reads only the original development encoders. Final refits use the
corresponding final encoders. Query keys, labels and owners are checked explicitly.
"""
import gc
import numpy as np
import torch
import go_rank_v1 as v1
import go_rank_v2 as v2
import go_rank_features_v3 as f3
import go_rank_train_v3 as t3
import go_rank_booster_v3 as b3
import go_rank_positions_v4 as p4
import go_rank_train_v4 as t4
import go_rank_booster_v4 as b4
from prepare_teacher_v5 import ART, HERE

__version__ = '5.0.0'
NAMES = ['native__' + name for name in b4.NAMES]


def development(name, meta):
    original = np.load(v2.ART / f'{name}_meta.npz')
    path = p4.ART / f'compatibility_{name}_X_v4.npy'
    source = np.load(path, mmap_mode='r')
    lookup = {row.tobytes(): i for i, row in enumerate(original['indices'])}
    if any(row.tobytes() not in lookup for row in meta['indices']):
        # Recombined queries use the same development encoders, pooled anew.
        return pool_sources(name, meta, full=False)
    rows = np.asarray([lookup[row.tobytes()] for row in meta['indices']])
    if not np.array_equal(original['y'][rows], meta['y']) or not np.array_equal(original['players'][rows], meta['players']):
        raise ValueError('Native development query ownership/order mismatch')
    result = np.asarray(source[rows], np.float32)
    if result.shape != (len(rows), len(NAMES)) or not np.isfinite(result).all():
        raise ValueError('Invalid native development features')
    return result


def final(name, meta):
    """Pool final encoders on these exact queries, rather than different full sets."""
    return pool_sources(name, meta, full=True)


def pool_sources(name, meta, full):
    indices = meta['indices']
    store = f3.FeatureStore()
    embedding = np.load(f3.ART / ('full_embeddings_v3.npy' if full else 'development_embeddings_v3.npy'), mmap_mode='r')
    quality = np.load(p4.ART / ('quality_full_v4.npy' if full else 'quality_development_v4.npy'), mmap_mode='r')
    result = np.empty((len(indices), len(NAMES)), np.float32)
    base_width = len(v2.NAMES)
    embed_width = len(b3.NAMES) - base_width
    for start in range(0, len(indices), 128):
        batch = indices[start:start+128]
        raw = np.asarray([v2.set_features(numeric_rows(store, row[row >= 0])) for row in batch])
        result[start:start+len(batch), :base_width] = raw
        result[start:start+len(batch), base_width:base_width+embed_width] = b3.pooled_embedding(embedding, batch)
        result[start:start+len(batch), base_width+embed_width:] = b3.pooled_embedding(quality, batch)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite native final features')
    np.save(ART / f'{name}_X_native_{"full" if full else "development"}_v5.npy', result)
    return result


def numeric_rows(store, ids):
    ids = np.asarray(ids)
    result = np.empty((len(ids), v1.N_FEATURES), np.float32)
    for rank in np.unique(ids // 100000):
        selected = np.flatnonzero(ids // 100000 == rank)
        result[selected] = store.numeric[rank][ids[selected] % 100000]
    return result


def test():
    """Re-read original test SGFs and evaluate the saved final native encoders."""
    torch.set_num_threads(6)
    p4.prepare_test()
    f3.prepare_test()
    sets = np.load(ART / 'test_sets_v5.npy')
    local = np.where(sets >= 0, sets-1_000_000, -1)
    if not np.array_equal(local, np.load(p4.ART / 'test_sets_v4.npy')):
        raise ValueError('Native and teacher test query members differ')
    policy, _ = t4.load_model(p4.ART / 'policy_final_v4.pt')
    quality = t4.encode_all(policy, p4.PositionStore(test=True))
    del policy
    torch.cuda.empty_cache()
    neural, _ = t3.load_model(f3.ART / 'rank_set_final_v3.pt')
    store = f3.FeatureStore(test=True)
    embedding = b3.encode_all(neural, store)
    numeric = np.asarray(store.numeric[0])
    raw = np.asarray([v2.set_features(numeric[row[row >= 0]]) for row in local])
    result = np.concatenate((raw, b3.pooled_embedding(embedding, local), b3.pooled_embedding(quality, local)), axis=1)
    del neural, numeric, store
    torch.cuda.empty_cache()
    gc.collect()
    if result.shape != (len(local), len(NAMES)) or not np.isfinite(result).all():
        raise ValueError('Invalid native test feature order/dimensions')
    return result


def final_encoder_files():
    return [f3.ART / 'rank_set_final_v3.pt', p4.ART / 'policy_final_v4.pt']
