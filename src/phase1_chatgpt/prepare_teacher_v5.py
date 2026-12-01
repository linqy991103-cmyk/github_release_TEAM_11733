"""v5.0.0: select player-separated query sets and index only required raw games."""
import csv
import hashlib
import json
import sqlite3
from pathlib import Path
import numpy as np
import go_rank_engine_v5 as legacy

__version__ = '5.0.0'
HERE, ART = legacy.HERE, legacy.HERE / 'artifacts_v5.0.0'
RANKS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
DATA = HERE.parents[2] / 'Data_set' / '棋力預測'


def prepare(per_rank_size=100):
    ART.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261109)
    old = HERE / 'artifacts_v2.0.0'
    original = np.load(old / 'train_meta.npz')
    counts = (original['indices'] >= 0).sum(axis=1)
    selected = []
    for label in range(10):
        for count in [5, 10, 15, 20]:
            candidates = rng.permutation(np.flatnonzero((original['y'] == label) & (counts == count)))
            owners, keep = set(), []
            for i in candidates:
                owner = str(original['players'][i])
                if owner in owners:
                    continue
                owners.add(owner)
                keep.append(int(i))
                if len(keep) >= per_rank_size:
                    break
            selected.extend(keep)
    selected = np.asarray(selected)
    meta = {'train': {key: original[key][selected] for key in ['y', 'indices', 'players']}}
    for name in ['calibration', 'validation']:
        source = np.load(old / f'{name}_meta.npz')
        meta[name] = {key: source[key] for key in ['y', 'indices', 'players']}
    needed, owner_for_game, part_for_game = {}, {}, {}
    for name, data in meta.items():
        np.savez_compressed(ART / f'{name}_meta_v5.npz', **data)
        for label, games, player in zip(data['y'], data['indices'], data['players']):
            for game in games[games >= 0]:
                game = int(game)
                if game in owner_for_game and owner_for_game[game] != str(player):
                    raise ValueError('One source row has inconsistent player owners')
                if game in part_for_game and part_for_game[game] != name:
                    raise ValueError('Cross-partition game overlap')
                owner_for_game[game], part_for_game[game], needed[game] = str(player), name, int(label)
    for i, left in enumerate(meta):
        for right in list(meta)[i+1:]:
            if np.intersect1d(meta[left]['players'], meta[right]['players']).size:
                raise ValueError('Cross-partition player overlap')
    source_signature = {'version': __version__, 'per_rank_size': per_rank_size,
        'queries': {name: len(data['y']) for name, data in meta.items()},
        'metadata_sha256': {name: legacy.sha256(old / f'{name}_meta.npz') for name in meta}}
    db = sqlite3.connect(ART / 'source_games_v5.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS records (gid INTEGER PRIMARY KEY, partition TEXT, sgf TEXT, color TEXT)')
    existing = {int(row[0]) for row in db.execute('SELECT gid FROM records')}
    raw_audit, signatures = [], {name: set() for name in meta}
    for rank_index, rank in enumerate(RANKS):
        path = DATA / 'train' / f'train_{rank}.csv'
        batch, rows = [], 0
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for local, row in enumerate(csv.DictReader(stream)):
                rows += 1
                gid = rank_index * 100000 + local
                if gid not in needed:
                    continue
                if row['rank'] != rank or str(row['player_id']) != owner_for_game[gid]:
                    raise ValueError('Source CSV row ordering differs from fixed query metadata')
                part = part_for_game[gid]
                signatures[part].add(hashlib.sha256(row['sgf_content'].encode()).digest())
                batch.append((gid, part, row['sgf_content'], row['color']))
        if rows != 100000:
            raise ValueError('Source rank file does not have the expected 100000 games')
        db.executemany('INSERT OR REPLACE INTO records VALUES (?,?,?,?)', batch)
        db.commit()
        raw_audit.append({'rank': rank, 'path': str(path), 'sha256': legacy.sha256(path), 'required_games': len(batch)})
        print('V5 SOURCE', rank, len(batch), flush=True)
    for i, left in enumerate(signatures):
        for right in list(signatures)[i+1:]:
            if signatures[left] & signatures[right]:
                raise ValueError('Identical SGF occurs across development partitions')
    records, sets, batches, cursor = [], [], [], 1_000_000
    test_audit = []
    for split in ['public', 'private']:
        path = DATA / 'test' / f'rank_prediction_test_{split}.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                indices = np.full(20, -1, np.int32)
                number = int(row['num_games'])
                for i in range(1, number + 1):
                    indices[i-1] = cursor
                    batches.append((cursor, 'test', row[f'sgf_{i}'], row[f'color_{i}']))
                    cursor += 1
                sets.append(indices)
                records.append({'question_id': row['question_id'], 'num_games': number, 'split': split})
        test_audit.append({'file': str(path), 'sha256': legacy.sha256(path)})
    template = DATA / 'test' / 'sample_submission_rank.csv'
    with template.open(encoding='utf-8-sig', newline='') as stream:
        template_ids = [row['question_id'] for row in csv.DictReader(stream)]
    if len(set(template_ids)) != len(records) or set(template_ids) != {r['question_id'] for r in records}:
        raise ValueError('Test question IDs do not match the submission template')
    db.executemany('INSERT OR REPLACE INTO records VALUES (?,?,?,?)', batches)
    db.commit()
    db.close()
    np.save(ART / 'test_sets_v5.npy', np.asarray(sets))
    legacy.write_json(ART / 'test_records_v5.json', records)
    audit = {**source_signature, 'training_sources': raw_audit, 'test_sources': test_audit,
        'template': {'file': str(template), 'sha256': legacy.sha256(template)},
        'unique_games': {name: sum(part == name for part in part_for_game.values()) for name in meta},
        'test_games': len(batches), 'test_questions': len(records),
        'shared_players': 0, 'shared_sgf': 0,
        'note': 'Same fixed calibration/validation player sets as v4; reused development audit, not a fresh blind test. Selected training queries are balanced by rank/size, with unique players per cell.'}
    legacy.write_json(ART / 'source_audit_v5.json', audit)
    print(json.dumps({key: audit[key] for key in ['queries', 'unique_games', 'test_games', 'test_questions']}, indent=2), flush=True)


if __name__ == '__main__':
    prepare()


def refresh_test_sources():
    """Reload raw test SGFs for inference without rebuilding training metadata."""
    audit = json.loads((ART / 'source_audit_v5.json').read_text(encoding='utf-8'))
    for item in audit['test_sources'] + [audit['template']]:
        if legacy.sha256(item['file']) != item['sha256']:
            raise ValueError('Test input changed after protocol preparation; re-prepare the new dataset explicitly')
    db = sqlite3.connect(ART / 'source_games_v5.sqlite3')
    records, sets, values, cursor = [], [], [], 1_000_000
    for split in ['public', 'private']:
        with (DATA / 'test' / f'rank_prediction_test_{split}.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                number, indices = int(row['num_games']), np.full(20, -1, np.int32)
                for i in range(1, number+1):
                    indices[i-1] = cursor
                    values.append((cursor, 'test', row[f'sgf_{i}'], row[f'color_{i}']))
                    cursor += 1
                records.append({'question_id': row['question_id'], 'num_games': number, 'split': split})
                sets.append(indices)
    db.executemany('INSERT OR REPLACE INTO records VALUES (?,?,?,?)', values)
    db.commit()
    db.close()
    np.save(ART / 'test_sets_v5.npy', np.asarray(sets))
    legacy.write_json(ART / 'test_records_v5.json', records)


def augment_training(extra_per_group=8):
    """Recombine available games of the same player/rank/color, without more SGFs."""
    audit = json.loads((ART / 'source_audit_v5.json').read_text(encoding='utf-8'))
    if 'query_augmentation' in audit:
        return audit['query_augmentation']
    original = np.load(ART / 'train_meta_v5.npz')
    base = {key: original[key] for key in ['y', 'indices', 'players']}
    np.savez_compressed(ART / 'train_seed_meta_v5.npz', **base)
    legacy.write_json(ART / 'source_audit_seed_v5.json', audit)
    owner = {}
    seen = set()
    for label, query, player in zip(base['y'], base['indices'], base['players']):
        members = query[query >= 0]
        seen.add(tuple(sorted(int(i) for i in members)))
        for gid in members:
            value = (str(player), int(label))
            if int(gid) in owner and owner[int(gid)] != value:
                raise ValueError('Inconsistent player/rank while recombining training games')
            owner[int(gid)] = value
    groups = {}
    db = sqlite3.connect(ART / 'source_games_v5.sqlite3')
    for gid, color in db.execute("SELECT gid,color FROM records WHERE partition='train'"):
        if gid in owner:
            player, label = owner[gid]
            groups.setdefault((player, label, color), []).append(gid)
    db.close()
    rng = np.random.default_rng(20261109+32)
    new_y, new_indices, new_players = [], [], []
    for (player, label, color), source in sorted(groups.items()):
        source = np.asarray(sorted(source), np.int32)
        sizes = [n for n in [5, 10, 15, 20] if n <= len(source)]
        if len(source) <= 5 or not sizes:
            continue
        added = 0
        for _ in range(extra_per_group*32):
            count = int(rng.choice(sizes))
            selected = rng.choice(source, count, replace=False)
            key = tuple(sorted(int(i) for i in selected))
            if key in seen:
                continue
            seen.add(key)
            row = np.full(20, -1, np.int32)
            row[:count] = selected
            new_y.append(label)
            new_indices.append(row)
            new_players.append(player)
            added += 1
            if added >= extra_per_group:
                break
    merged = {'y': np.concatenate((base['y'], np.asarray(new_y, dtype=base['y'].dtype))),
        'indices': np.concatenate((base['indices'], np.asarray(new_indices, np.int32))),
        'players': np.concatenate((base['players'], np.asarray(new_players, dtype=base['players'].dtype)))}
    before = np.unique(base['indices'][base['indices'] >= 0])
    after = np.unique(merged['indices'][merged['indices'] >= 0])
    if not np.array_equal(before, after) or not np.array_equal(np.unique(base['players']), np.unique(merged['players'])):
        raise ValueError('Query augmentation changed the source games or player partition')
    np.savez_compressed(ART / 'train_meta_v5.npz', **merged)
    result = {'version': __version__, 'seed_queries': len(base['y']), 'added_unique_queries': len(new_y),
        'final_queries': len(merged['y']), 'players': len(np.unique(merged['players'])),
        'source_games_unchanged': len(before), 'extra_per_player_rank_color_group': extra_per_group,
        'note': 'Distinct subsets of existing games from one player, one rank and one raw target color; no extra independent players or external games. Calibration/validation unchanged.'}
    audit['queries']['train'] = len(merged['y'])
    audit['query_augmentation'] = result
    legacy.write_json(ART / 'source_audit_v5.json', audit)
    legacy.write_json(ART / 'query_augmentation_v5.json', result)
    print('V5 QUERY AUGMENTATION', json.dumps(result, ensure_ascii=False), flush=True)
    return result
