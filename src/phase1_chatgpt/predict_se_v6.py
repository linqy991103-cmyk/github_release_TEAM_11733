"""v6.0.0: dated submissions and independent fresh-SE neural verification."""
import argparse
import csv
import datetime as dt
import gc
import json
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import torch
import go_rank_v1 as v1
import go_rank_history_v6 as h
import go_rank_se_features_v6 as se
import go_rank_fit_se_v6 as fit
import go_rank_teacher_v5 as teacher

__version__='6.0.0'
ART=h.ART


def reload_test():
    """Read actual CSV SGFs again and match every frozen source row without writes."""
    audit=json.loads((teacher.ART/'source_audit_v5.json').read_text(encoding='utf-8'))
    for item in audit['test_sources']+[audit['template']]:
        if h.normalizer.sha256(item['file'])!=item['sha256']:raise ValueError('Test input changed: '+item['file'])
    records=[];queries=[];raw=[];cursor=1000000
    for split in ['public','private']:
        for row in v1.rows(v1.TEST/f'rank_prediction_test_{split}.csv'):
            count=int(row['num_games']);query=np.full(20,-1,np.int32)
            for i in range(1,count+1):
                query[i-1]=cursor;raw.append((cursor,row[f'sgf_{i}'],row[f'color_{i}']));cursor+=1
            records.append({'question_id':row['question_id'],'num_games':count,'split':split});queries.append(query)
    ids=np.arange(1000000,cursor)
    stored=list(teacher.source_rows(ids))
    if stored!=raw:raise ValueError('Raw test SGFs/colors do not match the frozen source cache')
    if records!=json.loads((teacher.ART/'test_records_v5.json').read_text(encoding='utf-8')):
        raise ValueError('Test question order changed')
    queries=np.asarray(queries)
    np.testing.assert_array_equal(queries,np.load(teacher.ART/'test_sets_v5.npy'))
    return records,queries,ids


def recompute(force=False):
    report=json.loads((ART/'development_report_v6.json').read_text(encoding='utf-8'))
    records,queries,ids=reload_test()
    cache=ART/'verification_se_v6.sqlite3' if force else None
    original=h.TrajectoryCache
    if force:
        # Rebuild boards from SGF, rather than reusing packed trajectories.
        path=ART/f'verification_trajectories_{uuid.uuid4().hex}.sqlite3'
        h.TrajectoryCache=lambda:original(path)
    try:
        extraction=se.extract(['test'],force=force,cache_path=cache)
    finally:h.TrajectoryCache=original
    gc.collect();torch.cuda.empty_cache()
    games=se.matrix(ids,cache_path=cache);features=fit.pool(games,queries,ids)
    old_protocol=json.loads((teacher.ART/'teacher_protocol_frozen_v5.json').read_text(encoding='utf-8'))
    old_games=teacher.feature_matrix(ids,old_protocol['samples'],old_protocol['strong_visits'])
    old_features=fit.parent.pool_games(old_games,queries,ids)
    x=np.concatenate((features,old_features[:,1:]),1)
    new=fit.predicted(x,report,full=True,game_data=(np.concatenate((games,old_games),1),queries,ids))
    # The previously delivered, independently verified v5 probability is a
    # fixed parent component. Do not modify/re-run old delivery artifacts.
    with np.load(teacher.ART/'test_probability_v5.npz') as parent:
        if parent['question_id'].tolist()!=[r['question_id'] for r in records]:raise ValueError('Parent probability order differs')
        parent_report=json.loads((teacher.ART/'submission_report_v5.json').read_text(encoding='utf-8'))
        old_lookup={r['question_id']:r['pred_rank'] for r in v1.rows(parent_report['submission'])}
        old_pred=v1.utility_decision(parent['probability'])
        if any(old_lookup[r['question_id']]!=v1.RANKS[int(y)] for r,y in zip(records,old_pred)):
            raise ValueError('Frozen parent probabilities do not reproduce delivered v5 labels')
        probability=fit.fuse(parent['probability'],new,report['selection'])
    prediction=v1.utility_decision(probability)
    lookup={r['question_id']:v1.RANKS[int(label)] for r,label in zip(records,prediction)}
    dependencies=[ART/'selection_frozen_v6.json',ART/'development_report_v6.json',teacher.ART/'test_probability_v5.npz',
        teacher.HERE/'delivery_manifest_v5.json']
    dependencies+=[ART/'external'/name for name,_ in se.enc.MODEL_SPECS]
    for name in report['selection']['models']:
        config=next(c for c in report['candidates'] if c['name']==name)
        dependencies.append(ART/f"{config.get('file_stem',name)}_final_v6.cbm")
    return records,lookup,probability,{'extraction':extraction,'new_se_neural_inference_fresh':force,
        'raw_test_sgfs_reloaded_and_matched':True,'fresh_board_replay':force,
        'parent_v5_probability_reused':True,'parent_v5_teacher_features_reused':True,
        'dependencies':[{'file':str(p),'sha256':h.normalizer.sha256(p)} for p in dependencies]}


def create():
    records,lookup,p,evidence=recompute()
    stamp=dt.datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    v1.SUBMIT.mkdir(parents=True,exist_ok=True)
    path=v1.SUBMIT/f'submission_rank_v{__version__}_{stamp}.csv'
    with path.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['question_id','pred_rank'],lineterminator='\n');writer.writeheader()
        writer.writerows({'question_id':r['question_id'],'pred_rank':lookup[r['question_id']]}
            for r in v1.rows(v1.TEST/'sample_submission_rank.csv'))
    np.savez_compressed(ART/'test_probability_v6.npz',question_id=np.asarray([r['question_id'] for r in records]),probability=p)
    result={'version':__version__,'created_at':dt.datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
        'submission':str(path),'checks':v1.check_submission(path,v1.TEST),'evidence':evidence}
    h.normalizer.write_json(ART/'submission_report_v6.json',result)
    print('V6 SUBMISSION',path,result['checks'],flush=True)
    return path


def verify(path=None):
    if path is None:path=Path(json.loads((ART/'submission_report_v6.json').read_text(encoding='utf-8'))['submission'])
    records,lookup,p,evidence=recompute(force=True)
    rows=list(v1.rows(path));mismatch=[r['question_id'] for r in rows if lookup[r['question_id']]!=r['pred_rank']]
    if mismatch:raise AssertionError(f'Fresh SE verification differs on {len(mismatch)} questions')
    initial=np.load(ART/'test_probability_v6.npz')['probability']
    drift=float(np.max(np.abs(p-initial)))
    result={'version':__version__,'submission':str(path),'matching_questions':len(rows),'mismatches':mismatch,
        'max_probability_drift':drift,'checks':v1.check_submission(path,v1.TEST),'evidence':evidence}
    h.normalizer.write_json(ART/'verification_report_v6.json',result)
    print('V6 VERIFIED',len(rows),'questions; max probability drift',drift,flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--submission',type=Path);args=parser.parse_args()
    verify(args.submission) if args.check_only else create()
