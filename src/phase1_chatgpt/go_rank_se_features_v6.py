"""v6.0.0: resumable official-SE pre/post-state measurements and game summaries."""
import argparse
import hashlib
import json
import sqlite3
import time
import numpy as np
import torch
import go_rank_history_v6 as h
import go_rank_se_input_v6 as enc

__version__ = '6.0.0'
STATS=['mean','std','median','q10','q90']
MODEL_NAMES=[name.removesuffix('.pt') for name,_ in enc.MODEL_SPECS]
ONE_NAMES=([f'{side}_score_{stat}' for side in ['pre','post'] for stat in STATS]
    +[f'delta_score_{stat}' for stat in ['mean','std','q10','q90']]
    +['played_logp_mean','played_logp_std','played_geomean','entropy_mean','pre_weight_mean','post_weight_mean','pre_value_mean','post_value_mean']
    +[f'{stage}_{side}_score_mean' for stage in ['early','middle','late'] for side in ['pre','post']]
    +[f'{stage}_fraction' for stage in ['early','middle','late']])
BASE_NAMES=[f'{model}__{name}' for model in MODEL_NAMES for name in ONE_NAMES]
BASE_NAMES+=['own_moves','handicap','is_white','komi','primary_samples','has_alternate']
FEATURE_NAMES=BASE_NAMES+['alternate_delta_'+name for name in BASE_NAMES]


def summary(plies,before,after):
    output=[]
    for data in [before[:,0],after[:,0]]:
        output.extend([data.mean(),data.std(),np.median(data),np.quantile(data,.1),np.quantile(data,.9)])
    delta=after[:,0]-before[:,0]
    output.extend([delta.mean(),delta.std(),np.quantile(delta,.1),np.quantile(delta,.9)])
    logp=before[:,4]
    output.extend([logp.mean(),logp.std(),np.exp(logp.mean()),before[:,6].mean(),before[:,1].mean(),
        after[:,1].mean(),before[:,2].mean(),after[:,2].mean()])
    masks=[np.asarray(plies)<100,(np.asarray(plies)>=100)&(np.asarray(plies)<200),np.asarray(plies)>=200]
    for mask in masks:
        output.extend([before[mask,0].mean() if mask.any() else 0.,after[mask,0].mean() if mask.any() else 0.])
    output.extend([mask.mean() for mask in masks])
    return output


class Cache:
    def __init__(self,path=None):
        self.db=sqlite3.connect(path or h.ART/'se_raw_cache_v6.sqlite3')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA cache_size=-262144')
        self.db.execute('CREATE TABLE IF NOT EXISTS states (key BLOB PRIMARY KEY,value BLOB)')
        self.db.execute('CREATE TABLE IF NOT EXISTS games (key BLOB PRIMARY KEY,value BLOB)')

    def get(self,table,key):
        if table not in ['states','games']:raise ValueError('Unknown SE cache table')
        row=self.db.execute(f'SELECT value FROM {table} WHERE key=?',(key,)).fetchone()
        return np.frombuffer(row[0],np.float32) if row else None

    def put(self,table,key,value):
        if table not in ['states','games']:raise ValueError('Unknown SE cache table')
        self.db.execute(f'INSERT OR REPLACE INTO {table} VALUES (?,?)',(key,np.asarray(value,np.float32).tobytes()))

    def close(self):
        self.db.commit();self.db.close()


def protocol():
    value=enc.protocol()
    value['summary_source_sha256']=h.normalizer.sha256(__file__)
    value['feature_names']=FEATURE_NAMES
    value['feature_signature']=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    return value


def game_key(value,sgf,color):
    return hashlib.sha256((value['feature_signature']+'\0'+sgf+'\0'+color).encode()).digest()


def variant(info,measured,alternate=False):
    pool=info['alternate_plies'] if alternate else info['plies']
    values=[]
    for (filename,count),data in zip(enc.MODEL_SPECS,measured):
        chosen=enc.select(pool,count)
        before=np.asarray([data[p] for p in chosen]);after=np.asarray([data[p+1] for p in chosen])
        values.extend(summary(chosen,before,after))
    values.extend([len(pool),info['handicap'],info['target']==(1 if alternate else 2),info['komi'],
        len(enc.select(pool,enc.MODEL_SPECS[0][1])),bool(info['alternate_plies'])])
    return np.asarray(values,np.float32)


def extract(parts,limit=0,force=False,cache_path=None,batch_games=128):
    h.ART.mkdir(parents=True,exist_ok=True)
    value=protocol();h.normalizer.write_json(h.ART/'se_protocol_v6.json',value)
    ids=h.source.required_ids(parts)
    if limit:ids=ids[:limit]
    cache=Cache(cache_path);history=h.TrajectoryCache()
    # enc.infer pads its tail to a fixed 512-state GPU shape.
    torch.set_num_threads(6);torch.backends.cudnn.benchmark=True
    models=[enc.load_model(h.ART/'external'/name) for name,_ in enc.MODEL_SPECS]
    # Position tags exclude sample counts and aggregation choices.
    tags=[hashlib.sha256((item['sha256']+value['input_source_sha256']+value['history_source_sha256']+
        value['normalizer_sha256']+value['precision']+value['torch_version']).encode()).digest() for item in value['models']]
    started=time.monotonic();completed=0;calls=[0]*len(models);reused=0
    iterator=iter(h.source.source_rows(ids));done=False
    try:
        while not done:
            batch=[]
            for _ in range(batch_games):
                try:gid,sgf,color=next(iterator)
                except StopIteration:done=True;break
                key=game_key(value,sgf,color)
                if not force and cache.get('games',key) is not None:
                    completed+=1;reused+=1;continue
                moves,states,info=history.get(sgf,color)
                batch.append((gid,key,moves,states,info,enc.physical_key(moves,states)))
            if not batch:continue
            measured=[{} for _ in batch]
            for m,((filename,count),model,tag) in enumerate(zip(enc.MODEL_SPECS,models,tags)):
                needed=[];keys=[];owners=[]
                for i,(gid,key,moves,states,info,physical) in enumerate(batch):
                    turns=enc.select(info['plies'],count)
                    if info['alternate_plies']:turns+=enc.select(info['alternate_plies'],count)
                    nodes=sorted(set(node for p in turns for node in [p,p+1]))
                    measured[i][m]={}
                    for node in nodes:
                        sk=enc.state_key(tag,physical,node)
                        row=None if force else cache.get('states',sk)
                        if row is None:
                            needed.append((moves,states,node));keys.append(sk);owners.append((i,node))
                        else:measured[i][m][node]=row
                if needed:
                    output=enc.infer(model,needed)
                    for sk,(i,node),row in zip(keys,owners,output):
                        cache.put('states',sk,row);measured[i][m][node]=row
                    calls[m]+=len(output)
            for i,(gid,key,moves,states,info,physical) in enumerate(batch):
                data=[measured[i][m] for m in range(len(models))]
                first=variant(info,data)
                delta=variant(info,data,True)-first if info['alternate_plies'] else np.zeros_like(first)
                features=np.concatenate((first,delta))
                if features.shape!=(len(FEATURE_NAMES),) or not np.isfinite(features).all():raise ValueError('Invalid SE feature shape/values')
                cache.put('games',key,features);completed+=1
            cache.db.commit();history.db.commit()
            if completed%128==0 or done:
                print('V6 OFFICIAL SE',parts,'games',completed,'/',len(ids),'cached',reused,'positions',calls,
                    'seconds',round(time.monotonic()-started,1),flush=True)
    finally:
        history.close();cache.close()
    report={'version':__version__,'parts':parts,'games':completed,'cached_games':reused,'model_positions':calls,
        'seconds':time.monotonic()-started,'protocol_signature':value['feature_signature'],'forced':force}
    h.normalizer.write_json(h.ART/('extraction_'+'_'.join(parts)+('_forced' if force else '')+'_v6.json'),report)
    return report


def matrix(ids,cache_path=None):
    value=protocol();cache=Cache(cache_path);rows=[]
    try:
        for gid,sgf,color in h.source.source_rows(ids):
            row=cache.get('games',game_key(value,sgf,color))
            if row is None:raise ValueError(f'SE features missing for source game {gid}')
            rows.append(row)
    finally:cache.close()
    result=np.asarray(rows,np.float32)
    if result.shape!=(len(ids),len(FEATURE_NAMES)):raise ValueError('SE game matrix order/shape mismatch')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parts',nargs='+',default=['train','calibration'])
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args();print(json.dumps(extract(args.parts,args.limit,args.force),indent=2))
