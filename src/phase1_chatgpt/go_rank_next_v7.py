"""v7.0.0 -- read-only reuse of v1-v6; balanced coverage and raw HumanSL.
Run with the saved Windows Python. Every cache/output write is under v7.
Repeated player-disjoint development validation is explicitly NOT a new blind test.
"""
import argparse, contextlib, csv, datetime as dt, gc, hashlib, json, os, sqlite3, sys, time, traceback
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import torch
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
import go_rank_v1 as v1
import go_rank_v2 as v2
import go_rank_history_v6 as hist
import go_rank_se_input_v6 as enc
import go_rank_se_features_v6 as se
import go_rank_fit_se_v6 as fit6
import go_rank_teacher_v5 as teacher
import go_rank_engine_v5 as engine

VERSION='7.0.0'
HERE=Path(__file__).resolve().parent
ART=HERE/'artifacts_v7.0.0'
OLD5=HERE/'artifacts_v5.0.0'
OLD6=HERE/'artifacts_v6.0.0'
PROFILES=['rank_20k','rank_12k','rank_8k','rank_2k','rank_1d','rank_2d','rank_3d','rank_4d','rank_5d','rank_6d','rank_9d']
HUMAN_SAMPLES=4

def now(): return dt.datetime.now(ZoneInfo('Asia/Taipei')).isoformat()
def write(name,data):
    ART.mkdir(parents=True,exist_ok=True)
    target=ART/name; temp=target.with_suffix(target.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    os.replace(temp,target)
def read(name): return json.loads((ART/name).read_text(encoding='utf-8'))
def sha(path): return engine.sha256(path)
def ro(path): return sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True)
def state(stage,**extra):
    value={'version':VERSION,'updated_at':now(),'stage':stage,'pid':os.getpid(),**extra}
    write('run_state_v7.json',value);print('V7 STATE',json.dumps(value,ensure_ascii=False),flush=True)
def frozen_files():
    items={}
    for m in sorted(HERE.glob('delivery_manifest_v*.json')):
        data=json.loads(m.read_text(encoding='utf-8'))
        for item in data.get('files',[]):
            p=Path(item['file'])
            if p.is_file():items[str(p.resolve())]=sha(p)
    for p in HERE.iterdir():
        if p.is_file() and 'v7' not in p.name and p.suffix.lower() in ['.py','.md','.json','.cmd']:
            items[str(p.resolve())]=sha(p)
    for p in v1.SUBMIT.glob('*.csv'):items[str(p.resolve())]=sha(p)
    return items

def guard():
    p=ART/'old_versions_guard_v7.json'
    if not p.exists():write(p.name,{'created_at':now(),'files':frozen_files()})
    for path,digest in read(p.name)['files'].items():
        if not Path(path).is_file() or sha(path)!=digest:raise RuntimeError('Protected v1-v6 artifact changed: '+path)

def load_arrays():
    ys=[];players=[];hashes=[];colors=[]
    for i,rank in enumerate(v1.RANKS):
        m=np.load(v1.ARTIFACT/'feature_cache'/('train_'+rank+'_meta.npz'))
        ys.append(np.full(len(m['player']),i,np.int8));players.append(m['player']);hashes.append(m['game_hash']);colors.append(m['color'])
    return tuple(np.concatenate(x) for x in [ys,players,hashes,colors])

def prepare():
    if (ART/'source_audit_v7.json').exists():return read('source_audit_v7.json')
    state('preparing_balanced_all_player_sources');guard()
    y,players,hashes,colors=load_arrays()
    train,cal,val,split=v1.split_players(y,players,hashes)
    metas={p:{k:np.load(OLD5/(p+'_meta_v5.npz'))[k] for k in ['y','indices','players']} for p in ['train','calibration','validation']}
    for name,mask in [('train',train),('calibration',cal),('validation',val)]:
        if not np.isin(metas[name]['players'],np.unique(players[mask])).all():raise ValueError('Existing split identity mismatch: '+name)
        if not mask[metas[name]['indices'][metas[name]['indices']>=0]].all():raise ValueError('Existing query contains cross-partition game')
    # Every raw player gets a balanced feature pool. Tiny groups may yield fewer than 5 games;
    # their short auxiliary training queries are marked by num_games, not relabeled.
    needed={};groups={};rng=np.random.default_rng(20261110)
    old_ids=np.unique(metas['train']['indices'][metas['train']['indices']>=0]);oldset=set(old_ids.tolist())
    for name,mask in [('train',train),('calibration',cal),('validation',val)]:
        eligible=np.flatnonzero(mask)
        ordered=eligible[np.lexsort((colors[eligible],players[eligible]))]
        boundaries=np.r_[0,np.flatnonzero((players[ordered[1:]]!=players[ordered[:-1]])|(colors[ordered[1:]]!=colors[ordered[:-1]]))+1,len(ordered)]
        for left,right in zip(boundaries[:-1],boundaries[1:]):
            ids=rng.permutation(ordered[left:right]);player=str(players[ids[0]]);color=str(colors[ids[0]])
            if name=='train':ids=np.asarray(sorted(ids,key=lambda g:(int(g) not in oldset)),np.int32)
            selected=ids[:20]
            groups[name,player,color]=selected
            for gid in selected:needed[int(gid)]=name
        print('V7 BALANCED GROUPS',name,len(boundaries)-1,flush=True)
    # Keep every original v5 train/cal/validation question unchanged for controlled comparisons.
    for name,m in metas.items():
        for gid in np.unique(m['indices'][m['indices']>=0]):
            gid=int(gid)
            if gid in needed and needed[gid]!=name:raise ValueError('Cross-partition source index')
            needed[gid]=name
    original=metas['train'];seen={tuple(sorted(q[q>=0])) for q in original['indices']}
    extra_y=[];extra_q=[];extra_p=[]
    for (name,player,color),ids in groups.items():
        if name!='train':continue
        for n in ([len(ids)] if len(ids)<5 else [n for n in [5,10,15,20] if n<=len(ids)]):
            selected=np.sort(rng.choice(ids,n,replace=False));key=tuple(selected)
            if key in seen:continue
            seen.add(key);q=np.full(20,-1,np.int32);q[:n]=selected
            extra_y.append(int(y[selected[0]]));extra_q.append(q);extra_p.append(player)
    metas['train']={'y':np.concatenate([original['y'],np.asarray(extra_y,np.int8)]),'indices':np.concatenate([original['indices'],np.asarray(extra_q,np.int32)]),'players':np.concatenate([original['players'],np.asarray(extra_p,dtype=players.dtype)])}
    for name,m in metas.items():np.savez_compressed(ART/(name+'_meta_v7.npz'),**m)
    ids=np.asarray(sorted(needed),np.int32);np.save(ART/'all_labeled_ids_v7.npy',ids)
    for name in metas:np.save(ART/(name+'_coverage_ids_v7.npy'),np.asarray([i for i in ids if needed[int(i)]==name],np.int32))
    db=sqlite3.connect(ART/'source_games_v7.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS records (gid INTEGER PRIMARY KEY, partition TEXT, sgf TEXT, color TEXT)')
    audit=json.loads((OLD5/'source_audit_v5.json').read_text(encoding='utf-8'))
    sources=[]
    for label,rank in enumerate(v1.RANKS):
        p=v1.TRAIN/('train_'+rank+'.csv')
        expected=next(a['sha256'] for a in audit['training_sources'] if a['rank']==rank)
        if sha(p)!=expected:raise ValueError('Raw training source changed: '+str(p))
        batch=[];count=0
        for local,row in enumerate(v1.rows(p)):
            gid=label*100000+local;count+=1
            if gid in needed:
                if str(row['player_id'])!=str(players[gid]) or row['rank']!=rank or row['color']!=colors[gid]:raise ValueError('Source row identity mismatch')
                batch.append((gid,needed[gid],row['sgf_content'],row['color']))
        if count!=100000:raise ValueError('Unexpected raw file length')
        db.executemany('INSERT OR REPLACE INTO records VALUES (?,?,?,?)',batch);db.commit()
        sources.append({'file':str(p),'sha256':expected,'selected_games':len(batch)})
        print('V7 SOURCE INDEX',rank,len(batch),flush=True)
    # Read actual test rows and compare the frozen parent identity. No test rank labels.
    import predict_se_v6 as pred6
    records,test_q,test_ids=pred6.reload_test()
    old=ro(OLD5/'source_games_v5.sqlite3')
    db.executemany('INSERT OR REPLACE INTO records VALUES (?,?,?,?)',old.execute("SELECT gid,partition,sgf,color FROM records WHERE partition='test'"));db.commit();db.close();old.close()
    np.save(ART/'test_sets_v7.npy',test_q);write('test_records_v7.json',records)
    represented=np.unique(players[ids]);missing=np.setdiff1d(np.unique(players),represented)
    if len(missing):raise ValueError('All-player coverage misses '+str(missing.tolist()))
    result={'version':VERSION,'created_at':now(),'source_games':len(ids),'source_players':len(represented),'raw_players':len(np.unique(players)),'missing_players':missing.tolist(),'split':split,'queries':{n:len(m['y']) for n,m in metas.items()},'query_players':{n:len(np.unique(m['players'])) for n,m in metas.items()},'selected_games_by_partition':{n:int(sum(p==n for p in needed.values())) for n in metas},'sources':sources,'test_games':len(test_ids),'test_questions':len(records),'calibration_validation_identity':'unchanged original v5 metadata, same players and source indices','note':'Same reused development validation; not a new blind test. Counts are source coverage targets until neural extraction completes. No test labels used.'}
    write('source_audit_v7.json',result);print('V7 COVERAGE PLAN',json.dumps(result,ensure_ascii=False),flush=True);return result

def rows(ids):
    db=ro(ART/'source_games_v7.sqlite3')
    try:
        for start in range(0,len(ids),512):
            group=[int(x) for x in ids[start:start+512]]
            data=list(db.execute('SELECT gid,sgf,color FROM records WHERE gid IN ('+','.join('?' for _ in group)+') ORDER BY gid',group))
            if len(data)!=len(group):raise ValueError('Missing v7 source rows')
            yield from data
    finally:db.close()

class NewCache:
    def __init__(self,name,old=None):
        self.db=sqlite3.connect(ART/name);self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA cache_size=-131072')
        for table in ['games','states','positions']:self.db.execute('CREATE TABLE IF NOT EXISTS '+table+' (key PRIMARY KEY,value BLOB)')
        self.old=ro(old) if old else None
    def get(self,table,key,old=True):
        r=self.db.execute('SELECT value FROM '+table+' WHERE key=?',(key,)).fetchone()
        if r is None and old and self.old:r=self.old.execute('SELECT value FROM '+table+' WHERE key=?',(key,)).fetchone()
        return None if r is None else np.frombuffer(r[0],np.float32)
    def put(self,table,key,value):self.db.execute('INSERT OR REPLACE INTO '+table+' VALUES (?,?)',(key,np.asarray(value,np.float32).tobytes()))
    def close(self):
        self.db.commit();self.db.close()
        if self.old:self.old.close()

SE_PROTOCOL=None
def protocol_se():
    global SE_PROTOCOL
    if SE_PROTOCOL is None:SE_PROTOCOL=se.protocol()
    return SE_PROTOCOL

def extract_se(ids,force=False,smoke=False):
    value=protocol_se();name='se_verification_v7.sqlite3' if force else 'se_cache_v7.sqlite3'
    cache=NewCache(name,None if force else OLD6/'se_raw_cache_v6.sqlite3')
    trajectory=hist.TrajectoryCache(ART/('trajectories_verify_v7.sqlite3' if force else 'trajectories_v7.sqlite3'))
    models=None;tags=None;done=0;reused=0;started=time.monotonic()
    try:
        iterator=iter(rows(ids));finished=False
        while not finished:
            chunk=[]
            for _ in range(128):
                row=next(iterator,None)
                if row is None:finished=True;break
                gid,sgf,color=row;key=se.game_key(value,sgf,color)
                if cache.get('games',key) is not None:done+=1;reused+=1;continue
                moves,states,info=trajectory.get(sgf,color)
                chunk.append((key,moves,states,info,enc.physical_key(moves,states)))
            if not chunk:continue
            if models is None:
                torch.set_num_threads(6);torch.backends.cudnn.benchmark=True
                models=[enc.load_model(OLD6/'external'/n) for n,_ in enc.MODEL_SPECS]
                tags=[hashlib.sha256((m['sha256']+value['input_source_sha256']+value['history_source_sha256']+value['normalizer_sha256']+value['precision']+value['torch_version']).encode()).digest() for m in value['models']]
            measured=[{} for _ in chunk]
            for m,((filename,count),model,tag) in enumerate(zip(enc.MODEL_SPECS,models,tags)):
                missing=[];keys=[];owners=[]
                for i,(key,moves,states,info,physical) in enumerate(chunk):
                    turns=enc.select(info['plies'],count)
                    if info['alternate_plies']:turns+=enc.select(info['alternate_plies'],count)
                    measured[i][m]={}
                    for node in sorted({n for p in turns for n in [p,p+1]}):
                        sk=enc.state_key(tag,physical,node);r=cache.get('states',sk)
                        if r is None:missing.append((moves,states,node));keys.append(sk);owners.append((i,node))
                        else:measured[i][m][node]=r
                if missing:
                    for sk,(i,node),r in zip(keys,owners,enc.infer(model,missing,batch_size=128)):
                        cache.put('states',sk,r);measured[i][m][node]=r
            for i,(key,moves,states,info,physical) in enumerate(chunk):
                data=[measured[i][m] for m in range(len(models))];first=se.variant(info,data)
                features=np.r_[first,se.variant(info,data,True)-first if info['alternate_plies'] else np.zeros_like(first)]
                if len(features)!=260 or not np.isfinite(features).all():raise ValueError('SE feature contract violated')
                cache.put('games',key,features);done+=1
            cache.db.commit();trajectory.db.commit()
            elapsed=time.monotonic()-started
            print('V7 SE',done,'/',len(ids),'reused',reused,'seconds',round(elapsed,1),flush=True)
            state('extracting_all_player_se',processed=done,total=len(ids),reused=reused,seconds=elapsed,forced=force)
    finally:
        cache.close();trajectory.close();del models;gc.collect();torch.cuda.empty_cache()
    result={'games':done,'reused':reused,'seconds':time.monotonic()-started,'forced':force}
    write(('smoke_' if smoke else '')+('se_verification' if force else 'se_extraction')+'_v7.json',result);return result

def game_matrix(ids,kind='coverage',force=False):
    if kind=='coverage':
        c=NewCache('se_verification_v7.sqlite3' if force else 'se_cache_v7.sqlite3',None if force else OLD6/'se_raw_cache_v6.sqlite3')
        key=lambda s,col:se.game_key(protocol_se(),s,col)
    else:
        c=NewCache('human_verification_'+kind+'_v7.sqlite3' if force else 'human_'+kind+'_v7.sqlite3')
        signature=human_protocol(kind)['signature'];key=lambda s,col:teacher.game_key(signature,s,col)
    output=[]
    try:
        for gid,sgf,color in rows(ids):
            value=c.get('games',key(sgf,color))
            if value is None:raise ValueError('Missing '+kind+' game '+str(gid))
            output.append(value)
    finally:c.close()
    result=np.asarray(output,np.float32)
    if not np.isfinite(result).all():raise ValueError('Nonfinite feature matrix')
    return result

HUMAN_PROTOCOL={}
def human_protocol(style):
    if style in HUMAN_PROTOCOL:return HUMAN_PROTOCOL[style]
    parent,paths=teacher.protocol();profiles=PROFILES if style=='modern' else [p.replace('rank_','preaz_') for p in PROFILES]
    value={'version':VERSION,'profiles':profiles,'raw_policy_visits':1,'samples':HUMAN_SAMPLES,'human_tag':parent['human_tag'],'parent_config_sha256':parent['files']['config'],'normalizer_sha256':parent['normalizer_sha256'],'feature_schema':'per-profile logp/std/entropy/surprisal/gap/relative9d + early/middle/late logp entropy relative and coverage; alternate deltas','source_sha256':sha(__file__)}
    value['signature']=teacher.digest(value);value['paths']=paths;HUMAN_PROTOCOL[style]=value;return value

def human_names(style):
    profiles=human_protocol(style)['profiles'];one=[]
    for p in profiles:
        one.extend(p+'__'+s for s in ['logp_mean','logp_std','entropy_mean','surprisal_q90','policy_gap_mean','relative9d_mean'])
        for stage in ['early','middle','late']:
            one.extend(p+'__'+stage+'__'+s for s in ['logp_mean','entropy_mean','relative9d_mean','fraction'])
    one+=['samples','own_moves','handicap','is_white','komi','has_alternate']
    return one+['alternate_delta_'+n for n in one]

def summarize_human(game,alternate,data,profiles):
    def variant(g):
        turns=g['plies'];reference=np.asarray([data[profiles[-1],p][0] for p in turns]);out=[]
        for profile in profiles:
            x=np.asarray([data[profile,p] for p in turns]);logp=x[:,0];ent=x[:,1];relative=logp-reference
            out.extend([logp.mean(),logp.std(),ent.mean(),np.quantile(-logp,.9),x[:,2].mean(),relative.mean()])
            a=np.asarray(turns)
            for mask in [a<100,(a>=100)&(a<200),a>=200]:
                out.extend([logp[mask].mean() if mask.any() else 0.,ent[mask].mean() if mask.any() else 0.,relative[mask].mean() if mask.any() else 0.,mask.mean()])
        out.extend([len(turns),g['own_move_count'],g['handicap'],g['color']=='W',g['komi'],alternate is not None])
        return np.asarray(out,np.float32)
    first=variant(game);return np.r_[first,variant(alternate)-first if alternate else np.zeros_like(first)]

def extract_human(ids,style='modern',force=False,smoke=False):
    value=human_protocol(style);paths=value['paths'];profiles=value['profiles'];started=time.monotonic();done=reused=positions=0
    c=NewCache(('human_verification_' if force else 'human_')+style+'_v7.sqlite3',None if force else OLD5/'teacher_cache_v5.sqlite3')
    h=None
    try:
        iterator=iter(rows(ids));finished=False
        while not finished:
            chunk=[]
            for _ in range(32):
                row=next(iterator,None)
                if row is None:finished=True;break
                gid,sgf,color=row;key=teacher.game_key(value['signature'],sgf,color)
                if c.get('games',key,old=False) is not None:done+=1;reused+=1;continue
                game,alternate=teacher.variants(sgf,color,HUMAN_SAMPLES);chunk.append((gid,key,game,alternate))
            if not chunk:continue
            data={};requests=[];lookup={}
            for local,(gid,key,game,alternate) in enumerate(chunk):
                data[gid]={};common={k:game[k] for k in ['moves','initialStones','rules','komi']}
                common.update(boardXSize=19,boardYSize=19,initialPlayer=game['moves'][0][0],includePolicy=True)
                for profile in profiles:
                    missing=[]
                    for turn in game['all_plies']:
                        pk=teacher.position_key(value['human_tag'],game['board_key'],profile,turn);record=c.get('positions',pk)
                        if record is None:missing.append(turn)
                        else:data[gid][profile,turn]=record
                    if missing:
                        token=str(local)+'_'+profile;lookup[token]=(gid,game,profile)
                        requests.append({**common,'id':token,'moves':game['moves'][:max(missing)],'analyzeTurns':missing,'maxVisits':1,'overrideSettings':{'humanSLProfile':profile,'ignorePreRootHistory':False}})
            if requests:
                if h is None:
                    h=engine.AnalysisEngine(paths['engine'],paths['human_model'],paths['config'],ART/('human_'+style+'_engine_v7.log'),timeout=600)
                    metadata=teacher.engine_metadata(h,True);write('human_'+style+'_metadata_v7.json',metadata)
                response=h.analyze(requests)
                for (token,turn),result in response.items():
                    gid,game,profile=lookup[token];record=teacher.pack_result(result,game,turn)
                    data[gid][profile,turn]=record;c.put('positions',teacher.position_key(value['human_tag'],game['board_key'],profile,turn),record)
                positions+=len(response)
            for gid,key,game,alternate in chunk:
                vector=summarize_human(game,alternate,data[gid],profiles)
                if vector.shape!=(len(human_names(style)),) or not np.isfinite(vector).all():raise ValueError('HumanSL contract violated')
                c.put('games',key,vector);done+=1
            c.db.commit();elapsed=time.monotonic()-started
            print('V7 HUMAN',style,done,'/',len(ids),'positions',positions,'seconds',round(elapsed,1),flush=True)
            state('extracting_multirank_humansl',style=style,processed=done,total=len(ids),positions=positions,forced=force)
    finally:
        if h is not None:h.close()
        c.close()
    result={'style':style,'games':done,'positions':positions,'reused':reused,'seconds':time.monotonic()-started,'forced':force,'raw_policy_visits':1}
    write(('smoke_' if smoke else '')+('human_verification_' if force else 'human_extraction_')+style+'_v7.json',result);return result

def meta(part):
    if part=='test':return {'indices':np.load(ART/'test_sets_v7.npy')}
    m=np.load(ART/(part+'_meta_v7.npz'));return {k:m[k] for k in m.files}
def features(part,style=None,force=False):
    m=meta(part);indices=m['indices'];ids=np.unique(indices[indices>=0]);arrays=[game_matrix(ids,'coverage',force=force)]
    names=list(se.FEATURE_NAMES)
    if style:arrays.append(game_matrix(ids,style,force=force));names+=human_names(style)
    games=np.concatenate(arrays,axis=1);output=[]
    for q in indices:
        selected=q[q>=0];local=np.searchsorted(ids,selected)
        if not np.array_equal(ids[local],selected):raise ValueError('Query index order mismatch')
        output.append(v2.set_features(games[local]))
    result=np.asarray(output,np.float32);set_names=['num_games']+[s+'__'+n for s in ['mean','std','q25','q50','q75'] for n in names]
    if result.shape!=(len(indices),len(set_names)) or not np.isfinite(result).all():raise ValueError('Set feature contract violated')
    return result,m,set_names

def prior_cal():
    report=json.loads((OLD6/'selection_frozen_v6.json').read_text(encoding='utf-8'));s=report['selection']
    p=np.mean([np.load(OLD6/(n+'_cal_probability_v6.npy')) for n in s['models']],axis=0)
    return fit6.fuse(fit6.prior_calibration(),p,s)
def priors(part):
    if part=='calibration':return prior_cal()
    if part=='validation':return np.load(OLD6/'validation_final_probability_v6.npy')
    with np.load(OLD6/'test_probability_v6.npz') as stored:
        expected=[r['question_id'] for r in read('test_records_v7.json')]
        if stored['question_id'].tolist()!=expected:raise ValueError('Parent test probability order mismatch')
        return stored['probability']
def sample_weights(m):
    owners,inverse,counts=np.unique(m['players'],return_inverse=True,return_counts=True)
    w=1./counts[inverse];return w/w.mean()
def prob(model,x,config):
    if config['regression']:
        z=model.predict(x);r=-.5*((z[:,None]-np.arange(10)[None])/config['sigma'])**2;r-=r.max(1,keepdims=True);p=np.exp(r);return p/p.sum(1,keepdims=True)
    if model.classes_.tolist()!=list(range(10)):raise ValueError('Class label order mismatch')
    return model.predict_proba(x,thread_count=6)
def fused(old,p,selection):return v2.temperature((1-selection['weight'])*old+selection['weight']*p,selection['temperature'])
def model_cls(c):return CatBoostRegressor if c['regression'] else CatBoostClassifier
def model_params(c,iterations):
    params=dict(iterations=iterations,depth=c['depth'],learning_rate=.045,l2_leaf_reg=25,loss_function='RMSE' if c['regression'] else 'MultiClass',task_type='GPU',devices='0',gpu_ram_part=.65,thread_count=6,random_seed=20261110,border_count=64,allow_writing_files=False,verbose=400)
    if not c['regression']:params['auto_class_weights']='Balanced'
    return params

def experiment(style=None):
    name=style or 'coverage';frozen=ART/(name+'_selection_frozen_v7.json');final_report=ART/(name+'_comparison_v7.json')
    if final_report.exists():
        saved=read(final_report.name)
        if saved['has_gain']:deliver(saved,style)
        return saved
    state('training_'+name);train,tm,names=features('train',style);cal,cm,cn=features('calibration',style)
    if names!=cn:raise ValueError('Train/calibration feature order differs')
    prior=priors('calibration');records=[];predictions={}
    configs=[dict(name='classifier4',depth=4,regression=False),dict(name='classifier6',depth=6,regression=False),dict(name='ordinal4',depth=4,regression=True,sigma=.75)]
    for c in configs:
        path=ART/(name+'_'+c['name']+'_development_v7.cbm');reportpath=path.with_suffix('.json')
        if path.exists() and reportpath.exists():
            c=json.loads(reportpath.read_text(encoding='utf-8'));model=model_cls(c)();model.load_model(str(path))
        else:
            model=model_cls(c)(**model_params(c,2400));model.fit(Pool(train,tm['y'],weight=sample_weights(tm),feature_names=names),eval_set=Pool(cal,cm['y'],feature_names=names),early_stopping_rounds=150)
            c={**c,'iterations':int(model.tree_count_)}
            if c['regression']:
                c['sigma']=max([.5,.75,1.,1.25],key=lambda s:v1.competition_score(cm['y'],v1.utility_decision(prob(model,cal,{**c,'sigma':s}))))
            model.save_model(str(path));write(reportpath.name,c)
        p=prob(model,cal,c);np.save(ART/(name+'_'+c['name']+'_cal_probability_v7.npy'),p);predictions[c['name']]=p
        c['calibration_score']=v1.competition_score(cm['y'],v1.utility_decision(p));records.append(c)
    grid=[]
    for combination in [[c['name']] for c in configs]+[['classifier4','classifier6'],['classifier4','classifier6','ordinal4']]:
        p=np.mean([predictions[n] for n in combination],axis=0)
        for w in [0.,.15,.25,.4,.6,.8,1.]:
            for t in [.8,1.,1.2]:
                s={'models':combination,'weight':w,'temperature':t};s['score']=v1.competition_score(cm['y'],v1.utility_decision(fused(prior,p,s)));grid.append(s)
    chosen=max(grid,key=lambda s:s['score']);report={'version':VERSION,'experiment':name,'created_at':now(),'selection':chosen,'candidates':records,'feature_names':names,'source_sha256':sha(__file__),'se_protocol':protocol_se(),'human_protocol':({k:v for k,v in human_protocol(style).items() if k!='paths'} if style else None),'calibration_grid':grid,'baseline_calibration_score':v1.competition_score(cm['y'],v1.utility_decision(prior)),'note':'Choices frozen on unchanged calibration players before paired reused validation. Validation is not a new blind test.'}
    write(frozen.name,report);del train,cal;gc.collect()
    state('paired_validation_'+name)
    x,vm,n=features('validation',style);p=predict_models(x,report,full=False);old=priors('validation');new=fused(old,p,chosen)
    np.save(ART/(name+'_validation_probability_v7.npy'),new)
    before=v1.competition_score(vm['y'],v1.utility_decision(old));after=v1.competition_score(vm['y'],v1.utility_decision(new))
    oldhit=(v1.utility_decision(old)==vm['y']).astype(float)+np.exp(-1)*(np.abs(v1.utility_decision(old)-vm['y'])==1)
    newhit=(v1.utility_decision(new)==vm['y']).astype(float)+np.exp(-1)*(np.abs(v1.utility_decision(new)-vm['y'])==1)
    owners=np.unique(vm['players']);delta=np.asarray([(newhit-oldhit)[vm['players']==p].mean() for p in owners]);rng=np.random.default_rng(20261110)
    boot=np.asarray([rng.choice(delta,len(delta),replace=True).mean() for _ in range(4000)])
    report.update(validation_queries=len(vm['y']),validation_players=len(owners),baseline_score=before,candidate_score=after,query_gain=after-before,equal_player_gain=float(delta.mean()),player_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),has_gain=bool(after>before and chosen['weight']>0))
    # Save every experiment independently. No validation-driven parameter changes.
    write(final_report.name,report);print('V7 COMPARISON',name,before,after,report['has_gain'],flush=True)
    if report['has_gain']:deliver(report,style)
    return report

def predict_models(x,report,full=False):
    if sha(__file__)!=report['source_sha256']:raise ValueError('Training/inference code changed')
    if protocol_se()!=report['se_protocol']:raise ValueError('SE input/model protocol changed')
    if report.get('human_protocol') is not None:
        current={k:value for k,value in human_protocol(report['experiment']).items() if k!='paths'}
        if current!=report['human_protocol']:raise ValueError('HumanSL/fine-tuned input-model protocol changed')
    if x.shape[1]!=len(report['feature_names']):raise ValueError('Feature dimension mismatch')
    p=[]
    for name in report['selection']['models']:
        c=next(c for c in report['candidates'] if c['name']==name);model=model_cls(c)();model.load_model(str(ART/(report['experiment']+'_'+name+('_final' if full else '_development')+'_v7.cbm')))
        if model.feature_names_!=report['feature_names']:raise ValueError('Model feature order mismatch')
        p.append(prob(model,x,c))
    return np.mean(p,axis=0)

def deliver(report,style):
    name=report['experiment'];submission_report=ART/(name+'_delivery_v7.json')
    if submission_report.exists():return read(submission_report.name)
    state('full_fit_'+name);arrays=[];truth=[];owner=[];indices=[]
    for part in ['train','calibration','validation']:
        x,m,n=features(part,style);arrays.append(x);truth.append(m['y']);owner.append(m['players']);indices.append(m['indices'])
    x=np.concatenate(arrays);y=np.concatenate(truth);weights=sample_weights({'players':np.concatenate(owner)});del arrays;gc.collect()
    for modelname in report['selection']['models']:
        c=next(c for c in report['candidates'] if c['name']==modelname);p=ART/(name+'_'+modelname+'_final_v7.cbm')
        if not p.exists():
            model=model_cls(c)(**model_params(c,c['iterations']));model.fit(Pool(x,y,weight=weights,feature_names=report['feature_names']));model.save_model(str(p))
    del x;gc.collect();torch.cuda.empty_cache()
    testsets=np.load(ART/'test_sets_v7.npy');testids=np.unique(testsets[testsets>=0]);extract_se(testids)
    if style:extract_human(testids,style)
    test,m,n=features('test',style);p=fused(priors('test'),predict_models(test,report,full=True),report['selection']);pred=v1.utility_decision(p)
    # Re-read all raw test inputs and verify question/index identity before writing.
    import predict_se_v6 as pred6
    records,q,ids=pred6.reload_test();np.testing.assert_array_equal(q,m['indices'])
    stamp=dt.datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    target=v1.SUBMIT/('submission_rank_v'+VERSION+'_'+name+'_'+stamp+'.csv');lookup={r['question_id']:v1.RANKS[int(i)] for r,i in zip(records,pred)}
    # Candidate is first written only under v7 until independent raw inference agrees.
    staging=ART/target.name
    with staging.open('x',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=['question_id','pred_rank'],lineterminator='\n');w.writeheader()
        for row in v1.rows(v1.TEST/'sample_submission_rank.csv'):w.writerow({'question_id':row['question_id'],'pred_rank':lookup[row['question_id']]})
    checks=v1.check_submission(staging,v1.TEST)
    if not checks['valid']:raise ValueError('Submission format rejected')
    state('fresh_800_question_verification_'+name);extract_se(testids,force=True)
    if style:extract_human(testids,style,force=True)
    fresh,fm,fn=features('test',style,force=True);p2=fused(priors('test'),predict_models(fresh,report,full=True),report['selection']);pred2=v1.utility_decision(p2)
    if not np.array_equal(pred,pred2):raise ValueError('Fresh 800-question inference labels differ; candidate not promoted')
    guard();target.write_bytes(staging.read_bytes())
    np.savez_compressed(ART/(name+'_test_probability_v7.npz'),question_id=np.asarray([r['question_id'] for r in records]),probability=p)
    result={'version':VERSION,'experiment':name,'created_at':now(),'trained':True,'submission':str(target),'checks':v1.check_submission(target,v1.TEST),'source_audit':read('source_audit_v7.json'),'validation_score':report['candidate_score'],'calibration_score':report['selection']['score'],'gain':report['query_gain'],'matching_fresh_questions':len(pred),'probability_max_drift':float(np.abs(p-p2).max()),'raw_test_sgfs_reloaded':True,'new_neural_features_fresh':True,'frozen_v6_parent_probability_reused':True,'external_se_finetuned':False,'platform_uploaded':False,'model_dependencies':[{'file':str(f),'sha256':sha(f)} for f in ART.glob(name+'_*_final_v7.cbm')]}
    write(submission_report.name,result)
    best=ART/'latest_verified_candidate_v7.json'
    if not best.exists() or result['calibration_score']>read(best.name).get('calibration_score',-1):
        write(best.name,result)
    print('V7 VERIFIED SUBMISSION',str(target),flush=True);return result

def smoke():
    prepare();ids=np.load(ART/'all_labeled_ids_v7.npy')[:2]
    extract_se(ids,smoke=True);extract_human(ids,'modern',smoke=True);extract_human(ids,'preaz',smoke=True)
    for kind in ['coverage','modern','preaz']:
        x=game_matrix(ids,kind)
        if x.shape[0]!=2 or not np.isfinite(x).all():raise ValueError('Smoke feature matrix invalid')
    write('smoke_passed_v7.json',{'created_at':now(),'real_gpu_se':True,'real_humansl_modern_preaz':True,'raw_policy_visits':1,'test_labels_used':False,'trained':False,'submission_created':False});guard()

def main(mode):
    ART.mkdir(parents=True,exist_ok=True)
    if mode=='prepare':prepare();return
    if mode=='smoke':smoke();return
    prepare();guard()
    if not (ART/'smoke_passed_v7.json').exists():smoke()
    audit=read('source_audit_v7.json');ids=np.load(ART/'all_labeled_ids_v7.npy')
    extract_se(ids);state('all_player_se_complete',source_games=len(ids),source_players=audit['source_players'])
    experiment()
    for style in ['modern','preaz']:
        try:
            extract_human(ids,style);experiment(style)
        except Exception as e:
            write(style+'_blocked_v7.json',{'at':now(),'error':str(e),'traceback':traceback.format_exc(),'checkpoints_preserved':True})
            if style=='modern':raise
    guard();state('feature_experiments_complete',candidate_available=(ART/'latest_verified_candidate_v7.json').exists(),finetuning_status='starting_score_head_adaptation')
    import subprocess
    result=subprocess.run([sys.executable,'-X','utf8','-u',str(HERE/'go_rank_finetune_v7.py')],cwd=HERE)
    summary={'at':now(),'finetune_exit_code':result.returncode,'experiments':[],'selection_basis':'Calibration only; validation is a reused development gate, not blind.'}
    for file in ART.glob('*_comparison_v7.json'):
        r=json.loads(file.read_text(encoding='utf-8'));summary['experiments'].append({k:r[k] for k in ['experiment','baseline_score','candidate_score','query_gain','has_gain','selection']})
    if (ART/'latest_verified_candidate_v7.json').exists():summary['best_verified_candidate']=read('latest_verified_candidate_v7.json')
    write('comparison_report_v7.json',summary)
    guard();state('completed' if result.returncode==0 else 'features_complete_finetuning_blocked',candidate_available=(ART/'latest_verified_candidate_v7.json').exists(),finetune_exit_code=result.returncode)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['prepare','smoke','run'],default='run');args=parser.parse_args()
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:main(args.mode)
    except Exception as exc:
        state('blocked_error',error=str(exc),traceback=traceback.format_exc(),checkpoints_preserved=True);raise
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
