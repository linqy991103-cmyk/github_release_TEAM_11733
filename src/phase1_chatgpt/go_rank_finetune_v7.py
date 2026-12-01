"""v7.0.0 supervised score-head adaptation, queued after feature ablations.
Only score.fc1/fc2 are fine-tuned; all backbone and policy parameters remain fixed.
The head is trained only on training players and stays frozen for meta-model refit.
"""
import gc,json,time
import numpy as np
import torch
import go_rank_next_v7 as v

HEAD=v.ART/'se_score_head_finetuned_v7.pt'
NAMES=['pre_mean','pre_std','post_mean','post_std','delta_mean','delta_std','samples','handicap']

def sample_records(part):
    m=v.meta(part);seen=set();selected=[];labels=[]
    for owner,label,q in zip(m['players'],m['y'],m['indices']):
        if str(owner) in seen:continue
        seen.add(str(owner));selected.append(int(q[q>=0][0]));labels.append(int(label))
    lookup=dict(zip(selected,labels));records=[];target=[]
    trajectory=v.hist.TrajectoryCache(v.ART/'trajectories_v7.sqlite3')
    try:
        for gid,sgf,color in v.rows(np.asarray(sorted(selected))):
            moves,states,info=trajectory.get(sgf,color)
            for p in v.enc.select(info['plies'],2):records.append((moves,states,p));target.append(lookup[gid]/9.)
    finally:trajectory.close()
    return records,np.asarray(target,np.float32),len(seen)

def train_head():
    marker=v.ART/'score_head_finetune_report_v7.json'
    if HEAD.exists() and marker.exists():return
    v.state('supervised_score_head_finetuning')
    torch.manual_seed(20261110);torch.set_num_threads(6)
    model=v.enc.load_model(v.OLD6/'external'/'se_infty_go.pt')
    names=[]
    for name,p in model.named_parameters():
        p.requires_grad_(name.startswith('score.fc1.') or name.startswith('score.fc2.'))
        if p.requires_grad:names.append(name)
    if len(names)!=4:raise ValueError('Unexpected trainable SE score-head parameters')
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=.02)
    scaler=torch.amp.GradScaler('cuda')
    records,y,players=sample_records('train');cal,cy,calplayers=sample_records('calibration')
    rng=np.random.default_rng(20261110);logs=[];best=float('inf');best_epoch=0
    for epoch in range(1,4):
        order=rng.permutation(len(records));losses=[]
        for start in range(0,len(order),64):
            take=order[start:start+64];batch=[records[i] for i in take]
            planes,_,_=v.enc.batch_input(batch);target=torch.as_tensor(y[take],device='cuda')
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',dtype=torch.float16):
                output=model(planes)['score'].flatten();loss=torch.nn.functional.smooth_l1_loss(output.float(),target)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite score-head loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.)
            scaler.step(optimizer);scaler.update();losses.append(float(loss.detach()))
        predicted=[]
        with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):
            for start in range(0,len(cal),64):
                planes,_,_=v.enc.batch_input(cal[start:start+64]);predicted.extend(model(planes)['score'].flatten().float().cpu().tolist())
        rmse=float(np.sqrt(np.mean((np.asarray(predicted)-cy)**2)))
        row={'epoch':epoch,'train_loss':float(np.mean(losses)),'calibration_state_rmse':rmse};logs.append(row)
        if rmse<best:
            best=rmse;best_epoch=epoch
            with HEAD.open('wb') as f:torch.jit.save(model,f)
        v.write('score_head_finetune_checkpoint_v7.json',{'at':v.now(),'epochs':logs,'selected_epoch':best_epoch,'head_file':str(HEAD),'train_players':players,'calibration_players':calplayers,'validation_not_used':True,'scope':'Only score.fc1 and score.fc2; policy and backbone frozen','source_sha256':v.sha(__file__)})
        print('V7 FINETUNE',row,flush=True)
    v.write(marker.name,{'version':v.VERSION,'trained':True,'at':v.now(),'epochs':logs,'selected_epoch':best_epoch,'training_states':len(records),'training_players':players,'calibration_players':calplayers,'trainable_parameters':names,'model_sha256':v.sha(HEAD),'fine_tuning_source_sha256':v.sha(__file__),'full_refit_scope':'Fine-tuned head remains training-player-only. CatBoost heads may refit on train+calibration+validation after evaluation.'})
    del model,optimizer,scaler,records,cal;gc.collect();torch.cuda.empty_cache()

FROZEN_PROTOCOL=None
def protocol(_):
    global FROZEN_PROTOCOL
    if FROZEN_PROTOCOL is None:FROZEN_PROTOCOL={'signature':v.sha(HEAD),'model_sha256':v.sha(HEAD),'source_sha256':v.sha(__file__),'feature_names':NAMES,'fine_tuning':'score.fc1/fc2 only, train-player-only'}
    return FROZEN_PROTOCOL

def extract(ids,style='finetune',force=False,**unused):
    cache=v.NewCache('score_head_verification_v7.sqlite3' if force else 'score_head_cache_v7.sqlite3')
    trajectory=v.hist.TrajectoryCache(v.ART/('score_head_verify_trajectory_v7.sqlite3' if force else 'trajectories_v7.sqlite3'))
    model=v.enc.load_model(HEAD);signature=protocol(None)['signature'];done=0;start=time.monotonic()
    try:
        iterator=iter(v.rows(ids));finished=False
        while not finished:
            chunk=[];records=[];ranges=[]
            for _ in range(64):
                row=next(iterator,None)
                if row is None:finished=True;break
                gid,sgf,color=row;key=v.teacher.game_key(signature,sgf,color)
                if cache.get('games',key) is not None:done+=1;continue
                moves,states,info=trajectory.get(sgf,color);turns=v.enc.select(info['plies'],4);left=len(records)
                records.extend((moves,states,n) for p in turns for n in [p,p+1]);ranges.append((left,len(records),len(turns),info['handicap']));chunk.append(key)
            if not chunk:continue
            output=v.enc.infer(model,records,batch_size=256)[:,0]
            for key,(left,right,count,handicap) in zip(chunk,ranges):
                scores=output[left:right].reshape(-1,2);before=scores[:,0];after=scores[:,1];delta=after-before
                cache.put('games',key,[before.mean(),before.std(),after.mean(),after.std(),delta.mean(),delta.std(),count,handicap]);done+=1
            cache.db.commit();trajectory.db.commit()
            print('V7 FINETUNED SE FEATURES',done,'/',len(ids),'seconds',round(time.monotonic()-start,1),flush=True)
    finally:cache.close();trajectory.close();del model;gc.collect();torch.cuda.empty_cache()

def main():
    train_head();old_matrix=v.game_matrix
    def matrix(ids,kind='coverage',force=False):
        if kind!='finetune':return old_matrix(ids,kind,force)
        cache=v.NewCache('score_head_verification_v7.sqlite3' if force else 'score_head_cache_v7.sqlite3');out=[]
        try:
            for gid,sgf,color in v.rows(ids):
                value=cache.get('games',v.teacher.game_key(protocol(None)['signature'],sgf,color))
                if value is None:raise ValueError('Missing fine-tuned feature '+str(gid))
                out.append(value)
        finally:cache.close()
        return np.asarray(out,np.float32)
    # Adapter keeps the same v7 calibration, validation, full-fit and CSV checks.
    v.game_matrix=matrix;v.human_names=lambda style:NAMES;v.human_protocol=protocol;v.extract_human=extract
    ids=v.np.load(v.ART/'all_labeled_ids_v7.npy');extract(ids);v.experiment('finetune')

if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        v.write('finetuning_blocked_v7.json',{'at':v.now(),'error':str(e),'traceback':traceback.format_exc(),'checkpoints_preserved':True});raise
