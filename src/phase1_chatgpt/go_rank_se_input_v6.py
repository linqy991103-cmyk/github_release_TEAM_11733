"""v6.0.0: fixed TorchScript input and raw-output contract for official SE models.

18 planes: eight latest-first own/opponent pairs, then Black/White-to-move
flags. Storage uses SGF coordinates; tensor/action indexes use bottom-left Go
coordinates. The policy-head diagnostic verifies this channel interpretation.
Both pre-move and post-move states are retained by the feature extractor.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import go_rank_history_v6 as h

__version__ = '6.0.0'
RAW_NAMES = ['state_score','weight','value','observed_logit','observed_logp','max_logit','entropy','log_normalizer']
MODEL_SPECS = [('se_infty_go.pt',32),('se_go.pt',8),('se_infty_go_2rank.pt',8),('se_infty_go_3rank.pt',8)]
FRACTIONS = [i/(2**power) for power in range(1,9) for i in range(1,2**power,2)]


def select(pool,count):
    output=[]
    for value in FRACTIONS:
        point=pool[min(len(pool)-1,int(len(pool)*value))]
        if point not in output: output.append(point)
        if len(output)>=min(count,len(pool)):break
    return sorted(output)


def load_model(path):
    # File streams avoid the Windows libtorch Unicode filename limitation.
    with Path(path).open('rb') as stream:
        model=torch.jit.load(stream,map_location='cuda').eval()
    if (model.get_num_input_channels(),model.get_action_size(),model.get_game_name()) != (18,362,'go_19x19'):
        raise ValueError('Unexpected official model input/output metadata')
    return model


def protocol():
    paths=[h.ART/'external'/name for name,_ in MODEL_SPECS]
    value={'version':__version__,'models':[{'name':name,'samples':n,'sha256':h.normalizer.sha256(path)}
        for (name,n),path in zip(MODEL_SPECS,paths)],'raw_names':RAW_NAMES,
        'input':'18 planes: latest-first relative own/opponent interleaved histories; Black/White-to-move flags; Go bottom-left coordinates',
        'input_source_sha256':h.normalizer.sha256(__file__),
        'history_source_sha256':h.normalizer.sha256(h.__file__),
        'normalizer_sha256':h.normalizer.sha256(h.normalizer.__file__),
        'torch_version':torch.__version__,'precision':'CUDA autocast float16; output projection float32',
        'fractions':FRACTIONS[:64]}
    value['signature']=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    return value


def state_key(tag,physical,node):
    return hashlib.sha256(tag+physical+int(node).to_bytes(4,'little')).digest()


def physical_key(moves,states):
    return hashlib.sha256(moves.tobytes()+states[0].tobytes()).digest()


def batch_input(records):
    """records contain (moves, packed trajectory, state index)."""
    packed=np.zeros((len(records),8,91),np.uint8)
    turns=np.empty(len(records),np.int64)
    actions=np.empty(len(records),np.int64)
    valid=np.empty(len(records),bool)
    for i,(moves,states,node) in enumerate(records):
        for k in range(8):
            if node-k>=0:packed[i,k]=states[node-k]
        turns[i]=moves[node,0] if node<len(moves) else 3-moves[-1,0]
        point=int(moves[node,1]) if node<len(moves) else 361
        actions[i]=361 if point==361 else (18-point//19)*19+point%19
        valid[i]=node<len(moves)
    encoded=torch.from_numpy(packed).cuda(non_blocking=True)
    ids=torch.arange(361,device='cuda')
    history=(encoded.index_select(2,ids//4).long() >> (2*(ids%4))) & 3
    color=torch.as_tensor(turns,device='cuda')
    own=history==color[:,None,None]
    opponent=history==(3-color[:,None,None])
    planes=torch.stack((own,opponent),2).reshape(-1,16,19,19).flip(2)
    flags=torch.stack((color==1,color==2),1)[:,:,None,None].expand(-1,-1,19,19)
    return torch.cat((planes,flags),1).float(),torch.as_tensor(actions,device='cuda'),torch.as_tensor(valid,device='cuda')


def infer(model,records,batch_size=512):
    output=[]
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):
        for start in range(0,len(records),batch_size):
            batch=records[start:start+batch_size]
            # One fixed physical batch shape permits cuDNN's fast tuned kernel
            # without re-tuning hundreds of variable SGF tail shapes.
            actual=len(batch)
            padded=batch+[batch[-1]]*(batch_size-actual)
            planes,actions,valid=batch_input(padded)
            result=model(planes)
            logits=result['policy_logit'][:actual].float()
            actions,valid=actions[:actual],valid[:actual]
            lse=logits.logsumexp(1)
            picked=logits.gather(1,actions[:,None]).squeeze(1)
            logp=picked-lse
            probabilities=(logits-lse[:,None]).exp()
            entropy=-(probabilities*(logits-lse[:,None])).sum(1)
            values=torch.stack((result['score'][:actual].flatten().float(),result['weight'][:actual].flatten().float(),
                result['value'][:actual].flatten().float(),torch.where(valid,picked,0),torch.where(valid,logp,0),
                logits.amax(1),entropy,lse),1)
            array=values.cpu().numpy()
            if not np.isfinite(array).all():raise FloatingPointError('Nonfinite official SE output')
            output.append(array)
    return np.concatenate(output) if output else np.empty((0,len(RAW_NAMES)),np.float32)
