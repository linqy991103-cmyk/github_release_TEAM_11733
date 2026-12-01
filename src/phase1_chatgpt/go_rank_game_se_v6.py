"""v6.0.0: per-game rank learning with calibrated multi-game aggregation."""
import numpy as np
from catboost import CatBoostClassifier,Pool
import go_rank_v2 as v2
import go_rank_history_v6 as h
import go_rank_se_features_v6 as se
import go_rank_teacher_v5 as teacher
from go_rank_game_strength_v5 import pool_probability,predict

__version__='6.0.0'
NAMES=['se__'+n for n in se.FEATURE_NAMES]+['katago__'+n for n in teacher.FEATURE_NAMES]
CONFIG=dict(name='game_strength',group='game',depth=6,iterations=2500,learning_rate=.04,l2_leaf_reg=40)


def develop(train,cal,meta,parameters):
    tx,_,ti=train;cx,_,ci=cal
    if np.any(ti>=1000000) or np.any(ci>=1000000):raise ValueError('Unlabeled games entered supervised game learning')
    model=CatBoostClassifier(**parameters(CONFIG))
    print('V6 GAME STRENGTH',len(ti),'training games',len(ci),'calibration games',flush=True)
    model.fit(Pool(tx,ti//100000,feature_names=NAMES),eval_set=Pool(cx,ci//100000,feature_names=NAMES),early_stopping_rounds=140)
    model.save_model(str(h.ART/'game_strength_development_v6.cbm'))
    records=[];probabilities={}
    important=np.argsort(model.feature_importances_)[-20:][::-1]
    for aggregation in ['arithmetic','geometric']:
        name='game_'+aggregation;p=predict(model,cal,aggregation)
        record={**CONFIG,'name':name,'file_stem':'game_strength','aggregation':aggregation,
            'selected_iterations':int(model.tree_count_),'columns':list(range(len(NAMES))),
            'calibration':v2.scores(p,meta['y'],meta['indices'],meta['players']),
            'top_features':[{'feature':NAMES[i],'importance':float(model.feature_importances_[i])} for i in important]}
        records.append(record);probabilities[name]=p
        np.save(h.ART/f'{name}_cal_probability_v6.npy',p)
        print('V6 GAME CALIBRATION',name,record['calibration']['competition_score'],flush=True)
    return records,probabilities


def final(config,data,parameters):
    x=np.concatenate([part[0] for part in data]);ids=np.concatenate([part[2] for part in data])
    if len(np.unique(ids))!=len(ids) or np.any(ids>=1000000):raise ValueError('Duplicated/unlabeled full-fit game')
    model=CatBoostClassifier(**parameters(config,config['selected_iterations']))
    print('V6 FULL GAME STRENGTH',len(ids),'games',flush=True)
    model.fit(Pool(x,ids//100000,feature_names=NAMES))
    model.save_model(str(h.ART/'game_strength_final_v6.cbm'))
    return len(ids)
