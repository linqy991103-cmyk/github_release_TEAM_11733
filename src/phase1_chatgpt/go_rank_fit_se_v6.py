"""v6.0.0: calibrated supervised adaptation of published strength features.

Calibration selects models/fusion. The reused player-disjoint development
validation is evaluated only after saving that selection; it is not a new
blind holdout. Frozen v5 probabilities are never in-sample stacker inputs.
"""
import argparse
import json
import numpy as np
from catboost import CatBoostClassifier,CatBoostRegressor,Pool
import go_rank_v1 as v1
import go_rank_v2 as v2
import go_rank_history_v6 as h
import go_rank_se_features_v6 as se
import go_rank_fit_teacher_v5 as parent
import go_rank_game_se_v6 as game

__version__='6.0.0'
ART=h.ART
GAME_DATA={}
SE_NAMES=['num_games']+[f'{stat}__{name}' for stat in ['mean','std','q25','q50','q75'] for name in se.FEATURE_NAMES]
NAMES=SE_NAMES+['katago__'+name for name in parent.TEACHER_SET_NAMES[1:]]
CONFIGS=[dict(name='se_depth4',group='se',depth=4,iterations=2200,learning_rate=.05,l2_leaf_reg=20),
    dict(name='se_depth6',group='se',depth=6,iterations=2200,learning_rate=.04,l2_leaf_reg=30),
    dict(name='combined_depth4',group='all',depth=4,iterations=2500,learning_rate=.05,l2_leaf_reg=20),
    dict(name='combined_depth6',group='all',depth=6,iterations=2500,learning_rate=.04,l2_leaf_reg=30),
    dict(name='ordinal_depth4',group='all',regression=True,depth=4,iterations=2500,learning_rate=.04,l2_leaf_reg=20)]


def pool(games,indices,ids):
    output=np.empty((len(indices),len(SE_NAMES)),np.float32)
    for i,query in enumerate(indices):
        selected=query[query>=0];local=np.searchsorted(ids,selected)
        if np.any(local>=len(ids)) or not np.array_equal(ids[local],selected):
            raise ValueError('SE game features do not cover query members')
        output[i]=v2.set_features(games[local])
    return output


def prepare(part):
    meta=np.load(parent.ART/f'{part}_meta_v5.npz')
    ids=np.unique(meta['indices'][meta['indices']>=0])
    games=se.matrix(ids)
    output=pool(games,meta['indices'],ids)
    active=json.loads((parent.ART/'teacher_protocol_frozen_v5.json').read_text(encoding='utf-8'))
    old_games=parent.teacher.feature_matrix(ids,active['samples'],active['strong_visits'])
    GAME_DATA[part]=(np.concatenate((games,old_games),1),meta['indices'],ids)
    np.save(ART/f'{part}_X_se_v6.npy',output)
    old=np.load(parent.ART/f'{part}_X_teacher_v5.npy')
    if not np.array_equal(old[:,0],output[:,0]):raise ValueError('Parent query order mismatch')
    return np.concatenate((output,old[:,1:]),1),meta


def prior_calibration():
    selection=json.loads((parent.ART/'selection_v5.json').read_text(encoding='utf-8'))
    p=(1-selection['teacher_weight'])*parent.prior_calibration()
    p+=selection['teacher_weight']*np.mean([np.load(parent.ART/f'{name}_cal_probability_v5.npy')
        for name in selection['models']],axis=0)
    p=v2.temperature(p,selection['temperature'])
    y=np.load(parent.ART/'calibration_meta_v5.npz')['y']
    if abs(v1.competition_score(y,v1.utility_decision(p))-selection['score'])>1e-8:
        raise ValueError('Parent calibration reconstruction differs')
    return p


def parent_boundary():
    paths=[parent.ART/'test_probability_v5.npz',parent.ART/'validation_final_probability_v5.npy',
        parent.ART/'selection_v5.json',h.HERE/'delivery_manifest_v5.json']
    return [{'file':str(p),'sha256':h.normalizer.sha256(p)} for p in paths]


def parameters(config,iterations=None):
    value={key:config[key] for key in ['depth','iterations','learning_rate','l2_leaf_reg']}
    if iterations is not None:value['iterations']=iterations
    value.update(loss_function='RMSE' if config.get('regression') else 'MultiClass',task_type='GPU',devices='0',
        gpu_ram_part=.65,thread_count=6,random_seed=20261109+6,border_count=64,allow_writing_files=False,verbose=400)
    if not config.get('regression'):value['auto_class_weights']='Balanced'
    return value


def columns(config):
    return np.arange(len(SE_NAMES) if config['group']=='se' else len(NAMES))


def model_type(config):
    return CatBoostRegressor if config.get('regression') else CatBoostClassifier


def predict_one(model,config,x):
    x=x[:,config['columns']]
    return parent.ordinal_probability(model.predict(x),config['sigma']) if config.get('regression') else model.predict_proba(x,thread_count=6)


def develop():
    train,tm=prepare('train');cal,cm=prepare('calibration')
    records=[];probabilities={}
    for config in CONFIGS:
        selected=columns(config);names=[NAMES[i] for i in selected]
        print('V6 DEVELOP',config,'features',len(names),flush=True)
        model=model_type(config)(**parameters(config))
        model.fit(Pool(train[:,selected],tm['y'],feature_names=names),
            eval_set=Pool(cal[:,selected],cm['y'],feature_names=names),early_stopping_rounds=140)
        model.save_model(str(ART/f"{config['name']}_development_v6.cbm"))
        record={**config,'columns':selected.tolist(),'selected_iterations':int(model.tree_count_)}
        if config.get('regression'):
            values=model.predict(cal[:,selected])
            record['sigma']=max([.5,.75,1.,1.25,1.5],key=lambda s:v1.competition_score(cm['y'],
                v1.utility_decision(parent.ordinal_probability(values,s))))
        else:
            if model.classes_.tolist()!=list(range(10)):raise ValueError('Classifier rank order mismatch')
        p=predict_one(model,record,cal);probabilities[config['name']]=p
        np.save(ART/f"{config['name']}_cal_probability_v6.npy",p)
        record['calibration']=v2.scores(p,cm['y'],cm['indices'],cm['players'])
        important=np.argsort(model.feature_importances_)[-20:][::-1]
        record['top_features']=[{'feature':names[i],'importance':float(model.feature_importances_[i])} for i in important]
        records.append(record);print('V6 CALIBRATION',config['name'],record['calibration']['competition_score'],flush=True)
    game_records,game_probabilities=game.develop(GAME_DATA['train'],GAME_DATA['calibration'],cm,parameters)
    records.extend(game_records);probabilities.update(game_probabilities)
    prior=prior_calibration()
    combinations=[[item['name']] for item in records]+[['se_depth4','se_depth6'],
        ['combined_depth4','combined_depth6'],['combined_depth4','combined_depth6','ordinal_depth4'],
        ['se_depth6','combined_depth6'],['se_depth4','se_depth6','combined_depth4','combined_depth6'],
        ['game_arithmetic','game_geometric'],['combined_depth6','game_geometric'],
        ['combined_depth4','combined_depth6','game_geometric']]
    grid=[]
    for names in combinations:
        p=np.mean([probabilities[name] for name in names],axis=0)
        for weight in [.0,.25,.5,.75,1.]:
            for temperature in [.8,1.,1.25]:
                combined=v2.temperature((1-weight)*prior+weight*p,temperature)
                grid.append({'models':names,'new_weight':weight,'temperature':temperature,
                    'score':v1.competition_score(cm['y'],v1.utility_decision(combined))})
    selected=max(grid,key=lambda item:item['score'])
    report={'version':__version__,'selection':selected,'candidates':records,'calibration_grid':grid,
        'parent_calibration':v2.scores(prior,cm['y'],cm['indices'],cm['players']),
        'protocol':se.protocol(),'source_sha256':h.normalizer.sha256(__file__),'parent_boundary':parent_boundary(),
        'game_source_sha256':h.normalizer.sha256(game.__file__),
        'selection_protocol':'All choices use calibration players; save before validation extraction/evaluation. Validation has been reused for previous development versions, not a new blind holdout.'}
    h.normalizer.write_json(ART/'selection_frozen_v6.json',report)
    print('V6 FROZEN SELECTION',selected,flush=True)
    return report


def predicted(features,report,full=False,game_data=None):
    if se.protocol()!=report['protocol']:raise ValueError('SE input/model/summary protocol changed since selection')
    if h.normalizer.sha256(__file__)!=report['source_sha256']:raise ValueError('Training/inference source changed since selection')
    if parent_boundary()!=report['parent_boundary']:raise ValueError('Frozen parent probability/selection changed')
    if h.normalizer.sha256(game.__file__)!=report['game_source_sha256']:raise ValueError('Game inference source changed')
    result=[]
    for name in report['selection']['models']:
        config=next(c for c in report['candidates'] if c['name']==name)
        model=model_type(config)()
        stem=config.get('file_stem',name)
        model.load_model(str(ART/f"{stem}_{'final' if full else 'development'}_v6.cbm"))
        if config['group']=='game':
            if game_data is None:raise ValueError('Selected game model needs its per-game features')
            result.append(game.predict(model,game_data,config['aggregation']))
        else:result.append(predict_one(model,config,features))
    return np.mean(result,axis=0)


def fuse(prior,new,selection):
    return v2.temperature((1-selection['new_weight'])*prior+selection['new_weight']*new,selection['temperature'])


def evaluate():
    report=json.loads((ART/'selection_frozen_v6.json').read_text(encoding='utf-8'))
    x,meta=prepare('validation');new=predicted(x,report,game_data=GAME_DATA['validation'])
    prior=np.load(parent.ART/'validation_final_probability_v5.npy')
    p=fuse(prior,new,report['selection'])
    for name,value in [('previous_same_queries',prior),('se_only_same_queries',new),('combined_same_queries',p)]:
        report[name]=v2.scores(value,meta['y'],meta['indices'],meta['players'])
    np.save(ART/'validation_final_probability_v6.npy',p)
    h.normalizer.write_json(ART/'development_report_v6.json',report)
    print('V6 PAIRED VALIDATION',report['previous_same_queries'],report['combined_same_queries'],flush=True)
    return report


def fit_full():
    report=json.loads((ART/'development_report_v6.json').read_text(encoding='utf-8'))
    if report['selection']['new_weight']<=0:raise RuntimeError('Calibration did not select the new model')
    if report['combined_same_queries']['competition_score']<=report['previous_same_queries']['competition_score']:
        raise RuntimeError('No paired local improvement; do not recommend this candidate')
    arrays=[];labels=[]
    for part in ['train','calibration','validation']:
        x=np.load(ART/f'{part}_X_se_v6.npy');old=np.load(parent.ART/f'{part}_X_teacher_v5.npy')
        arrays.append(np.concatenate((x,old[:,1:]),1));labels.append(np.load(parent.ART/f'{part}_meta_v5.npz')['y'])
    x=np.concatenate(arrays);y=np.concatenate(labels)
    game_count=0;game_done=False
    for name in report['selection']['models']:
        config=next(c for c in report['candidates'] if c['name']==name)
        if config['group']=='game':
            if not game_done:
                for part in ['train','calibration','validation']:
                    if part not in GAME_DATA:prepare(part)
                game_count=game.final(config,[GAME_DATA[p] for p in ['train','calibration','validation']],parameters)
                game_done=True
            continue
        selected=config['columns'];model=model_type(config)(**parameters(config,config['selected_iterations']))
        print('V6 FULL FIT',name,len(y),'queries',flush=True)
        model.fit(Pool(x[:,selected],y,feature_names=[NAMES[i] for i in selected]))
        model.save_model(str(ART/f'{name}_final_v6.cbm'))
    h.normalizer.write_json(ART/'full_fit_report_v6.json',{'version':__version__,'queries':len(y),
        'models':report['selection']['models'],'external_networks_finetuned':False,
        'source_games':len(h.source.required_ids(['train','calibration','validation'])),
        'per_game_full_fit_games':game_count,
        'note':'Frozen published networks, locally supervised CatBoost heads. Final refit uses all extracted labeled development games, not all one million source games.'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['develop','evaluate','full'],default='develop')
    args=parser.parse_args();{'develop':develop,'evaluate':evaluate,'full':fit_full}[args.mode]()
