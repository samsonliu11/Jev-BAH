"""JSON-only regularized estimators and nested out-of-fold calibration. No pickle."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from ..common import digest,checksum
from pathlib import Path
from ..voc.calibrator import brier,ece,reliability
from .protocol import FEATURES

SEED=20261124
MODELS=('LOGISTIC','CALIBRATED_LOGISTIC','RIDGE')

def fit_base(X,y,kind='LOGISTIC'):
    X=np.asarray(X,float);y=np.asarray(y,float)
    mean=X.mean(0);sd=X.std(0);sd[sd<1e-12]=1
    b={'kind':kind,'mean':mean.tolist(),'sd':sd.tolist()}
    if len(np.unique(y))<2:return {**b,'constant':float((y.sum()+1)/(len(y)+2))}
    z=(X-mean)/sd
    model=(Ridge(alpha=10.) if kind=='RIDGE' else LogisticRegression(C=1.,max_iter=1000,random_state=SEED)).fit(z,y)
    return {**b,'coef':np.asarray(model.coef_).reshape(-1).tolist(),'intercept':float(np.asarray(model.intercept_).reshape(-1)[0])}

def predict(b,X):
    X=np.asarray(X,float)
    if 'base' in b:
        p=np.clip(predict(b['base'],X),1e-8,1-1e-8)
        return predict(b['platt'],np.log(p/(1-p)).reshape(-1,1))
    if 'constant' in b:return np.full(len(X),b['constant'])
    z=(X-np.asarray(b['mean']))/np.asarray(b['sd'])
    raw=z@np.asarray(b['coef'])+b['intercept']
    return np.clip(raw,0,1) if b['kind']=='RIDGE' else expit(raw)

def fit_model(X,y,kind):
    if kind!='CALIBRATED_LOGISTIC':return fit_base(X,y,kind)
    X=np.asarray(X);y=np.asarray(y);inner=np.zeros(len(y))
    for tr,va in KFold(5,shuffle=True,random_state=SEED+1).split(X):
        inner[va]=predict(fit_base(X[tr],y[tr]),X[va])
    p=np.clip(inner,1e-8,1-1e-8)
    return {'kind':kind,'base':fit_base(X,y),'platt':fit_base(np.log(p/(1-p)).reshape(-1,1),y)}

def diagnostics(p,y):
    return {'brier':brier(p,y),'ece_10_equal_width':ece(p,y),'roc_auc':float(roc_auc_score(y,p)) if len(set(y))>1 else None,'reliability':reliability(p,y)}

def features_matrix(rows):
    if any(tuple(r['features'])!=FEATURES and set(r['features'])!=set(FEATURES) for r in rows):raise ValueError('FEATURE_SCHEMA_MISMATCH')
    X=np.asarray([[r['features'][f] for f in FEATURES] for r in rows],float)
    if not np.isfinite(X).all():raise ValueError('UNRELIABLE_FEATURES')
    return X

def fit_calibration(rows,protocol,receipt,*,fake=False):
    if protocol['round_id']!='CALIBRATION_600' or len(rows)!=600:raise ValueError('CALIBRATION_SPLIT_REQUIRED')
    if {r['task_id'] for r in rows}!=set(protocol['task_ids']) or len({r['task_id'] for r in rows})!=600:raise ValueError('CALIBRATION_DUPLICATE_TASK')
    if not receipt.get('reconciled') or receipt.get('unknown_usd')!='0':raise ValueError('CALIBRATION_UNRECONCILED')
    if receipt.get('fake_provider') is not fake:raise ValueError('CALIBRATION_PROVENANCE_MISMATCH')
    if not fake and receipt.get('verified_execution') is not True:raise ValueError('CALIBRATION_NOT_VERIFIED_EXECUTION')
    X=features_matrix(rows);ys={a:np.array([r[a+'_correct'] for r in rows],int) for a in ('rag','jev')}
    if any(not set(y)<=set((0,1)) for y in ys.values()):raise ValueError('INVALID_CALIBRATION_OUTCOMES')
    costs=np.array([float(r['jev_usd']) for r in rows]);lat=np.array([r['jev_seconds'] for r in rows])
    outputs={};fitted={};folds=list(KFold(5,shuffle=True,random_state=SEED).split(X))
    for kind in MODELS:
        out={a:np.zeros(600) for a in ys};fold=np.zeros(600,dtype=int)
        for index,(tr,va) in enumerate(folds):
            for a,y in ys.items():out[a][va]=predict(fit_model(X[tr],y[tr],kind),X[va])
            fold[va]=index
        gain=out['jev']-out['rag'];actual=ys['jev']-ys['rag']
        outputs[kind]={'out_of_fold':{a:p.tolist() for a,p in out.items()},'fold':fold.tolist(),
                       'diagnostics':{a:diagnostics(out[a],y) for a,y in ys.items()},'gain_mse':float(np.mean((gain-actual)**2))}
        fitted[kind]={a:fit_model(X,y,kind) for a,y in ys.items()}
    rng=np.random.default_rng(SEED);bootstrap=[]
    for _ in range(protocol['bootstrap_refits']):
        ix=rng.integers(0,600,600)
        bootstrap.append({a:fit_model(X[ix],y[ix],protocol['primary_model']) for a,y in ys.items()})
    #gain uncertainty assessed out-of-fold, never against a model that saw the held-out outcome
    lower=np.zeros(600);upper=np.zeros(600)
    for k,(tr,va) in enumerate(folds):
        draws=[];r=np.random.default_rng(SEED+k)
        for _ in range(protocol['bootstrap_refits']):
            ix=r.choice(tr,len(tr),replace=True)
            pair={a:fit_base(X[ix],y[ix]) for a,y in ys.items()}
            draws.append(predict(pair['jev'],X[va])-predict(pair['rag'],X[va]))
        lower[va],upper[va]=np.quantile(draws,[.1,.9],axis=0)
    learning=[]
    for size in (150,300,450,600):
        chosen=np.random.default_rng(SEED).permutation(600)[:size];pred=np.zeros(size)
        for tr,va in KFold(5,shuffle=True,random_state=SEED).split(chosen):
            pred[va]=predict(fit_model(X[chosen[tr]],ys['jev'][chosen[tr]],protocol['primary_model']),X[chosen[va]])
        learning.append({'n':size,**diagnostics(pred,ys['jev'][chosen])})
    model={'schema':'jev-independent-voc-model-1','status':'TESTED_WITH_FAKE_PROVIDER' if fake else 'CALIBRATED',
           'round_id':'CALIBRATION_600','feature_names':list(FEATURES),'task_ids':sorted(r['task_id'] for r in rows),
           'task_sha256':protocol['task_sha256'],'protocol_sha256':protocol['protocol_sha256'],'receipt_sha256':digest(receipt),
           'records_sha256':digest(rows),'primary_model':protocol['primary_model'],'models':fitted,'bootstrap_models':bootstrap,
           'expected_cost_usd':float(costs.mean()),'expected_latency_seconds':float(lat.mean()),'oof':outputs,
           'prediction_uncertainty':{'oof_gain_p10':lower.tolist(),'oof_gain_p90':upper.tolist(),'interpretation':'bootstrap sensitivity interval, not guaranteed coverage'},
           'learning_curve':learning,'feature_scaling':'training fold only','training_scope':'CALIBRATION_600 only; FINAL Gold excluded',
           'feature_source_sha256':checksum(Path(__file__).parents[1]/'voc/features.py'),
           'controller_source_sha256':checksum(Path(__file__).with_name('evaluation.py')),
           'independent_validation':'NOT_YET_EXECUTED','seed':SEED}
    return {**model,'model_sha256':digest(model)}

def validate_model(model,*,allow_fake=False):
    allowed={'CALIBRATED'}|({'TESTED_WITH_FAKE_PROVIDER'} if allow_fake else set())
    if (model.get('status') not in allowed or model.get('feature_names')!=list(FEATURES)
        or model.get('feature_source_sha256')!=checksum(Path(__file__).parents[1]/'voc/features.py')
        or model.get('controller_source_sha256')!=checksum(Path(__file__).with_name('evaluation.py'))
        or model.get('round_id')!='CALIBRATION_600' or model.get('model_sha256')!=digest({k:v for k,v in model.items() if k!='model_sha256'})):
        raise ValueError('CALIBRATED_MODEL_REQUIRED_OR_CHANGED')

def estimates(model,rows,*,allow_fake=False):
    validate_model(model,allow_fake=allow_fake);X=features_matrix(rows);base=model['models'][model['primary_model']]
    rag,jev=predict(base['rag'],X),predict(base['jev'],X)
    boot=np.array([predict(b['jev'],X)-predict(b['rag'],X) for b in model['bootstrap_models']])
    return {'p_rag':rag,'p_jev':jev,'gain':jev-rag,'gain_lower':np.quantile(boot,.1,axis=0)}
