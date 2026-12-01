"""Exploratory five-expert soft MoE on aligned OOF predictions; no submission."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,softmax
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/next_cycle/pairwise_rank_audit'))
import loader
NAMES=['anchor','cnn_pure','gen_tree_blend','tabpfn_100k','tabpack']
CHANNELS=['ATM','Contactless','In-App','Online','POS']


def mixture(X,experts,param):
    k=experts.shape[1];q=np.asarray(param)
    if q.size==k:X=X[:,:1]
    if q.size!=k*X.shape[1] or len(X)!=len(experts):raise ValueError('invalid router shape')
    w=softmax(X@q.reshape(k,-1).T,axis=1)
    return .9*experts[:,0]+.1*np.sum(w*experts,axis=1),w


def loss_grad(param,X,experts,pos,neg):
    k=experts.shape[1];global_only=len(param)==k
    if global_only:X=X[:,:1]
    score,w=mixture(X,experts,param)
    margin=(score[pos]-score[neg])/.05
    regularization=np.full((k,X.shape[1]),.001);regularization[:,0]=.00001
    coeff=param.reshape(k,-1)
    loss=np.logaddexp(0,-margin).mean()+.5*np.sum(regularization*coeff**2)
    dl=-expit(-margin)/.05
    row_factor=np.bincount(pos,weights=dl,minlength=len(X))-np.bincount(neg,weights=dl,minlength=len(X))
    mean=np.sum(w*experts,axis=1)
    grad=(.1*(row_factor[:,None]*w*(experts-mean[:,None])).T@X)/len(pos)+regularization*coeff
    return float(loss),grad.ravel()


def rank(x):
    x=np.asarray(x,dtype=float)
    if len(x)<2 or not np.isfinite(x).all():raise ValueError('invalid scores')
    return (rankdata(x)-1)/(len(x)-1)


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    frame=pd.read_csv(ROOT/'data/train.csv',usecols=['id','is_fraud','amount_usd','time_of_day_hour','channel'])
    yy,ids,folds=loader.load_meta()
    if not frame.id.is_unique or not np.array_equal(frame.id,ids) or not np.array_equal(frame.is_fraud,yy):raise ValueError('input alignment')
    for name,expected in [('predictions.npz','529c254c1de9c2092155ae65a4f0d556fcbd0f0c318ede59d533f7a82514a9e7'),('gen_predictions.npz','a62d2f2d994706d7758e3baf4ef9b321d2d79e8cd3d9c9e394f216e35b5a0fad')]:
        if sha(ROOT/'experiments/next_cycle/cnn_screen45/artifacts'/name)!=expected:raise ValueError('artifact hash mismatch')
    cans=loader.load_candidates(yy,ids,folds);comps=loader.load_components();rng=np.random.default_rng(20261119);views=[]
    for f,(_,idx) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(ids,yy)):
        c=comps[f];y=yy[idx]
        if not np.array_equal(c['ids'],ids[idx]) or not np.array_equal(c['y'],y):raise ValueError('fold mismatch')
        bank,tree=rank(c['bank']),rank(c['tree']);anchor=rank(.55*bank+.45*tree)
        E=np.column_stack([anchor]+[rank(cans[n]['oof'][idx]) for n in NAMES[1:]])
        ch=frame.channel.to_numpy()[idx];hour=frame.time_of_day_hour.to_numpy()[idx];amount=frame.amount_usd.to_numpy()[idx];diff=tree-bank
        if set(ch)!=set(CHANNELS):raise ValueError('channel schema mismatch')
        X=np.column_stack([np.ones(len(idx)),np.clip(np.log1p(amount)/5-1,-1,1),np.sin(hour*np.pi/12),np.cos(hour*np.pi/12),*[np.asarray(ch==v,dtype=float) for v in CHANNELS],np.clip(2*diff,-1,1),np.clip(2*np.abs(diff),0,1),anchor])
        pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
        views.append({'idx':idx,'ids':ids[idx],'y':y,'X':X,'E':E,'ch':ch,'hour':hour,'pos':rng.choice(pos,50000),'neg':rng.choice(neg,50000)})
    records=[]; parameters=[];out=Path(__file__).with_name('results');out.mkdir(exist_ok=True)
    for held in range(5):
        v=[q for i,q in enumerate(views) if i!=held];offsets=np.r_[0,np.cumsum([len(q['y']) for q in v])[:-1]]
        pos=np.concatenate([q['pos']+o for q,o in zip(v,offsets)]);neg=np.concatenate([q['neg']+o for q,o in zip(v,offsets)])
        X=np.concatenate([q['X'] for q in v]);E=np.concatenate([q['E'] for q in v])
        subset,inverse=np.unique(np.r_[pos,neg],return_inverse=True);n=len(pos);pos,neg=inverse[:n],inverse[n:];X=X[subset];E=E[subset]
        k=E.shape[1];d=X.shape[1]
        globalfit=minimize(loss_grad,np.zeros(k),args=(X,E,pos,neg),jac=True,method='L-BFGS-B',options={'maxiter':100,'gtol':1e-7,'ftol':1e-10})
        start=np.zeros((k,d));start[:,0]=globalfit.x
        fit=minimize(loss_grad,start.ravel(),args=(X,E,pos,neg),jac=True,method='L-BFGS-B',options={'maxiter':100,'gtol':1e-7,'ftol':1e-10})
        if not fit.success or not globalfit.success:raise RuntimeError(f'optimizer failed: {fit.message}; {globalfit.message}')
        q=views[held];moe,w=mixture(q['X'],q['E'],fit.x);glob,gw=mixture(q['X'],q['E'],globalfit.x);equal,_=mixture(q['X'],q['E'],np.zeros(k));y=q['y'];auc=lambda a:float(roc_auc_score(y,a));base=auc(q['E'][:,0]);A=auc(moe);G=auc(glob)
        rec={'fold':held,'b45':base,'moe_auc':A,'global_auc':G,'equal_auc':auc(equal),'moe_minus_b45':A-base,'moe_minus_global':A-G,'router_iterations':int(fit.nit),'global_iterations':int(globalfit.nit),'weight_mean':dict(zip(NAMES,w.mean(axis=0).tolist())),'global_weight':dict(zip(NAMES,gw[0].tolist())),'by_channel':{c:dict(zip(NAMES,w[q['ch']==c].mean(axis=0).tolist())) for c in CHANNELS}}
        records.append(rec);parameters.append({'fold':held,'router':fit.x.tolist(),'global':globalfit.x.tolist()})
        np.savez_compressed(out/f'fold{held}.npz',ids=q['ids'],y=y,anchor=q['E'][:,0],moe=moe,global_control=glob,weights=w)
        (out/'metrics.partial.json').write_text(json.dumps(records,indent=2)+'\n')
        print('FOLD',json.dumps(rec),flush=True)
    (out/'metrics.json').write_text(json.dumps(records,indent=2)+'\n');(out/'parameters.json').write_text(json.dumps(parameters,indent=2)+'\n')
    print('MEAN',json.dumps({'b45':np.mean([x['b45'] for x in records]),'moe':np.mean([x['moe_auc'] for x in records]),'global':np.mean([x['global_auc'] for x in records]),'delta_b45':np.mean([x['moe_minus_b45'] for x in records]),'delta_global':np.mean([x['moe_minus_global'] for x in records])}),flush=True)

if __name__=='__main__':main()
