"""Create five-router MoE test predictions; does not submit."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from moe import ROOT,NAMES,CHANNELS,mixture,rank,sha

HERE=Path(__file__).resolve().parent


def feature_matrix(amount,hour,channel,bank,tree,anchor):
 if not set(np.unique(channel)).issubset(CHANNELS):raise ValueError('unexpected channel')
 diff=tree-bank
 return np.column_stack([np.ones(len(bank)),np.clip(np.log1p(amount)/5-1,-1,1),np.sin(hour*np.pi/12),np.cos(hour*np.pi/12),*[np.asarray(channel==v,dtype=float) for v in CHANNELS],np.clip(2*diff,-1,1),np.clip(2*np.abs(diff),0,1),anchor])


def predict_ensemble(X,E,parameters):
 if len(parameters)!=5:raise ValueError('exactly five router fits required')
 if E.shape!=(len(X),5) or X.shape[1]!=12 or not np.isfinite(X).all() or not np.isfinite(E).all():raise ValueError('invalid MoE input')
 outputs=[mixture(X,E,np.asarray(p,dtype=float)) for p in parameters]
 return np.mean([x[0] for x in outputs],axis=0),np.mean([x[1] for x in outputs],axis=0)


def main():
 data=pd.read_csv(ROOT/'data/test.csv',usecols=['id','channel','amount_usd','time_of_day_hour']);sample=pd.read_csv(ROOT/'data/sample_submission.csv');ids=data.id.to_numpy();n=len(ids)
 if not data.id.is_unique or not np.array_equal(ids,sample.id):raise ValueError('test/sample ids')
 prior=json.loads((ROOT/'experiments/next_cycle/simple_tree45_submission/manifest.json').read_text());inputs=prior['inputs']
 paths=[Path(inputs['masaya_test']['path']),Path(inputs['megayak_test']['path'])]+[Path(x['path']) for x in inputs['tree_test_folds']]
 expected=[inputs['masaya_test']['sha256'],inputs['megayak_test']['sha256']]+[x['sha256'] for x in inputs['tree_test_folds']]
 if len(paths)!=7 or any(sha(p)!=h for p,h in zip(paths,expected)):raise ValueError('incumbent source hash mismatch')
 a=[np.asarray(np.load(p,allow_pickle=False),dtype=float) for p in paths]
 if any(x.shape!=(n,) or not np.isfinite(x).all() for x in a):raise ValueError('bad baseline input')
 rplus=lambda x:rankdata(x)/(len(x)+1)
 rawbank=.5*rplus(expit(a[0]))+.5*rplus(a[1]);tm=np.mean(np.stack(a[2:]),axis=0)
 incumbent=pd.read_csv(ROOT/'experiments/next_cycle/simple_tree45_submission/submission_simple_tree45.csv');assert np.array_equal(incumbent.id,ids)
 np.testing.assert_allclose(.55*rplus(rawbank)+.45*rplus(tm),incumbent.is_fraud.to_numpy(),rtol=0,atol=1e-15)
 bank,tree=rank(rawbank),rank(tm);anchor=rank(.55*bank+.45*tree)
 expected_hash={'predictions.npz':'529c254c1de9c2092155ae65a4f0d556fcbd0f0c318ede59d533f7a82514a9e7','gen_predictions.npz':'a62d2f2d994706d7758e3baf4ef9b321d2d79e8cd3d9c9e394f216e35b5a0fad'}
 vectors=[];paths_other=[]
 for name in ('predictions.npz','gen_predictions.npz'):
  path=ROOT/'experiments/next_cycle/cnn_screen45/artifacts'/name
  if sha(path)!=expected_hash[name]:raise ValueError('CNN/GEN hash')
  with np.load(path,allow_pickle=False) as z:
   if not np.array_equal(z['ids_test'],ids):raise ValueError('CNN/GEN id mismatch')
   vectors.append(rank(z['test']))
  paths_other.append(path)
 for name in ('tabpfn/pair_test_tabpfn_100k.csv','tabpack/test_tabpack.csv'):
  path=ROOT/'experiments/next_cycle/bank_screen/downloads'/name;f=pd.read_csv(path)
  if not f.id.is_unique or len(f)!=n:raise ValueError('invalid prediction IDs')
  f=f.set_index('id').reindex(ids)
  if f.is_fraud.isna().any():raise ValueError('missing prediction IDs')
  vectors.append(rank(f.is_fraud.to_numpy()));paths_other.append(path)
 E=np.column_stack([anchor]+vectors)
 X=feature_matrix(data.amount_usd.to_numpy(),data.time_of_day_hour.to_numpy(),data.channel.to_numpy(),bank,tree,anchor)
 params=json.loads((HERE/'results/parameters.json').read_text())
 if sorted(x['fold'] for x in params)!=list(range(5)):raise ValueError('missing router fold')
 score,w=predict_ensemble(X,E,[x['router'] for x in sorted(params,key=lambda x:x['fold'])])
 if not np.isfinite(score).all() or (score<0).any() or (score>1).any():raise ValueError('invalid predictions')
 out=HERE/'results/submission_moe_five_router.csv';pd.DataFrame({'id':ids,'is_fraud':score}).to_csv(out,index=False,float_format='%.17g')
 check=pd.read_csv(out,float_precision='round_trip')
 if not np.array_equal(check.id,ids) or not np.array_equal(check.is_fraud,score):raise ValueError('CSV roundtrip')
 meta={'file':str(out),'sha256':sha(out),'rows':n,'router_fits':5,'tree_fold_members':5,'routed_experts':NAMES,'test_recipe':'0.9 rank(B45) + 0.1 sum(mean five router weights * ranked expert)','router_train':'4 of 5 precomputed OOF folds per router; not independent meta-validation','weights_mean':dict(zip(NAMES,w.mean(axis=0).tolist())),'source_sha256':{str(p):sha(p) for p in paths+paths_other},'router_sha256':sha(HERE/'results/parameters.json'),'test_sha256':sha(ROOT/'data/test.csv'),'risk':'CNN and GEN dataset license unknown; TabPFN artifact lineage unverified; predictions public, competition usage rights not established'}
 (HERE/'results/submission_manifest.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))

if __name__=='__main__':main()
