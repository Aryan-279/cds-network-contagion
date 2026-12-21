"""Check grouped nested model selection and held-out scores with fresh QR fits."""
from pathlib import Path
import pandas as pd,numpy as np
from numpy.linalg import qr, solve
if not __debug__: raise RuntimeError('Run with assertions enabled.')
root=Path(__file__).resolve().parents[1]
v=pd.read_csv(root/'main_run/main_dataset.csv',float_precision='round_trip')
c=pd.read_csv(root/'analysis/RISE_11_6/controls/data/controls.csv',float_precision='round_trip').query("shock=='original'")
v=v.merge(c[['system_id','fold','primary_default_rate','system_car']],on='system_id',validate='m:1')
sd=pd.read_csv(root/'analysis/RISE_11_6/results/selection.csv').set_index(['topology','outcome','model','fold'])
fs=pd.read_csv(root/'analysis/RISE_11_6/results/fold_scores.csv').set_index(['topology','outcome','model','family','fold'])
pairs=['contagious_default_rate','unpaid_deposits_bn','normalised_unpaid_deposits']
family=['linear','quadratic','cubic','spline']
mult=[100,1000,1e6];top=[100,np.inf,1e6]
n=0;nc=0;outside=[];maxmae=0;maxr=0;maxsel=0
for t,sub in v.groupby('topology'):
 fold=sub.fold.to_numpy()
 assert (fold==sub.system_id%5).all()
 assert (sub.groupby('fold').system_id.nunique()==20).all()
 Y=sub[pairs].to_numpy()*mult
 for metric in ['hhi','gini']:
  x=sub[metric].to_numpy()
  c0=sub[['primary_default_rate','system_car']].to_numpy()
  for control in (False,True):
   tag=('controls_' if control else '')+metric
   def calc(tr,te):
    assert set(sub.system_id[tr]).isdisjoint(sub.system_id[te])
    u=(x-min(x[tr]))/np.ptp(x[tr])
    base=np.column_stack([np.ones(len(x)),*((c0.T) if control else []),u,u**2,u**3,*[np.maximum(0,u-b)**3 for b in np.quantile(u[tr],[.25,.50,.75])]])
    fits=[]
    for j in (1,2,3,6):
     mat=base[:,:1+2*control+j]
     q,r=qr(mat[tr])
     fits.append(np.minimum(top,np.maximum(0,mat[te]@solve(r,q.T@Y[tr]))))
    return np.array(fits)
   for i in range(5):
    tr=fold!=i;te=~tr
    test=calc(tr,te)
    vals=np.mean([np.mean(np.abs(calc(tr & (fold!=k),fold==k)-Y[fold==k]),axis=1) for k in range(5) if k!=i],axis=0)
    ok=vals<=vals.min(0)+0.01*Y[tr].mean(0)
    assert np.all(ok[0])
    outside.append((((x[te]<min(x[tr]))|(x[te]>max(x[tr]))).sum(),t,metric,i))
    for j,y in enumerate(pairs):
     k=sd.loc[t,y,tag,i]
     assert k.selected=='linear'
     maxsel=max(maxsel,max(abs(vals[:,j]-k[family].to_numpy())))
     assert abs(Y[tr,j].mean()*.01-k.tolerance)<1e-11
     n+=1
     for a,mode in enumerate(family):
      row=fs.loc[t,y,tag,mode,i]
      maxmae=max(maxmae,abs(row.mae-abs(test[a,:,j]-Y[te,j]).mean()))
      r2=1-np.mean((test[a,:,j]-Y[te,j])**2)/np.var(Y[te,j])
      maxr=max(maxr,abs(r2-row.r2))
      if not control and t=='random' and j==0 and a==0:assert r2<0
      nc+=1
print('Verified selections, fold fits, max errors (MAE inner, MAE outer, R²)',n,nc,maxsel,maxmae,maxr)
assert n==120 and nc==480 and max(maxsel,maxmae,maxr)<1e-8
print('Out-of-training-range count for each concentration, pooled over test folds')
print(pd.DataFrame(outside,columns=['n','t','x','i']).drop_duplicates().groupby(['t','x']).n.sum())
print('Capped test predictions', fs.reset_index().query("family=='nested'").groupby(['topology','outcome','model']).clipped.sum().to_dict())
