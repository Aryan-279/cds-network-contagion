"""Reproduce Task 9 from original Task 8 CSV. Independent Python port of executed JS analysis.
Usage: python analysis/baseline/reproduce.py main_run/main_dataset.csv --out analysis/replay/baseline
"""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

if not __debug__: raise RuntimeError('Run with assertions enabled.')
P=argparse.ArgumentParser(); P.add_argument('csv'); P.add_argument('--out',default='reproduced'); args=P.parse_args()
out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
raw=Path(args.csv).read_bytes(); sha=hashlib.sha256(raw).hexdigest(); git=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
assert sha=='9f557378cc0187348cc877e0eb39199d419305c4506155ed26f903682d8845a6', 'Input does not match archived Task 8 SHA256'
d=pd.read_csv(args.csv); assert len(d)==21000 and d.case_id.is_unique and d.allocation_hash.is_unique
assert d.iloc[:,:39].notna().all().all() and d.iloc[:,39:].isna().all().all()
assert (d.primary_defaults+d.contagious_defaults==d.final_defaults).all() and (100-d.primary_defaults==d.initially_solvent_banks).all()
assert np.allclose(d.contagious_default_rate,d.contagious_defaults/d.initially_solvent_banks,atol=1e-12,rtol=0)
assert np.allclose(d.normalised_unpaid_deposits,d.unpaid_deposits_bn/d.initially_solvent_deposits_bn,atol=1e-12,rtol=0)
assert (d.fixed_point_residual<=1e-12).all() and (d.fallback==0).all()
assert (d.groupby('system_id').size()==210).all() and (d.groupby(['system_id','topology']).size()==105).all()
for _,a in d.groupby('system_id'):
    assert all(a[c].nunique()==1 for c in ['bank_hash','primary_defaults','initially_solvent_banks','initially_solvent_deposits_bn','bank_network_attempts'])
    assert a.total_cds_notional_bn.max()-a.total_cds_notional_bn.min()<1e-9
for _,a in d.groupby(['system_id','topology']):
    assert all(a[c].nunique()==1 for c in ['topology_hash','cds_edges','cds_contracts','cds_topology_attempts'])
for _,a in d.groupby(['system_id','topology','start_id']):
    base=a[a.direction=='initial']; assert len(base)==1 and len(a)==21
    for direction,sign in [('increase',1),('decrease',-1)]:
        b=a[a.direction==direction].sort_values('successful_transfers'); assert np.array_equal(b.successful_transfers,np.arange(2000,20001,2000))
        assert (np.diff(pd.concat([base,b])[['hhi','gini']].to_numpy(),axis=0)*sign>=-1e-12).all()
assert d.loc[d.successful_transfers==20000,'successful_transfers'].sum()==40000000
(out/'audit.json').write_text(json.dumps({'rows':len(d),'sha256':sha,'git_sha1':git,'python':platform.python_version()},indent=2))
M=['hhi','gini']; Y=['contagious_default_rate','unpaid_deposits_bn','normalised_unpaid_deposits']; T=['random','core_periphery']; fields=M+['primary_defaults','final_defaults','contagious_defaults']+Y
sets={'all':d,**{t:d[d.topology==t].copy() for t in T}}
def save(name,rows): pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
def stats(x): return dict(mean=x.mean(),sd=x.std(),min=x.min(),q25=x.quantile(.25),median=x.median(),q75=x.quantile(.75),max=x.max(),zeros=(x==0).sum())
def corr(a,x,y,method):
    if a[x].nunique()<2 or a[y].nunique()<2:return np.nan
    return (spearmanr if method=='spearman' else pearsonr)(a[x],a[y]).statistic
save('descriptive',[dict(topology=t,field=f,**stats(a[f])) for t,a in sets.items() for f in fields])
pooled=[]; within=[]; summary=[]
for t,a in sets.items():
    for x,y in [('hhi','gini')]+[(x,y) for x in M for y in Y]:
        for method in ['spearman','pearson']:
            pooled.append(dict(topology=t,x=x,y=y,method=method,r=corr(a,x,y,method)))
            v=pd.Series({g:corr(b,x,y,method) for g,b in a.groupby('system_id')})
            within.extend(dict(topology=t,x=x,y=y,method=method,system_id=g,r=r) for g,r in v.items())
            summary.append(dict(topology=t,x=x,y=y,method=method,defined=v.count(),median=v.median(),q25=v.quantile(.25),q75=v.quantile(.75),positive=(v>1e-10).sum(),negative=(v< -1e-10).sum()))
save('pooled_correlations',pooled);save('within_correlations',within);save('within_summary',summary)
d['fold']=d.system_id%5; save('folds',d[['system_id','fold']].drop_duplicates().sort_values('system_id'))
models=['linear','quadratic','cubic','spline']; perf=[]; foldperf=[]; selected=[]; preds=[]; curves=[]; comparisons=[]; residual=[]
def fit(tr,x,y,m):
    z=tr[x].to_numpy();lo=z.min();hi=z.max();scale=hi-lo
    if scale==0:raise ValueError('constant predictor')
    k=np.quantile((z-lo)/scale,[.25,.5,.75]) if m=='spline' else []
    def design(v):
        v=(np.asarray(v)-lo)/scale; degree={'linear':1,'quadratic':2,'cubic':3,'spline':3}[m]
        return np.column_stack([v**i for i in range(degree+1)]+[np.maximum(v-j,0)**3 for j in k])
    beta=np.linalg.lstsq(design(z),tr[y],rcond=None)[0]
    return lambda v:design(v)@beta

def clip(v,y):return np.clip(v,0,np.inf if y=='unpaid_deposits_bn' else 1)
def scores(y,p):
    e=p-y; return dict(mae=np.abs(e).mean(),r2=1-np.mean(e**2)/np.var(y),bias=e.mean(),rmse=np.sqrt(np.mean(e**2)))
def interval(a):
    a=np.asarray(a); m=a.mean(); se=a.std(ddof=1)/np.sqrt(len(a));return dict(mean=m,low=m-1.984*se,high=m+1.984*se,positive=(a>1e-12).sum(),negative=(a< -1e-12).sum())
for t in T:
    a=d[d.topology==t].reset_index(drop=True)
    for y in Y:
        errors={}
        for x in M:
            pr={m:np.zeros(len(a)) for m in models+['mean','median','nested']}; bad={m:0 for m in models};choices=[]
            for f in range(5):
                tr=a[a.fold!=f]; te=a[a.fold==f]; ind=te.index; inner=[]
                for m in models:
                    e=[]
                    for g in range(5):
                        if g==f:continue
                        it=tr[tr.fold!=g]; iv=tr[tr.fold==g]; e.append(np.mean(np.abs(clip(fit(it,x,y,m)(iv[x]),y)-iv[y])))
                    inner.append(np.mean(e))
                chosen=next(m for m,e in zip(models,inner) if e<=min(inner)+.01*tr[y].mean()); choices.append(chosen)
                selected.append(dict(topology=t,outcome=y,metric=x,fold=f,selected=chosen,**dict(zip(models,inner))))
                for m in models:
                    rawp=fit(tr,x,y,m)(te[x]);bad[m]+=int(((rawp<0)|((rawp>1)&(y!='unpaid_deposits_bn'))).sum());pr[m][ind]=clip(rawp,y)
                pr['mean'][ind]=tr[y].mean();pr['median'][ind]=tr[y].median();pr['nested'][ind]=pr[chosen][ind]
                for m,v in pr.items():foldperf.append(dict(topology=t,outcome=y,metric=x,model=m,fold=f,**scores(te[y].to_numpy(),v[ind])))
            for m,v in pr.items():perf.append(dict(topology=t,outcome=y,metric=x,model=m,invalid_raw=bad.get(m),**scores(a[y].to_numpy(),v)))
            e=pr['nested']-a[y].to_numpy(); errors[x]=pd.Series(np.abs(e)).groupby(a.system_id).mean()
            residual.append(dict(topology=t,outcome=y,metric=x,**{f'q{q}':v for q,v in zip([0,1,5,25,50,75,95,99,100],np.percentile(e,[0,1,5,25,50,75,95,99,100]))}))
            preds.append(pd.DataFrame(dict(case_id=a.case_id,system_id=a.system_id,fold=a.fold,topology=t,outcome=y,metric=x,actual=a[y],**pr)))
            m=sorted(choices,key=models.index)[2];grid=np.linspace(a[x].min(),a[x].max(),101);curves.extend(dict(topology=t,outcome=y,metric=x,model=m,x=v,prediction=p) for v,p in zip(grid,clip(fit(a,x,y,m)(grid),y)))
        comparisons.append(dict(topology=t,outcome=y,**interval(errors['hhi']-errors['gini'])))
save('regression',perf);save('fold_performance',foldperf);save('selection',selected);save('curves',curves);save('residual_quantiles',residual);save('metric_comparison',comparisons);pd.concat(preds).to_csv(out/'oof_predictions.csv.gz',index=False)
paired=[]; endpoint=[]; rankdiff=[]; between=[]; trajectories=[]; dominance=[]; bins=[]; matched=[]
for f in M+Y:
    p=d.groupby(['system_id','topology'])[f].mean().unstack();paired.append(dict(field=f,**interval(p.random-p.core_periphery)))
for t in T:
    a=sets[t]; ranks=a[M].rank(); delta=(ranks.hhi-ranks.gini).abs()/(len(a)-1)
    rankdiff.append(dict(topology=t,mean=delta.mean(),max=delta.max(),over_5pct=(delta>.05).sum(),over_10pct=(delta>.1).sum()))
    for y in Y:between.append(dict(topology=t,outcome=y,between_fraction=np.var(a.groupby('system_id')[y].mean())/np.var(a[y])))
    ends=a[a.successful_transfers==20000].pivot(index=['system_id','start_id'],columns='direction',values=M+Y+['dominant_seller_core']);
    for f in M+Y+['dominant_seller_core']:endpoint.append(dict(topology=t,field=f,**interval((ends[f]['increase']-ends[f]['decrease']).groupby(level=0).mean())))
    a=a.assign(step=np.where(a.direction=='decrease',-a.successful_transfers,a.successful_transfers)//2000)
    trajectories.extend(a.groupby('step')[M+Y+['dominant_seller_core']].mean().reset_index().assign(topology=t).to_dict('records'))
    for core,b in a.groupby('dominant_seller_core'):dominance.append(dict(topology=t,core=core,n=len(b),**b[M+Y].mean().to_dict()))
for x in M:
    lo=max(sets[t][x].min() for t in T);hi=min(sets[t][x].max() for t in T)
    for n in [5,10,20]:
        edges=np.linspace(lo,hi,n+1)
        for i,(l,h) in enumerate(zip(edges[:-1],edges[1:])):
            grp={}
            for t in T:
                a=sets[t];b=a[(a[x]>=l)&((a[x]<=h) if i==n-1 else (a[x]<h))];grp[t]=b.groupby('system_id')[Y].mean()
                for y in Y:bins.append(dict(metric=x,n_bins=n,bin=i,lo=l,hi=h,topology=t,outcome=y,n=len(b),systems=b.system_id.nunique(),paths=b[['system_id','start_id']].drop_duplicates().shape[0],mean=b[y].mean(),sd=b[y].std()))
            for y in Y:
                delta=(grp[T[0]][y]-grp[T[1]][y]).dropna();matched.append(dict(metric=x,n_bins=n,bin=i,lo=l,hi=h,outcome=y,systems=len(delta),difference=delta.mean()))
for name,v in [('paired_topology',paired),('endpoints',endpoint),('rank_disagreement',rankdiff),('between_system_variation',between),('trajectories',trajectories),('dominance',dominance),('bins',bins),('matched_bins',matched)]:save(name,v)
print('Reproduction complete:',out)
