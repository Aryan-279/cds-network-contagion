"""Task 11.4.1. Mean gross protection sold per unit of initial equity, over active sellers."""
from pathlib import Path
import csv, math, hashlib, argparse, json
import numpy as np

KINDS=('random','core_periphery','random_core')
def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def run(src,dest):
    if not __debug__: raise RuntimeError('Run with assertions enabled.')
    dest.mkdir(parents=True,exist_ok=True)
    labels={};nrows=0
    with (src/'cases.csv').open() as f:
        for row in csv.DictReader(f):
            nrows+=1
            key=row['allocation_id']
            fields=(row['topology'],int(row['system_id']),int(row['start_id']),row['direction'],int(row['successful_transfers']),float(row['total_cds_notional_bn']),row['allocation_hash'])
            if key in labels:
                old,seen=labels[key]
                assert fields==old and row['shock'] not in seen
                seen.add(row['shock'])
            else: labels[key]=(fields,{row['shock']})
    assert len(labels)==31500 and nrows==73500
    assert len({x[0][-1] for x in labels.values()})==31500
    observations=[];pairs=[];systems=[];summary=[];audit=[]
    maxdiff=0.;mxerr=0.;minpos=math.inf;zero=0
    for kind in KINDS:
        for i in range(100):
            with np.load(src/'systems'/f'{i:03}.npz',allow_pickle=False) as z:
                E=z['profiles'][:,list(z['columns']).index('equity')]
                total=math.fsum(z['W'].flat)
            assert E.shape==(100,) and np.all(np.isfinite(E)&(E>0))
            with np.load(src/'banks'/f'{i:03}_{kind}.npz',allow_pickle=False) as z:
                T=z['seller_totals'];aids=z['allocation_id'];sellers=z['H'].any(axis=1)
                levels=set(z['shock'])
            assert levels==({'original'} if kind=='random_core' else {'original','mild','harsh'})
            assert T.shape==(105,100) and np.all(np.isfinite(T)&(T>=0))
            assert np.all((T>0)==sellers[None,:])
            m=int(sellers.sum());assert m>0
            minpos=min(minpos,float(T[:,sellers].min()));zero+=int((T==0).sum())
            ratios=T[:,sellers]/E[sellers]
            values=ratios.mean(axis=1)
            assert np.all(np.isfinite(values)&(values>0))
            assert np.ptp(values)>1e-12
            endpoints={}
            for j,aid in enumerate(aids):
                (kt,idx,start,direction,step,gross,_),shocks=labels.pop(str(aid))
                assert (kt,idx,shocks)==(kind,i,levels)
                assert aid==f'{i:03}_{kind}_{start}_{direction}_{step:05}'
                err=max(abs(math.fsum(T[j])-total),abs(gross-total))
                assert err<1e-10
                mxerr=max(mxerr,err)
                direct=math.fsum(float(t)/float(e) for t,e in zip(T[j],E) if t>0)/m
                gap=abs(direct-values[j])
                maxdiff=max(maxdiff,float(gap))
                assert math.isclose(direct,values[j],abs_tol=1e-12,rel_tol=1e-14)
                observations.append(dict(allocation_id=aid,topology=kind,system_id=i,start_id=start,direction=direction,successful_transfers=step,active_sellers=m,mean_sold_to_equity=direct))
                if step==20000: endpoints[start,direction]=(direct,j)
            assert len(endpoints)==10
            low=[];high=[]
            for start in range(5):
                h,jh=endpoints[start,'increase'];l,jl=endpoints[start,'decrease']
                # The change can also be recovered from the dollar transfers alone.
                independent=math.fsum((T[jh,s]-T[jl,s])/E[s] for s in np.flatnonzero(sellers))/m
                assert abs(independent-(h-l))<1e-12
                pairs.append(dict(topology=kind,system_id=i,start_id=start,active_sellers=m,low=l,high=h,change=h-l))
                low.append(l);high.append(h)
            systems.append(dict(topology=kind,system_id=i,active_sellers=m,low=math.fsum(low)/5,high=math.fsum(high)/5,change=math.fsum(h-l for h,l in zip(high,low))/5))
            audit.append((kind,i,m))
        group=[item for item in systems if item['topology']==kind]
        assert len(group)==100
        delta=np.array([item['change'] for item in group])
        summary.append(dict(topology=kind,systems=100,mean_low=math.fsum(d['low'] for d in group)/100,mean_high=math.fsum(d['high'] for d in group)/100,mean_change=math.fsum(delta)/100,median_change=float(np.median(delta)),systems_higher=int(sum(delta>0)),systems_lower=int(sum(delta<0)),systems_unchanged=int(sum(delta==0)),min_active_sellers=min(d['active_sellers'] for d in group),max_active_sellers=max(d['active_sellers'] for d in group)))
    assert not labels and len(observations)==31500 and len(pairs)==1500 and len(systems)==300
    for name,data in [('allocations',observations),('paired_starts',pairs),('paired_systems',systems),('summary',summary)]:save(dest/f'{name}.csv',data)
    results=dict(verified=True,case_rows=nrows,allocations=len(observations),active_seller_entries=3150000-zero,inactive_seller_entries=zero,networks=len(audit),networks_with_change=len(audit),networks_with_zero_sellers_excluded=sum(m<100 for _,_,m in audit),active_min=min(m for _,_,m in audit),active_max=max(m for _,_,m in audit),minimum_positive_notional_bn=minpos,max_difference_in_independent_means=maxdiff,max_notional_difference_bn=mxerr,endpoint_pairs=len(pairs),min_absolute_paired_change=min(abs(q['change']) for q in pairs),min_absolute_system_change=min(abs(q['change']) for q in systems),cases_sha256=hashlib.sha256((src/'cases.csv').read_bytes()).hexdigest())
    (dest/'checks.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task_11_3_results',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.task_11_3_results,a.output)
