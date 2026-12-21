"""Reconstruct summary values from saved bank outputs. Optionally recheck original contract files."""
from engine import BASE,CONFIG
from experiment import SHOCKS,KINDS,levels,save_csv
from paths import membership
from pipeline import jwrite, digest
from clearing import dense_map,solve
from pathlib import Path
import numpy as np
import csv,argparse,sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

def read_rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def check_one(job):
    dest,i,kind,block,source=job
    info=defaultdict(float)
    def mx(key,v):info[key]=max(info[key],float(v))
    base=f'{i:03}_{kind}.npz'
    with np.load(dest/'systems'/f'{i:03}.npz') as z:
        columns=list(z['columns']);profiles=z['profiles'];W=z['W'];P=z['primary'];X=z['external_assets']
        large=z['size_large'];random_core=z['random_core'];shocks=list(z['shock'])
    def col(name):return profiles[:,columns.index(name)]
    D=col('deposits');equity=col('equity')
    assert np.array_equal(large,np.arange(100)>=80) and np.array_equal(random_core,membership(i))
    assert np.all(D>=0) and np.max(abs(col('assets')-D-W.sum(axis=0)-equity))<1e-10
    assert (W>0).sum()==495 and not (W*W.T).any()
    with np.load(dest/'banks'/base) as z:
        labels=z['allocation_id'];T=z['seller_totals'];R=z['recovery'];F=z['final_defaults']
        H=z['H'];s,b,k=z['s'],z['b'],z['k'];core=z['core'];proposals=z['proposals'];reject=z['rejection_breakdown']
        assert list(z['shock'])==levels(kind)
        assert np.array_equal(large,z['size_large'])
    assert np.array_equal(core,random_core if kind=='random_core' else large if kind=='core_periphery' else np.zeros_like(core))
    assert H.sum()==990 and not H.diagonal().any() and np.all((s!=b)&(s!=k)&(b!=k))
    assert np.all(W[b,k]>0) and np.all(H[s,b])
    assert len(np.unique(s*100+b))==990 and len(np.unique(s*10000+b*100+k))==len(s)
    counts=np.bincount(100*b+k,minlength=10000).reshape(W.shape)
    assert np.array_equal(counts,H.sum(0)[:,None]*(W>0)-H.T*(W>0)) and (counts[W>0]>=2).all()
    assert np.all(T>=0) and np.all(abs(T.sum(1)-W.sum())<1e-10)
    assert np.all(np.isfinite(R)&(R>=0)&(R<=1))
    support_hash=digest(H,s,b,k)
    share=T/T.sum(1)[:,None];hhi=np.sum(share**2,axis=1)
    gini=np.sum(np.abs(share[:,:,None]-share[:,None,:]),axis=(1,2))/200
    expected=np.arange(0,20001,2000)
    for start in range(5):
        for m,sign in ((1,1),(11,-1)):
            idx=start*21+np.r_[0,m:m+10]
            assert np.all(np.diff(hhi[idx])*sign>=-1e-12) and np.all(np.diff(gini[idx])*sign>=-1e-12)
            if kind=='random_core':
                assert np.array_equal(proposals[idx],expected+reject[idx].sum(axis=1))
                assert (np.diff(reject[idx],axis=0)>=0).all()
    if source:
        with np.load(source/base) as a:
            assert np.array_equal(a['case_id'],labels) and np.array_equal(a['H'],H)
            assert np.array_equal(s,a['s']) and np.array_equal(b,a['b']) and np.array_equal(k,a['k'])
            ns=a['notionals']
        assert np.all(np.isfinite(ns)&(ns>0))
        for j,n in enumerate(ns):
            assert np.array_equal(T[j],np.bincount(s,weights=n,minlength=100))
            cov=np.bincount(b*100+k,weights=n,minlength=10000).reshape(100,100)
            assert np.array_equal(cov>0,W>0)
            err=max((np.abs(cov-W)[W>0]/W[W>0]))
            assert err<=1e-12
            mx('max_loan_relative_error',err)
            assert digest(s,b,k,n)==block[j*len(levels(kind))]['allocation_hash']
    result=[]
    for ix,level in enumerate(levels(kind)):
        rows=block[ix::len(levels(kind))]
        assert len(rows)==105
        hc,hm=SHOCKS[level];p=P[shocks.index(level)];x=X[shocks.index(level)]
        assert np.array_equal(p,hc*col('corporate')+hm*col('mortgages')>equity)
        assert np.allclose(x,col('safe')+(1-hc)*col('corporate')+(1-hm)*col('mortgages'),atol=1e-13,rtol=0)
        r=R[:,ix];f=F[:,ix]
        assert (f|~p).all() and np.array_equal(f,r<1)
        cnt=(f&~p).sum(axis=1);rate=cnt/(~p).sum()
        loss=np.sum(D*(1-r)*(~p),axis=1)
        assert D[~p].sum()>0 and (~p).any()
        denom=D[~p].sum()
        for j,q in enumerate(rows):
            assert q['allocation_id']==labels[j] and q['case_id']==level+'_'+labels[j]
            assert q['topology']==kind and q['shock']==level and int(q['system_id'])==i
            assert q['topology_hash']==support_hash and int(q['dominant_seller_id'])==T[j].argmax()
            assert int(q['dominant_seller_large'])==large[T[j].argmax()]
            assert (q['dominant_seller_in_core']=='' if kind=='random' else int(q['dominant_seller_in_core'])==core[T[j].argmax()])
            assert int(q['primary_defaults'])==p.sum() and int(q['contagious_defaults'])==cnt[j]
            assert int(q['final_defaults'])==f[j].sum() and float(q['contagious_default_rate'])==rate[j]
            assert int(q['initially_solvent_banks'])==(~p).sum()
            assert abs(float(q['initially_solvent_deposits_bn'])-denom)<1e-10
            assert abs(loss[j]/denom-float(q['normalised_unpaid_deposits']))<1e-12
            for name,val,tol in [('hhi',hhi[j],1e-12),('gini',gini[j],1e-12),('unpaid_deposits_bn',loss[j],1e-10)]:
                err=abs(float(q[name])-val); assert err<=tol; mx(name+'_error',err)
            if source:
                n=ns[j]
                due=n*(1-r[j,k]);paid=due*r[j,s]
                liabilities=D+W.sum(0)+np.bincount(s,weights=due,minlength=100)
                assets=x+np.sum(W*r[j][None,:],axis=1)+np.bincount(b,weights=paid,minlength=100)
                resid=np.max(abs(np.minimum(1.,assets/liabilities)-r[j]))
                cons=abs(x.sum()-np.sum(D*r[j])-np.maximum(assets-liabilities,0).sum())
                assert resid<=1e-12+2e-15 and cons<1e-9
                assert np.array_equal(f[j],assets<liabilities)
                mx('recomputed_max_map_residual',resid);mx('recomputed_max_conservation_bn',cons)
                if level=='mild' and kind=='core_periphery' and i in (92,99) and int(q['successful_transfers'])==20000:
                    ref,_,_,_,aa,ll=solve(dense_map(W,D,x,s,b,k,n),100,1e-15,10000)
                    assert np.array_equal(f[j],aa<ll)
                    delta=abs(loss[j]-np.sum(D[~p]*(1-ref[~p])))
                    assert delta<1e-9
                    mx('outlier_tight_max_loss_gap_bn',delta)
                    info['additional_outlier_checks']+=1
        idx=21*np.arange(5)
        assert all(rows[j+10]['direction']=='increase' and rows[j+20]['direction']=='decrease' for j in idx)
        result.append((kind,level,i,100*int(cnt[idx+10].sum()-cnt[idx+20].sum())/(5*int((~p).sum())),float(np.mean(loss[idx+10]-loss[idx+20]))*1000))
    membership_record=None
    if kind=='random_core':
        membership_record=dict(system_id=i,small=int(core[:25].sum()),medium=int(core[25:80].sum()),large=int(core[80:].sum()),
            link_draws=int(rows[0]['cds_topology_attempts']),**{f'bank_{n+1:02}':int(v) for n,v in enumerate(np.flatnonzero(core))})
    return result,dict(info),membership_record

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    ap.add_argument('--archives',type=Path,nargs=2,help='Original and random-core allocation directories')
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--record',action='store_true',help='Write check records in this new run')
    args=ap.parse_args();dest=args.dest
    data=defaultdict(list)
    for q in read_rows(dest/'cases.csv'):data[int(q['system_id']),q['topology']].append(q)
    endpoints={(q['topology'],q['shock'],int(q['system_id'])):q for q in read_rows(dest/'endpoint_systems.csv')}
    assert len(data)==300 and len(endpoints)==700
    jobs=[(dest,i,kind,data[i,kind],args.archives[int(kind=='random_core')] if args.archives else None) for i in range(100) for kind in KINDS]
    totals=defaultdict(float);cores=[];deltas={}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for j,(res,info,core) in enumerate(pool.map(check_one,jobs)):
            if core is not None:cores.append(core)
            for key,v in info.items():
                if key=='additional_outlier_checks':totals[key]+=v
                else:totals[key]=max(totals[key],v)
            for k,s,i,dd,dl in res:
                q=endpoints[k,s,i];assert abs(dd-float(q['delta_default_pp']))<1e-10
                assert abs(dl-float(q['delta_loss_million']))<1e-8
                deltas[k,s,i]=(dd,dl)
            if (j+1)%75==0:print('checked',j+1,'networks',flush=True)
    assert len(cores)==100 and len(deltas)==700
    for q in read_rows(dest/'summary.csv'):
        arr=np.array([deltas[q['topology'],q['shock'],i] for i in range(100)])
        assert np.max(abs(arr.mean(0)-[float(q['mean_delta_default_pp']),float(q['mean_delta_loss_million'])]))<1e-9
        for i,name in enumerate(['delta_default_pp','delta_loss_million']):
            for label,z in [('up',arr[:,i]>0),('down',arr[:,i]<0),('tied',arr[:,i]==0)]:
                assert int(q[name+'_'+label])==sum(z),(q['topology'],q['shock'],name,label,sum(z),q[name+'_'+label])
    if args.archives: assert totals['additional_outlier_checks']==20
    details=dict(status='passed',bank_level_cases=73500,bank_classifications=7350000,system_contrasts=700,
                 distinct_contract_allocations=31500 if args.archives else 0,**totals)
    print(details)
    if args.record:
        save_csv(dest/'core_draws.csv',cores)
        jwrite(dest/('contract_checks.json' if args.archives else 'readback.json'),details)
if __name__=='__main__':main()
