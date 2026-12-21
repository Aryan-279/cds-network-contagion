"""Option A. Baseline records are reused after independent re-clearing. No cross between new checks."""
from engine import ROOT, BASE, CONFIG
from paths import membership,network,IDS,ROOT_SEED
from pipeline import (generate_keyed_system, digest, jwrite, filehash, Support, concentration,
                      validate, clear, outcomes, COLUMNS, TOL)
from clearing import dense_map, solve
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import csv, argparse, traceback, json, sys, platform, time, mpmath
from collections import defaultdict

SHOCKS={'mild':(.132,.044),'original':(.138,.046),'harsh':(.144,.048)}
KINDS=list(IDS)
def levels(kind):
    return ['original'] if kind=='random_core' else list(SHOCKS)

def shock(system,level):
    c,m=SHOCKS[level]
    x=system.safe+(1-c)*system.corporate+(1-m)*system.mortgages
    p=system.equity-c*system.corporate-m*system.mortgages<0
    assert np.array_equal(p,system.equity-(c*system.corporate+m*system.mortgages)<0)
    assert np.array_equal(p,x+system.W.sum(axis=1)<system.deposits+system.W.sum(axis=0))
    if level=='original':
        assert np.array_equal(x,system.external_assets) and np.array_equal(p,system.primary_defaults)
    x.setflags(write=False);p.setflags(write=False)
    return x,p

def save_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def evaluate(system,x,primary,s,b,k,n,original,dense):
    W=system.W;D=system.deposits
    args=(W,D,x,s,b,k,n)
    if original is None:
        r,f,info=clear(*args,primary)
        a=info['resources'];l=info['liabilities']
        it=info['iterations'];fallback=info['fallback'];residual=info['residual']
    else:
        # The archive is pre-verified and fully re-cleared separately in baseline.py.
        r,f,row=original
        due=n*(1-r[k])
        a=x+W@r+np.bincount(b,weights=r[s]*due,minlength=100)
        l=D+W.sum(axis=0)+np.bincount(s,weights=due,minlength=100)
        it=int(row['iterations']);fallback=int(row['fallback'])
        residual=float(np.max(np.abs(np.minimum(1,a/l)-r)))
    assert residual<=TOL and it<=10000 and np.all(l>0) and np.all((r>=0)&(r<=1))
    if not fallback: assert np.array_equal(f,a<l)
    assert np.all(~primary|f)
    due=n*(1-r[k]);paid=due*r[s]
    assert np.all((paid>=0)&(paid<=due))
    uncovered=np.bincount(b,weights=n*(1-r[s])*(1-r[k]),minlength=100)
    identity=float(np.max(np.abs(a-(x+W.sum(axis=1)-uncovered))))
    payment=float(np.max(abs(r*l-np.minimum(a,l))))
    cons=float(abs(x.sum()-np.dot(r,D)-np.maximum(a-l,0).sum()))
    assert identity<1e-10 and payment<1e-9 and cons<1e-9
    o=outcomes(r,f,primary,D)
    solvent=~primary;dep=float(D[solvent].sum());pn=int(primary.sum())
    cd=int((solvent&f).sum());fn=int(f.sum())
    assert pn+cd==fn
    assert abs(o['unpaid_deposits_bn']-np.sum(D[solvent]*(1-r[solvent])))<1e-10
    if solvent.any(): assert o['contagious_default_rate']==cd/(100-pn)
    else: assert o['contagious_default_rate'] is None
    if not dep: assert o['normalised_unpaid_deposits'] is None
    dr=None
    if dense:
        ref,_,_,_,aa,ll=solve(dense_map(*args),100,1e-15,10000)
        dr=float(max(abs(r-ref)))
        assert dr<5e-12 and np.array_equal(f,aa<ll)
    out=dict(primary_defaults=pn,initially_solvent_banks=100-pn,initially_solvent_deposits_bn=dep,
             final_defaults=fn,contagious_defaults=cd,**o,iterations=it,fixed_point_residual=residual,
             fallback=int(fallback),covered_identity_bn=identity,payment_residual_bn=payment,
             conservation_bn=cons,min_abs_relative_margin=float(np.min(abs((a-l)/l))),
             dense_tight_recovery_difference=dr)
    if original is not None:
        for name in ['primary_defaults','initially_solvent_banks','final_defaults','contagious_defaults','contagious_default_rate']:
            assert out[name]==float(row[name])
        for name in ['unpaid_deposits_bn','initially_solvent_deposits_bn','normalised_unpaid_deposits']:
            assert abs(out[name]-float(row[name]))<1e-12
            out[name]=float(row[name])
    return out,r,f

def process(job):
    i,kind,source,dest,old=job
    ident=f'{i:03}_{kind}';file=source/(ident+'.npz')
    system=generate_keyed_system(ROOT_SEED,i)
    large=system.core;core,top=network(system,i,kind)
    support=Support.build(system,top)
    s,b,k=support.s,support.b,support.k
    th=digest(top.H,s,b,k);bh=digest(system.profiles,system.W)
    shocks={key:shock(system,key) for key in levels(kind)}
    sh={key:digest(system.profiles,system.W,x,p) for key,(x,p) in shocks.items()}
    with np.load(file) as z:
        for key,v in [('H',top.H),('s',s),('b',b),('k',k)]:
            assert np.array_equal(z[key],v)
        nsets,totals,labels=[z[key] for key in ['notionals','seller_totals','case_id']]
        if 'core' in z.files:
            assert np.array_equal(z['core'],core) and z['cds_topology_attempts']==top.attempts
            prop,rejs=z['proposals'],z['rejections']
        else:
            assert old and len(old)==105
            prop=np.array([int(q['proposals']) for q in old])
            rejs=None
        stored=(z['recovery'],z['final_defaults']) if 'recovery' in z.files else None
    assert nsets.shape==(105,len(s)) and totals.shape==(105,100)
    rows=[];R=[];F=[];expected=[]
    for start in range(5):
        expected.append((start,'initial',0))
        for direction in ['increase','decrease']:
            expected.extend((start,direction,step) for step in range(2000,20001,2000))
    for j,(start,direction,step) in enumerate(expected):
        aid=f'{ident}_{start}_{direction}_{step:05}';assert aid==labels[j]
        n=nsets[j];n.setflags(write=False);ah=digest(s,b,k,n)
        cov=validate(n,support,system,top)
        h,g,t=concentration(n,s);assert np.array_equal(t,totals[j])
        assert abs(n.sum()-system.W.sum())<1e-10
        assert abs(g-np.abs(t[:,None]-t).sum()/(200*t.sum()))<1e-12
        assert abs(h-np.sum((t/t.sum())**2))<1e-12
        if step==0: base=(h,g);prev={}
        else:
            last=prev.get(direction,base);sign=1 if direction=='increase' else -1
            assert min(sign*(h-last[0]),sign*(g-last[1]))>=-1e-12
            prev[direction]=(h,g)
        rejected=int(prop[j]-step)
        assert rejected>=0 and prop[j]<=CONFIG['proposal_cap']
        if rejs is not None: assert rejected==rejs[j].sum()
        if old:
            q=old[j];assert aid==q['case_id'] and ah==q['allocation_hash']
            assert th==q['topology_hash'] and sh['original']==q['bank_hash']
            assert int(prop[j])==int(q['proposals']) and rejected==int(q['rejected_proposals'])
            assert int(q['cds_topology_attempts'])==top.attempts
            assert np.allclose([h,g],[float(q['hhi']),float(q['gini'])],rtol=0,atol=1e-14)
            h,g=float(q['hhi']),float(q['gini'])
        rr=[];ff=[]
        for level,(x,p) in shocks.items():
            reuse=bool(old) and level=='original'
            archived=(stored[0][j],stored[1][j],old[j]) if reuse and stored else None
            # Check both terminal branches and the shared start on 5 evenly spaced systems plus the last.
            dense=i in (0,20,40,60,80,99) and start==0 and step in (0,20000)
            out,r,f=evaluate(system,x,p,s,b,k,n,archived,dense)
            if reuse and not stored:
                for name in ['primary_defaults','initially_solvent_banks','final_defaults','contagious_defaults','contagious_default_rate']:
                    assert out[name]==float(q[name])
                for name in ['unpaid_deposits_bn','initially_solvent_deposits_bn','normalised_unpaid_deposits']:
                    assert abs(out[name]-float(q[name]))<1e-10
                    out[name]=float(q[name])
            rr.append(r);ff.append(f)
            dom=int(t.argmax())
            rows.append(dict(case_id=level+'_'+aid,allocation_id=aid,source='task8' if reuse else 'task11',
                system_id=i,topology=kind,topology_id=IDS[kind],shock=level,corporate_haircut=SHOCKS[level][0],
                mortgage_haircut=SHOCKS[level][1],start_id=start,direction=direction,successful_transfers=step,
                proposals=int(prop[j]),rejected_proposals=rejected,profile_loan_hash=bh,bank_shock_hash=sh[level],
                topology_hash=th,allocation_hash=ah,bank_network_attempts=system.network_attempts,
                cds_topology_attempts=top.attempts,loan_edges=495,cds_edges=int(top.H.sum()),cds_contracts=len(n),
                total_cds_notional_bn=float(n.sum()),dominant_seller_id=dom,dominant_seller_large=int(large[dom]),
                dominant_seller_in_core=int(core[dom]) if kind!='random' else None,hhi=h,gini=g,
                coverage_relative_error=cov,**out))
        if len(rr)==3:
            assert np.all(rr[0]+5e-12>=rr[1]) and np.all(rr[1]+5e-12>=rr[2])
            assert np.all(~ff[0]|ff[1]) and np.all(~ff[1]|ff[2])
        R.append(rr);F.append(ff)
    assert digest(system.profiles,system.W)==bh
    save_csv(dest/'blocks'/(ident+'.csv'),rows)
    np.savez_compressed(dest/'banks'/(ident+'.npz'),H=top.H,s=s,b=b,k=k,core=core,
        size_large=large,allocation_id=labels,seller_totals=totals,shock=list(shocks),
        recovery=np.array(R),final_defaults=np.array(F),proposals=prop,
        rejection_breakdown=rejs if kind=='random_core' else np.zeros((0,4),dtype=int))
    return len(rows)

def worker(job):
    try: return process(job)
    except Exception:
        (job[3]/f'failure_{job[0]}_{job[1]}.log').write_text(traceback.format_exc())
        raise

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('source',type=Path,help='Original Task 8 main_run/allocations folder or regenerated paths')
    ap.add_argument('new',type=Path,help='Folder containing new random_core paths')
    ap.add_argument('dest',type=Path)
    ap.add_argument('--jobs',type=int,default=5)
    ap.add_argument('--stage',choices=['shocks','core','all'],default='all')
    args=ap.parse_args()
    assert filehash(BASE/'main_dataset.csv')=='9f557378cc0187348cc877e0eb39199d419305c4506155ed26f903682d8845a6'
    groups=defaultdict(list)
    with (BASE/'main_dataset.csv').open() as f:
        for r in csv.DictReader(f):groups[int(r['system_id']),r['topology']].append(r)
    dest=args.dest
    for sub in ('banks','blocks','systems'): (dest/sub).mkdir(parents=True,exist_ok=True)
    work=[]
    kinds=KINDS[:2] if args.stage=='shocks' else KINDS[2:] if args.stage=='core' else KINDS
    for i in range(100):
        system=generate_keyed_system(ROOT_SEED,i)
        xs,ps=zip(*(shock(system,level) for level in SHOCKS))
        assert np.all(~ps[0]|ps[1]) and np.all(~ps[1]|ps[2])
        if args.stage!='core':
            np.savez_compressed(dest/'systems'/f'{i:03}.npz',profiles=system.profiles,columns=COLUMNS,W=system.W,
                size_large=system.core,random_core=membership(i),shock=list(SHOCKS),external_assets=xs,primary=ps)
        for kind in kinds:
            source=args.new if kind=='random_core' else args.source
            assert not (dest/'blocks'/f'{i:03}_{kind}.csv').exists(),'Choose a new output directory'
            work.append((i,kind,source,dest,groups[i,kind]))
    t0=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        cases=0
        for j,n in enumerate(pool.map(worker,work)):
            cases+=n
            if (j+1)%10==0 or j==0: print(f'{j+1}/{len(work)} networks validated, {cases} cases, {time.monotonic()-t0:.1f}s',flush=True)
    assert cases==dict(shocks=63000,core=10500,all=73500)[args.stage]
    print('completed',cases,flush=True)
if __name__=='__main__': main()
