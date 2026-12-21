"""Seeded path generation for the approved randomised core, plus optional replay of old paths."""
from engine import CONFIG,BASE,ROOT
import sys, csv, json, traceback, time
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import allocation
from pipeline import (generate_keyed_system, generate_keyed_topology, rng_for, Stream, Support,
                      allocations, digest, concentration, validate, jwrite)
from topology import generate_topology, feasible
ROOT_SEED=CONFIG['root_seed']
MEMBERSHIP_STREAM=5
IDS={'random':0, 'core_periphery':1, 'random_core':2}

def ordered_sums(n,s,nb=100):
    # Same weighted sum, indexed by seller and accumulated in contract order.
    return np.bincount(s,weights=n,minlength=nb)
allocation.seller_totals=ordered_sums

def membership(i):
    draw=rng_for(ROOT_SEED,i,MEMBERSHIP_STREAM,2).choice(100,20,replace=False)
    core=np.zeros(100,dtype=bool);core[draw]=True
    assert core.sum()==20
    core.setflags(write=False)
    return core

def network(system,i,kind):
    if kind=='random_core':
        core=membership(i)
        view=SimpleNamespace(core=core,W=system.W)
        # Only the link sampler retries. The same core is retained across all attempts.
        top=generate_topology(view,'core_periphery',rng_for(ROOT_SEED,i,Stream.TOPOLOGY,2))
    else:
        top=generate_keyed_topology(system,kind,ROOT_SEED,i)
        core=system.core if kind=='core_periphery' else np.zeros(100,dtype=bool)
    assert top.H.sum()==990 and not np.diag(top.H).any() and feasible(top.H,system.W)
    return core,top

def build(i,kind,dest):
    path=dest/f'{i:03}_{kind}.npz'
    system=generate_keyed_system(ROOT_SEED,i)
    core,top=network(system,i,kind)
    sup=Support.build(system,top)
    stored=[];sums=[];ids=[];proposals=[];rejected=[]
    for start in range(5):
        last={}
        for direction,step,n,attempts,rejs in allocations(sup,ROOT_SEED,i,IDS[kind],start):
            gid=f'{i:03}_{kind}_{start}_{direction}_{step:05}'
            validate(n,sup,system,top)
            h,g,t=concentration(n,sup.s)
            assert np.array_equal(t,existing_sum_in_order(n,sup.s))
            if step==0: base=(h,g)
            else:
                prev=last.get(direction,base);sign=1 if direction=='increase' else -1
                assert min(sign*(h-prev[0]),sign*(g-prev[1]))>=-1e-12
                last[direction]=(h,g)
            assert step+rejs.sum()==attempts
            ids.append(gid);proposals.append(attempts);rejected.append(rejs)
            stored.append(n);sums.append(t)
    assert len(stored)==len(set(ids))==105
    np.savez_compressed(path, case_id=ids, H=top.H, s=sup.s, b=sup.b,k=sup.k,
        notionals=stored,seller_totals=sums,core=core,cds_topology_attempts=top.attempts,
        proposals=proposals,rejections=rejected)

def existing_sum_in_order(n,s):
    a=np.zeros(100)
    np.add.at(a,s,n)
    return a

def task(job):
    i,kind,dest=job
    try: build(i,kind,dest)
    except Exception:
        (dest/f'{i}_{kind}_failure.log').write_text(traceback.format_exc()); raise
    return i,kind

def test_replay():
    # Compare the portable transfer algorithm with four original complete paths.
    with (BASE/'main_dataset.csv').open() as f:
        ref={r['case_id']:r for r in csv.DictReader(f)}
    count=0
    for i,start in [(0,0),(99,4)]:
        system=generate_keyed_system(ROOT_SEED,i)
        for kind in ('random','core_periphery'):
            core,top=network(system,i,kind)
            sup=Support.build(system,top)
            for direction,step,n,proposals,rejected in allocations(sup,ROOT_SEED,i,IDS[kind],start):
                q=ref[f'{i:03}_{kind}_{start}_{direction}_{step:05}']
                assert digest(sup.s,sup.b,sup.k,n)==q['allocation_hash']
                assert proposals==int(q['proposals']) and rejected.sum()==int(q['rejected_proposals'])
                count+=1
    assert count==84
    print('84 original checkpoint hashes and proposal counts reproduced',flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('dest',type=Path)
    ap.add_argument('--jobs',type=int,default=5)
    ap.add_argument('--original',action='store_true',help='Regenerate the two original allocation sets too')
    args=ap.parse_args()
    args.dest.mkdir(exist_ok=False,parents=True)
    test_replay()
    kinds=list(IDS) if args.original else ['random_core']
    work=[(i,k,args.dest) for i in range(100) for k in kinds]
    t0=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for j,(i,k) in enumerate(pool.map(task,work)):
            if (j+1)%5==0 or j==0: print(f'{j+1}/{len(work)} networks saved, {time.monotonic()-t0:.1f}s',flush=True)
    print('completed',len(work),flush=True)
