"""Re-clear every matched baseline allocation from the Task 8 archives, without modifying it."""
from engine import BASE, CONFIG
import csv, sys, json
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from pipeline import (digest, filehash, jwrite, generate_keyed_system, generate_keyed_topology,
                      COLUMNS, clear, outcomes)
import numpy as np

def audit(job):
    path,i,groups=job
    root=CONFIG['root_seed']
    system=generate_keyed_system(root,i)
    with np.load(path/'systems'/f'{i:03}.npz') as a:
        assert tuple(a['columns'])==COLUMNS
        for key,value in [('profiles',system.profiles),('W',system.W),('primary',system.primary_defaults),('core',system.core),('network_attempts',system.network_attempts),('external_assets',system.external_assets),('shock_loss',system.shock_loss)]:
            assert np.array_equal(a[key],value),(i,key)
    data=[]
    for kind,rows in groups.items():
        top=generate_keyed_topology(system,kind,root,i)
        with np.load(path/'allocations'/f'{i:03}_{kind}.npz') as a:
            for key,val in [('H',top.H),('s',top.sellers),('b',top.buyers),('k',top.references)]:
                assert np.array_equal(a[key],val),(i,kind,key)
            n,r,f,ids=[a[k] for k in ('notionals','recovery','final_defaults','case_id')]
        assert len(rows)==len(n)==105
        for j,row in enumerate(rows):
            assert row['case_id']==ids[j]
            assert int(row['cds_topology_attempts'])==top.attempts
            rr,ff,info=clear(system.W,system.deposits,system.external_assets,top.sellers,top.buyers,top.references,n[j],system.primary_defaults)
            assert np.array_equal(ff,f[j])
            err=np.max(abs(rr-r[j]))
            assert err<2e-12,(ids[j],err)
            o=outcomes(rr,ff,system.primary_defaults,system.deposits)
            assert o['contagious_default_rate']==float(row['contagious_default_rate'])
            loss=abs(o['unpaid_deposits_bn']-float(row['unpaid_deposits_bn']))
            norm=abs(o['normalised_unpaid_deposits']-float(row['normalised_unpaid_deposits']))
            assert loss<1e-10 and norm<1e-12
            data.append((err,loss,norm,info['residual'],int(err==0),int(loss==0)))
    assert len(data)==210
    a=np.array(data)
    return [*a[:,:4].max(axis=0),*a[:,4:].sum(axis=0)]
if __name__=='__main__':
    p,out=map(Path,sys.argv[1:3])
    assert json.loads((out/'verified_inputs.json').read_text())['status']=='passed'
    assert filehash(p/'main_dataset.csv')==filehash(BASE/'main_dataset.csv')
    groups=defaultdict(lambda:defaultdict(list))
    with open(BASE/'main_dataset.csv') as f:
        for r in csv.DictReader(f):groups[int(r['system_id'])][r['topology']].append(r)
    with ProcessPoolExecutor(max_workers=5) as pool:
        results=[]
        for i,res in enumerate(pool.map(audit,[(p,i,dict(groups[i])) for i in range(100)])):
            results.append(res)
            if (i+1)%10==0: print(i+1,'baseline systems checked',flush=True)
    m=np.array(results)
    report=dict(status='passed',cases=21000,system_inputs_matched=len(m),networks_matched=2*len(m),
        default_vectors_matched=21000,rate_matches=21000,identical_recovery_vectors=int(m[:,4].sum()),identical_losses=int(m[:,5].sum()),
        max_recovery_difference=float(m[:,0].max()),max_loss_difference_bn=float(m[:,1].max()),
        max_normalised_difference=float(m[:,2].max()),max_residual=float(m[:,3].max()),
        source_sha256=filehash(BASE/'main_dataset.csv'))
    print(report);jwrite(out/'baseline_reclearing.json',report)
