"""RISE end-to-end pipeline; USD billions; zero-based IDs. No outcome-based selection."""
import argparse,csv,hashlib,json,platform,time,traceback
from pathlib import Path
import numpy as np
import numba,mpmath
from banking import generate_keyed_system,rng_for,Stream,COLUMNS,CORPORATE_HAIRCUT,MORTGAGE_HAIRCUT,N
from topology import generate_keyed_topology,CLASS_ID,WEIGHTS
from allocation import Support,seller_totals,advance,concentration,validate,COVER_TOL
from clearing import sparse_map,dense_map,solve
from production import clear,outcomes,TOL,CAP,BOUNDARY
PILOT_ROOT=76020261129
RESERVED={20261125,20261126,71020261125,72320261128,74020261128,75320261129,PILOT_ROOT}
SPACING=2000; STEPS=10; STARTS=5; BATCH=25000; PROPOSAL_CAP=2_000_000
MODULES=['original_shock_pilot.py','banking.py','topology.py','allocation.py','clearing.py','production.py','pipeline.py']
def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.asarray(a);h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
def filehash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def jwrite(p,d):p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
def allocations(support,root,i,cid,start):
    base=support.initial(rng_for(root,i,Stream.ALLOCATION,cid,start))
    yield 'initial',0,base.copy(),0,np.zeros(4,dtype=np.int64)
    for equal in (False,True):
        n=base.copy();t=seller_totals(n,support.s,N);rng=rng_for(root,i,Stream.TRANSFER,cid,start,int(equal))
        accepted=proposals=0;rejections=np.zeros(4,dtype=np.int64);batch=support.proposals(rng,BATCH);pos=0
        for target in range(SPACING,SPACING*STEPS+1,SPACING):
            while accepted<target:
                if pos==len(batch[0]):batch=support.proposals(rng,BATCH);pos=0
                used,accepted,rej,t=advance(n,support.s,support.off,support.vals,t,*[v[pos:] for v in batch],equal,accepted,target,COVER_TOL)
                pos+=used;proposals+=used;rejections+=rej
                if proposals>PROPOSAL_CAP:raise RuntimeError('Proposal cap; investigate without replacement')
            assert proposals==accepted+sum(rejections)
            yield 'decrease' if equal else 'increase',target,n.copy(),proposals,rejections.copy()
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['pilot','main'],default='pilot');p.add_argument('--root',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not __debug__:raise RuntimeError('Do not disable assertions')
    root=PILOT_ROOT if a.stage=='pilot' and a.root is None else a.root;count=5 if a.stage=='pilot' else 100
    if a.stage=='pilot' and root!=PILOT_ROOT:raise ValueError('Use recorded pilot root')
    if a.stage=='main' and (root is None or root<0 or root in RESERVED):raise ValueError('Supply distinct main root')
    out=a.out;out.mkdir(parents=True,exist_ok=False);(out/'systems').mkdir();(out/'allocations').mkdir()
    config=dict(stage=a.stage,root_seed=root,systems=count,starts=STARTS,spacing=SPACING,steps=STEPS,topologies=CLASS_ID,weights=WEIGHTS,corporate_haircut=CORPORATE_HAIRCUT,mortgage_haircut=MORTGAGE_HAIRCUT,tolerance=TOL,cap=CAP,boundary=BOUNDARY,proposal_batch=BATCH,proposal_cap=PROPOSAL_CAP,coverage_tolerance=COVER_TOL,seed_keys='SeedSequence(root, spawn_key=(system_id, stream, topology_id?, start_id?, equal?))',streams={x.name:int(x) for x in Stream},python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,mpmath=mpmath.__version__,source_sha256={m:filehash(Path(__file__).parent/m) for m in MODULES})
    jwrite(out/'config.json',config);t0=time.perf_counter();rows=dc=rc=fb=accepted_total=proposals_total=0;bankhashes=set();allochashes=set();keys=set();maxima={};minima={};reject_total=np.zeros(4,dtype=np.int64);current={};pending=None;times=[]
    def mx(k,v):maxima[k]=max(maxima.get(k,0.),float(v))
    def mn(k,v):minima[k]=min(minima.get(k,float('inf')),float(v))
    datafile=out/(a.stage+'_dataset.csv')
    try:
        with datafile.open('w',newline='') as f:
            writer=None
            for i in range(count):
                tick=time.perf_counter();current={'system_id':i};sys=generate_keyed_system(root,i);W=sys.W;D=sys.deposits;x=sys.external_assets;primary=sys.primary_defaults.copy();primary.setflags(write=False)
                bh=digest(sys.profiles,W,x,primary);assert bh not in bankhashes;bankhashes.add(bh)
                assert np.count_nonzero(W)==495 and not np.any((W>0)&(W.T>0)) and np.all(W.diagonal()==0) and np.all(D>=0)
                assert np.allclose(W.sum(axis=1),sys.interbank_assets,rtol=0,atol=1e-10) and np.allclose(sys.assets,sys.equity+D+W.sum(axis=0),rtol=0,atol=1e-10)
                assert np.array_equal(primary,sys.equity-sys.shock_loss<0)
                np.savez_compressed(out/'systems'/f'{i:03}.npz',profiles=sys.profiles,columns=COLUMNS,W=W,external_assets=x,shock_loss=sys.shock_loss,primary=primary,core=sys.core,network_attempts=sys.network_attempts)
                for kind,cid in CLASS_ID.items():
                    current.update(topology=kind);top=generate_keyed_topology(sys,kind,root,i);support=Support.build(sys,top);s,b,k=support.s,support.b,support.k;th=digest(top.H,s,b,k);saved=[];rrs=[];ffs=[];tts=[];ids=[]
                    for start in range(STARTS):
                        prev={};base=None
                        for direction,step,n,proposals,rejections in allocations(support,root,i,cid,start):
                            current=dict(system_id=i,topology=kind,start_id=start,direction=direction,successful_transfers=step);pending=n
                            key=(i,kind,start,direction,step);caseid=f'{i:03}_{kind}_{start}_{direction}_{step:05}';assert key not in keys;keys.add(key)
                            assert digest(sys.profiles,W,sys.external_assets,sys.primary_defaults)==bh and digest(top.H,s,b,k)==th
                            cov=validate(n,support,sys,top);h,g,t=concentration(n,s,N);p=t/t.sum()
                            assert np.allclose(t,[n[s==j].sum() for j in range(N)],rtol=1e-12,atol=1e-12)
                            assert abs(h-np.sum(p*p))<1e-12 and abs(g-np.abs(p[:,None]-p).sum()/(2*N))<1e-12
                            assert 1/N-1e-12<=h<=1+1e-12 and -1e-12<=g<=1-1/N+1e-12
                            if step==0:base=(h,g)
                            else:
                                old=prev.get(direction,base);sign=1 if direction=='increase' else -1;assert min(sign*(h-old[0]),sign*(g-old[1]))>=-1e-12;prev[direction]=(h,g)
                            ah=digest(s,b,k,n);assert ah not in allochashes;allochashes.add(ah)
                            args=(W,D,x,s,b,k,n);ev=sparse_map(*args);r,final,info=clear(*args,primary);aa,ll=info['resources'],info['liabilities']
                            assert np.array_equal(ev(np.ones(N))[0]<1,primary) and np.all(~primary|final)
                            assert np.all(np.isfinite(r)) and np.all((r>=0)&(r<=1)) and np.all(ll>0) and info['residual']<=TOL
                            q=n*(1-r[k]);paid=q*r[s];assert np.all((paid>=0)&(paid<=q))
                            uncovered=np.bincount(b,weights=n*(1-r[s])*(1-r[k]),minlength=N);identity=float(max(abs(aa-(x+W.sum(axis=1)-uncovered))));payment=float(max(abs(r*ll-np.minimum(aa,ll))));conservation=float(abs(x.sum()-np.dot(r,D)-np.maximum(aa-ll,0).sum()))
                            assert identity<1e-10 and payment<1e-9 and conservation<1e-9
                            o=outcomes(r,final,primary,D);mask=~primary;cd=int(np.count_nonzero(final&mask));pn=int(primary.sum());fn=int(final.sum());den=int(mask.sum());dep=float(D[mask].sum());loss=float(sum(float(D[j])*(1-float(r[j])) for j in np.flatnonzero(mask)))
                            assert fn==pn+cd and abs(o['unpaid_deposits_bn']-loss)<1e-10
                            if den:assert o['contagious_default_rate']==cd/den and 0<=o['contagious_default_rate']<=1
                            else:assert o['contagious_default_rate'] is None
                            if dep>0:assert abs(o['normalised_unpaid_deposits']-loss/dep)<1e-12 and 0<=o['normalised_unpaid_deposits']<=1
                            else:assert o['normalised_unpaid_deposits'] is None
                            rd=dd=None
                            if a.stage=='pilot':
                                rr,*_=solve(ev,N,1e-15,CAP);rd=float(max(abs(rr-r)));_,ra,rl=ev(rr);assert rd<2e-12 and np.array_equal((ra-rl)<0,final);rc+=1;mx('tight_reference_difference',rd)
                                if start==0 and step in (0,20000):
                                    dr,*_=solve(dense_map(*args),N,TOL,CAP);dd=float(max(abs(dr-r)));assert dd<2e-12;dc+=1;mx('dense_recovery_difference',dd)
                            for name,val in [('coverage_relative_error',cov),('covered_identity_bn',identity),('payment_residual_bn',payment),('conservation_bn',conservation),('fixed_point_residual',info['residual']),('iterations',info['iterations'])]:mx(name,val)
                            mn('absolute_financial_margin',np.min(abs((aa-ll)/ll)));fb+=int(info['fallback'])
                            row=dict(stage=a.stage,root_seed=root,case_id=caseid,system_id=i,topology=kind,topology_id=cid,start_id=start,direction=direction,successful_transfers=step,proposals=proposals,rejected_proposals=int(sum(rejections)),bank_hash=bh,topology_hash=th,allocation_hash=ah,bank_network_attempts=sys.network_attempts,cds_topology_attempts=top.attempts,loan_edges=495,cds_edges=int(top.H.sum()),cds_contracts=len(n),total_cds_notional_bn=float(n.sum()),dominant_seller_id=int(t.argmax()),dominant_seller_core=int(sys.core[t.argmax()]),hhi=h,gini=g,primary_defaults=pn,final_defaults=fn,contagious_defaults=cd,initially_solvent_banks=den,initially_solvent_deposits_bn=dep,**o,iterations=info['iterations'],fixed_point_residual=info['residual'],fallback=int(info['fallback']),coverage_relative_error=cov,covered_identity_bn=identity,payment_residual_bn=payment,conservation_bn=conservation,tight_reference_difference=rd,dense_recovery_difference=dd)
                            if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                            writer.writerow(row);f.flush();rows+=1;saved.append(n);rrs.append(r);ffs.append(final);tts.append(t);ids.append(caseid)
                            if step==20000:proposals_total+=proposals;accepted_total+=step;reject_total+=rejections
                            pending=None
                    assert len(saved)==105
                    np.savez_compressed(out/'allocations'/f'{i:03}_{kind}.npz',H=top.H,s=s,b=b,k=k,case_id=ids,notionals=np.array(saved),recovery=np.array(rrs),final_defaults=np.array(ffs),seller_totals=np.array(tts))
                times.append(time.perf_counter()-tick);print(f'{a.stage}: system {i+1}/{count}, {rows} rows, {time.perf_counter()-t0:.2f}s',flush=True)
        assert rows==count*210==len(keys)==len(allochashes) and accepted_total==count*400000 and proposals_total==accepted_total+sum(reject_total)
        with datafile.open() as f: reread=list(csv.DictReader(f))
        assert len(reread)==rows and len({r['case_id'] for r in reread})==rows
        for i in range(count):
            group=[r for r in reread if int(r['system_id'])==i];assert len(group)==210 and len({r['bank_hash'] for r in group})==1 and len({r['primary_defaults'] for r in group})==1
            for kind in CLASS_ID:
                sub=[r for r in group if r['topology']==kind];assert len(sub)==105 and len({r['topology_hash'] for r in sub})==1
                with np.load(out/'allocations'/f'{i:03}_{kind}.npz') as z:
                    assert np.array_equal(z['case_id'],[r['case_id'] for r in sub]) and z['recovery'].shape==(105,N)
                    n_all=z['notionals'];s,b,k=z['s'],z['b'],z['k']
                    for j,r in enumerate(sub):assert digest(s,b,k,n_all[j])==r['allocation_hash']
        hashes={str(p.relative_to(out)):filehash(p) for p in sorted(out.rglob('*')) if p.is_file()}
        report=dict(status='passed',rows=rows,systems=count,topologies=count*2,unique_allocations=len(allochashes),unique_cases=len(keys),bank_classifications=rows*N,clearing_fallbacks=fb,dense_crosschecks=dc,tight_reference_crosschecks=rc,accepted_transfers=accepted_total,proposal_count=proposals_total,rejected_proposals=int(sum(reject_total)),rejection_breakdown=reject_total.tolist(),discarded=0,maxima=maxima,minima=minima,elapsed_seconds=time.perf_counter()-t0,system_seconds=times,bytes_data=sum((out/p).stat().st_size for p in hashes),file_sha256=hashes)
        jwrite(out/'validation.json',report);print(json.dumps({k:v for k,v in report.items() if k!='file_sha256'},indent=2),flush=True)
    except BaseException as e:
        if pending is not None:np.save(out/'failed_notional.npy',pending)
        if 'support' in locals() and 'top' in locals():np.savez_compressed(out/'failure_support.npz',H=top.H,s=support.s,b=support.b,k=support.k)
        jwrite(out/'failure.json',dict(case=current,completed_rows=rows,error=repr(e),traceback=traceback.format_exc(),policy='Stop, preserve seed and inputs; no replacement.'));raise
if __name__=='__main__':main()
