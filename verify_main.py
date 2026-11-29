"""Read-only independent validation of stored main-run data; no association analysis."""
import argparse,csv,hashlib,json,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from pipeline import digest,filehash,jwrite,RESERVED

def verify(out):
    tick=time.perf_counter(); report=json.loads((out/'validation.json').read_text()); cfg=json.loads((out/'config.json').read_text())
    assert report['status']=='passed' and cfg['stage']=='main' and cfg['root_seed'] not in RESERVED
    assert cfg['systems']==100 and cfg['spacing']==2000 and cfg['starts']==5 and cfg['steps']==10
    assert len(report['file_sha256'])==302
    for name,h in report['file_sha256'].items(): assert filehash(out/name)==h,name
    assert {str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()}==set(report['file_sha256'])|{'validation.json'}
    with (out/'main_dataset.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==21000 and len({r['case_id'] for r in rows})==21000
    assert len({r['allocation_hash'] for r in rows})==21000
    by=defaultdict(list)
    for r in rows: by[int(r['system_id']),r['topology']].append(r)
    assert set(by)=={(i,kind) for i in range(100) for kind in ('random','core_periphery')}
    assert all(r['stage']=='main' and int(r['root_seed'])==cfg['root_seed'] and not r['tight_reference_difference'] and not r['dense_recovery_difference'] for r in rows)
    expected={(start,d,t) for start in range(5) for d,ts in [('initial',[0]),('increase',range(2000,20001,2000)),('decrease',range(2000,20001,2000))] for t in ts}
    maxima=defaultdict(float); counts=Counter(); bankhash=set(); profilehash=set(); transfers=proposals=0
    def mx(name,val): maxima[name]=max(maxima[name],float(val))
    for i in range(100):
        with np.load(out/'systems'/f'{i:03}.npz') as z:
            a=z['profiles'];W=z['W'];p=z['primary'];x=z['external_assets'];shock=z['shock_loss'];core=z['core'];D=a[:,7]
            bh=digest(a,W,x,p);bankhash.add(bh);profilehash.add(digest(a)); assert p.shape==(100,) and core.sum()==20
            assert np.allclose(shock,.138*a[:,2]+.046*a[:,3],rtol=0,atol=1e-13)
            assert np.allclose(x,a[:,1]+.862*a[:,2]+.954*a[:,3],rtol=0,atol=1e-13)
            assert np.array_equal(p,a[:,6]-shock<0) and np.all(D>=0) and np.count_nonzero(W)==495
            assert np.allclose(W.sum(1),a[:,4],rtol=0,atol=1e-10) and np.allclose(a[:,0],a[:,6]+D+W.sum(0),rtol=0,atol=1e-10)
            for kind in ('random','core_periphery'):
                group=by[i,kind]; assert len(group)==105
                assert {(int(q['start_id']),q['direction'],int(q['successful_transfers'])) for q in group}==expected
                with np.load(out/'allocations'/f'{i:03}_{kind}.npz') as z:
                    H,s,b,k=(z[v] for v in ('H','s','b','k')); th=digest(H,s,b,k)
                    assert H.sum()==990 and not np.any(H.diagonal()) and np.all((s!=b)&(s!=k)&(b!=k)) and np.all(H[s,b])
                    act=np.zeros_like(H);act[s,b]=True;assert np.array_equal(H,act)
                    assert np.array_equal(z['case_id'],[q['case_id'] for q in group]);N=z['notionals'];R=z['recovery'];F=z['final_defaults'];T=z['seller_totals']
                    assert N.shape==(105,len(s)) and R.shape==F.shape==T.shape==(105,100)
                    assert np.all(np.isfinite(N)&(N>0)) and np.all(np.isfinite(R)&(R>=0)&(R<=1)) and np.all(~p|F)
                    coverage=np.zeros((105,10000)); tcalc=np.zeros((105,100)); loan_ids=b*100+k
                    for j,n in enumerate(N):
                        coverage[j]=np.bincount(loan_ids,weights=n,minlength=10000)
                        tcalc[j]=np.bincount(s,weights=n,minlength=100)
                    ww=W.ravel(); pos=ww>0
                    assert np.all(coverage[:,~pos]==0)
                    cov=np.max(abs(coverage[:,pos]-ww[pos])/ww[pos],axis=1);assert max(cov)<=1e-12
                    mx('coverage_relative_error',max(cov));assert np.allclose(tcalc,T,rtol=1e-12,atol=1e-12)
                    for j,(q,n,r,f,t) in enumerate(zip(group,N,R,F,tcalc)):
                        key=q['case_id']; assert q['bank_hash']==bh and q['topology_hash']==th and q['allocation_hash']==digest(s,b,k,n)
                        assert int(q['loan_edges'])==495 and int(q['cds_edges'])==990 and int(q['cds_contracts'])==len(n)
                        assert int(q['dominant_seller_id'])==t.argmax() and int(q['dominant_seller_core'])==core[t.argmax()]
                        assert abs(float(q['total_cds_notional_bn'])-n.sum())<1e-10
                        share=t/t.sum();h=np.sum(share**2);g=np.abs(share[:,None]-share).sum()/200
                        he=abs(h-float(q['hhi']));ge=abs(g-float(q['gini']));assert max(he,ge)<1e-12;mx('hhi_error',he);mx('gini_error',ge)
                        due=n*(1-r[k]); paid=due*r[s];ll=D+W.sum(0)+np.bincount(s,weights=due,minlength=100); aa=x+np.sum(W*r[None,:],axis=1)+np.bincount(b,weights=paid,minlength=100)
                        assert np.all(ll>0) and np.all((paid>=0)&(paid<=due)); residual=np.max(abs(np.minimum(1,aa/ll)-r));assert residual<=1e-12+2e-15;mx('fixed_point_residual',residual)
                        conservation=abs(x.sum()-np.sum(D*r)-np.maximum(aa-ll,0).sum());assert conservation<1e-9;mx('conservation_bn',conservation)
                        if int(q['fallback'])==0: assert np.array_equal(f,aa<ll)
                        else: counts['fallbacks']+=1
                        assert int(q['primary_defaults'])==p.sum() and int(q['final_defaults'])==f.sum() and int(q['contagious_defaults'])==(f&~p).sum() and int(q['initially_solvent_banks'])==(~p).sum()
                        denom=(~p).sum();dep=D[~p].sum();loss=np.sum(D[~p]*(1-r[~p]));le=abs(loss-float(q['unpaid_deposits_bn']));assert le<1e-10;mx('loss_error_bn',le)
                        assert abs(dep-float(q['initially_solvent_deposits_bn']))<1e-10
                        if denom: assert float(q['contagious_default_rate'])==(f&~p).sum()/denom
                        else: assert not q['contagious_default_rate']; counts['undefined_rate']+=1
                        if dep>0: assert abs(float(q['normalised_unpaid_deposits'])-loss/dep)<1e-12
                        else: assert not q['normalised_unpaid_deposits']; counts['undefined_deposit_rate']+=1
                        if int(q['successful_transfers'])==20000: transfers+=20000;proposals+=int(q['proposals'])
                        counts['cases']+=1
        if (i+1)%25==0:print(f'Persisted-data verification: {i+1}/100 systems',flush=True)
    assert len(bankhash)==len(profilehash)==100 and counts['cases']==21000 and transfers==40000000 and proposals==report['proposal_count']
    return dict(status='passed',systems=100,topologies=200,cases=counts['cases'],file_hashes_verified=len(report['file_sha256']),accepted_transfers=transfers,proposals=proposals,counts=dict(counts),maxima=dict(maxima),elapsed_seconds=time.perf_counter()-tick,profile_sha256=sorted(profilehash))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--report',type=Path,required=True);a=p.parse_args();result=verify(a.out);jwrite(a.report,result);print({k:v for k,v in result.items() if k!='profile_sha256'},flush=True)
