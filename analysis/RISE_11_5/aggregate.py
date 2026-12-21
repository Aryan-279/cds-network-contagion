"""Aggregate the three factors of mean realised depositor loss. Original shock only."""
from pathlib import Path
import argparse,csv,json,hashlib,math,platform
from collections import Counter
import numpy as np

DESIGNS=('random','core_periphery','random_core')
SIDES=(('low','decrease'),('high','increase'))

def original(path):
    with path.open(newline='') as f:
        return [q for q in csv.DictReader(f) if q['shock']=='original']

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def close(x,y):
    assert math.isclose(x,float(y),rel_tol=0,abs_tol=1e-9),(x,y)

def run(src,out):
    if not __debug__:raise ValueError('Run with assertions enabled')
    out.mkdir(exist_ok=True,parents=True)
    index=original(src/'endpoint_starts.csv')
    pairs={(q['topology'],int(q['system_id']),int(q['start_id'])):q for q in index}
    refs={q['topology']:q for q in original(src/'summary.csv')}
    assert len(index)==len(pairs)==1500 and set(refs)==set(DESIGNS)
    rows=[];summaries=[];changes=[];audit=[];max_err=0.
    for kind in DESIGNS:
        counts=Counter()
        for i in range(100):
            with np.load(src/'systems'/f'{i:03}.npz',allow_pickle=False) as bank:
                col=dict(zip(bank['columns'],bank['profiles'].T))
                D=col['deposits']*1000  # USD millions
                solvent=~bank['primary'][list(bank['shock']).index('original')]
                assert np.array_equal(solvent,col['equity']-.138*col['corporate']-.046*col['mortgages']>=0)
                assert (D>=0).all()
            with np.load(src/'banks'/f'{i:03}_{kind}.npz',allow_pickle=False) as net:
                ids=list(net['allocation_id']);shock=list(net['shock']).index('original')
                F=net['final_defaults'][:,shock,:];R=net['recovery'][:,shock,:]
                assert np.array_equal(F,R<1)
            for j in range(5):
                q=pairs.pop((kind,i,j))
                assert float(q['hhi_high'])>float(q['hhi_low'])
                flags=[]
                for side,direction in SIDES:
                    label=f'{i:03}_{kind}_{j}_{direction}_20000'
                    k=ids.index(label);failed=solvent & F[k]
                    n=int(failed.sum());flags.append(int(n>0))
                    b=math.fsum(D[failed])
                    loss=math.fsum(D[failed]*(1-R[k,failed]))
                    assert n==int(q['contagious_count_'+side])
                    assert 0<=loss<=b and (n>0)==(b>0)==(loss>0)
                    target=float(q['loss_million_'+side])
                    close(loss,target);max_err=max(max_err,abs(loss-target))
                    rows.append(dict(topology=kind,system_id=i,start_id=j,concentration=side,allocation_id=label,
                         contagious_defaults=n,failed_bank_deposits_usd_m=b,unpaid_deposits_usd_m=loss))
                counts[tuple(flags)]+=1
        assert sum(counts.values())==500
        audit.append(dict(topology=kind,both_zero=counts[0,0],only_low_zero=counts[0,1],
                          only_high_zero=counts[1,0],neither_zero=counts[1,1]))
        levels={}
        for side,_ in SIDES:
            a=[r for r in rows if r['topology']==kind and r['concentration']==side]
            assert Counter(r['system_id'] for r in a)==Counter({i:5 for i in range(100)})
            n=sum(r['contagious_defaults'] for r in a)
            b=math.fsum(r['failed_bank_deposits_usd_m'] for r in a)
            loss=math.fsum(r['unpaid_deposits_usd_m'] for r in a)
            assert len(a)==500 and b>0 and n>0
            count=n/len(a);size=b/n;fraction=loss/b
            levels[side]=loss/len(a)
            close(count*size*fraction,levels[side])
            close(count,refs[kind]['mean_contagious_count_'+side])
            close(levels[side],refs[kind]['mean_loss_million_'+side])
            summaries.append(dict(topology=kind,concentration=side,systems=100,observations=len(a),
                bank_failure_instances=n,failed_bank_deposits_usd_m=b,total_unpaid_usd_m=loss,
                mean_failures=count,mean_deposits_per_failure_usd_m=size,deposit_weighted_unpaid_fraction=fraction,
                mean_unpaid_usd_m=levels[side],product_usd_m=count*size*fraction))
        diff=levels['high']-levels['low']
        close(diff,refs[kind]['mean_delta_loss_million'])
        paired=math.fsum(float(q['delta_loss_million']) for q in index if q['topology']==kind)/500
        close(diff,paired)
        changes.append(dict(topology=kind,low_usd_m=levels['low'],high_usd_m=levels['high'],
                            change_usd_m=diff,mean_of_original_paired_changes_usd_m=paired))
    assert not pairs and len(set(r['allocation_id'] for r in rows))==3000
    for name,data in [('endpoints',rows),('factors',summaries),('changes',changes),('zero_checks',audit)]:
        write(out/(name+'.csv'),data)
    report=dict(status='passed',shock='original',corporate_haircut=0.138,mortgage_haircut=0.046,
       systems=100,starts_per_system=5,networks_per_system=3,pairs_per_design=500,excluded_pairs=0,
       bank_observations=len(rows)*100,max_endpoint_discrepancy_usd_m=max_err,
       versions=dict(numpy=np.__version__,python=platform.python_version()),
       source_hashes={p:hashlib.sha256((src/p).read_bytes()).hexdigest() for p in ['summary.csv','endpoint_starts.csv']})
    (out/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task_11_3_results',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    run(args.task_11_3_results,args.output)
