"""Task 11.4.2. Paired endpoint changes, compared within each of three network designs."""
from pathlib import Path
from argparse import ArgumentParser
import csv, hashlib, json, math, platform
from fractions import Fraction
import numpy as np
import scipy
from scipy.stats import rankdata, spearmanr

KINDS=('random','core_periphery','random_core')
OUTCOMES=('delta_default_pp','delta_loss_million')

def rows(file):
    with open(file,newline='') as f:
        return list(csv.DictReader(f))

def table(rows,columns):
    result={tuple(q[c] for c in columns):q for q in rows}
    assert len(result)==len(rows)
    return result

def write(file,rows):
    with open(file,'w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)

def direct_ranks(xs):
    # Count smaller values and give tied observations the mean of the occupied ranks.
    return [sum(v<x for v in xs)+(1+sum(v==x for v in xs))/2 for x in xs]

def independent_rho(rx,ry):
    avg=(len(rx)+1)/2
    xx=math.fsum((v-avg)**2 for v in rx)
    yy=math.fsum((v-avg)**2 for v in ry)
    xy=math.fsum((x-avg)*(y-avg) for x,y in zip(rx,ry))
    assert xx>0 and yy>0
    return xy/math.sqrt(xx*yy)

def same(a,b,tol=1e-12):
    assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=tol),(a,b)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def calculate(src,exp,output):
    if not __debug__: raise ValueError('Run with assertions enabled.')
    output.mkdir(exist_ok=True,parents=True)
    keys=['topology','system_id']
    start=keys+['start_id']
    e=table(rows(exp/'paired_systems.csv'),keys)
    by_start=table(rows(exp/'paired_starts.csv'),start)
    def original(name):
        return [q for q in rows(src/name) if q['shock']=='original']
    o=table(original('endpoint_systems.csv'),keys)
    starting=table(original('endpoint_starts.csv'),start)
    primary=table(original('shock_systems.csv'),['system_id'])
    assert set(e)==set(o)=={(k,str(i)) for k in KINDS for i in range(100)}
    assert set(starting)==set(by_start)=={(k,i,str(j)) for k,i in e for j in range(5)}
    assert set(primary)=={(str(i),) for i in range(100)}
    systems=[];results=[]
    for kind in KINDS:
        sample=[];exact=[]
        for i in range(100):
            key=kind,str(i)
            q=e[key];r=o[key];eligible=int(primary[(str(i),)]['initially_solvent_banks'])
            assert 0<eligible<=100
            # All five starts involve the same initial solvent set in this system.
            paired=[starting[key+(str(j),)] for j in range(5)]
            sold=[by_start[key+(str(j),)] for j in range(5)]
            dx=math.fsum(float(t['high'])-float(t['low']) for t in sold)/5
            dy=Fraction(100*sum(int(t['contagious_count_high'])-int(t['contagious_count_low']) for t in paired),5*eligible)
            dz=math.fsum(float(t['loss_million_high'])-float(t['loss_million_low']) for t in paired)/5
            same(dx,q['change']);same(dy,r['delta_default_pp']);same(dz,r['delta_loss_million'],1e-9)
            assert float(dy)==float(r['delta_default_pp'])
            exact.append(dy)
            sample.append(dict(topology=kind,system_id=i,shock='original',starts=5,active_sellers=int(q['active_sellers']),
                initially_solvent_banks=eligible,exposure_low=float(q['low']),exposure_high=float(q['high']),
                delta_exposure=dx,delta_default_pp=float(dy),delta_loss_million=float(r['delta_loss_million'])))
        for name in ('delta_exposure',*OUTCOMES):
            vals=[q[name] for q in sample]
            assert np.isfinite(vals).all()
            ranks=rankdata(vals,method='average')
            manual=direct_ranks(exact if name=='delta_default_pp' else vals)
            assert np.array_equal(ranks,manual)
            assert sum(manual)==5050
            for q,rank in zip(sample,manual):q['rank_'+name]=rank
        x=[q['delta_exposure'] for q in sample]
        rx=[q['rank_delta_exposure'] for q in sample]
        assert len(set(x))==100
        for outcome in OUTCOMES:
            y=[q[outcome] for q in sample]
            ry=[q['rank_'+outcome] for q in sample]
            rho=float(spearmanr(x,y).statistic)
            check=independent_rho(rx,ry)
            same(rho,check,1e-14)
            results.append(dict(topology=kind,shock='original',outcome=outcome,n_systems=len(y),spearman_rho=rho,
                  unique_exposure_changes=len(set(x)),unique_outcome_changes=len(set(y)),
                  systems_in_tied_outcome_groups=sum(y.count(z)>1 for z in y),zero_outcome_changes=y.count(0.0),
                  positive_outcome_changes=sum(z>0 for z in y),negative_outcome_changes=sum(z<0 for z in y)))
        systems+=sample
    assert len(results)==6 and len(systems)==300
    write(output/'system_changes_and_ranks.csv',systems)
    write(output/'spearman.csv',results)
    inputs={str('task11_3/'+p):sha(src/p) for p in ('endpoint_starts.csv','endpoint_systems.csv','shock_systems.csv')}
    inputs.update({'exposure/data/'+p:sha(exp/p) for p in ('paired_systems.csv','paired_starts.csv')})
    report=dict(shock='original',corporate_haircut=0.138,mortgage_haircut=0.046,
        distinct_systems=100,networks=3,paired_starts=len(starting),system_network_pairs=len(systems),
        coefficients=len(results),excluded_pairs=0,rank_method='average of tied ranks',
        independent_check='exact fractions for default ranks, rank by pairwise counts and correlate centred ranks',
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        inputs_sha256=inputs)
    (output/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print((output/'spearman.csv').read_text())
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('task11_3_results',type=Path)
    ap.add_argument('exposure_data',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    calculate(args.task11_3_results,args.exposure_data,args.output)
