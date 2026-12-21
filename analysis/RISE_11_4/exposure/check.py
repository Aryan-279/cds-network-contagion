"""Readback using endpoint IDs, seller shares and reciprocal equity."""
from pathlib import Path
import argparse
import csv
import numpy as np

def read(p):
    with p.open() as f: return list(csv.DictReader(f))

def main(src,dest):
    values={r['allocation_id']:float(r['mean_sold_to_equity']) for r in read(dest/'allocations.csv')}
    systems={(r['topology'],int(r['system_id'])):r for r in read(dest/'paired_systems.csv')}
    sums={r['topology']:r for r in read(dest/'summary.csv')}
    refs=read(src/'endpoint_starts.csv')
    pairs={(r['topology'],int(r['system_id']),int(r['start_id'])):r for r in read(dest/'paired_starts.csv')}
    assert len(values)==31500 and len(systems)==300 and len(pairs)==1500
    assert set(pairs)=={(r['topology'],int(r['system_id']),int(r['start_id'])) for r in refs}
    discrepancy=0
    for kind,q in sums.items():
        means=[]
        for i in range(100):
            with np.load(src/'systems'/f'{i:03}.npz') as z:
                cols=dict(zip(z['columns'],z['profiles'].T))
                equity=cols['equity'];total=z['W'].sum()
            with np.load(src/'banks'/f'{i:03}_{kind}.npz') as z:
                t=z['seller_totals'];ids=z['allocation_id'];eligible=np.unique(z['s'])
            assert set(eligible)==set(np.nonzero(t[0])[0])
            shares=t/t.sum(axis=1,keepdims=True)
            derived=(shares@(1/equity))*total/len(eligible)
            saved=np.array([values.pop(k) for k in ids])
            discrepancy=max(discrepancy,np.max(abs(derived-saved)))
            assert np.allclose(derived,saved,rtol=1e-13,atol=1e-13)
            lookup=dict(zip(ids,derived))
            lo=[];hi=[]
            for j in range(5):
                key=f'{i:03}_{kind}_{j}_'
                lo.append(lookup[key+'decrease_20000']);hi.append(lookup[key+'increase_20000'])
                assert abs(hi[-1]-lo[-1]-float(pairs[(kind,i,j)]['change']))<1e-12
            r=systems[kind,i]
            means.append([np.mean(lo),np.mean(hi),np.mean(hi)-np.mean(lo)])
            assert np.allclose(means[-1],[float(r[k]) for k in ['low','high','change']],rtol=0,atol=1e-12)
        means=np.array(means)
        assert np.allclose(means.mean(0),[float(q[k]) for k in ['mean_low','mean_high','mean_change']],rtol=0,atol=1e-12)
        assert int(q['systems_lower'])==(means[:,2]<0).sum()
        assert int(q['systems_higher'])==(means[:,2]>0).sum()
        print(kind,'means',means.mean(0),'range',means[:,2].min(),means[:,2].max(),'declines',(means[:,2]<0).sum())
    assert len(values)==0
    print('All allocation means and paired endpoints verified. Largest discrepancy',discrepancy)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    main(a.input,a.output)
