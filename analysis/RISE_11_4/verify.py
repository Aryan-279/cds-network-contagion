"""Rebuild all six correlations directly from bank-level balances and recoveries."""
from pathlib import Path
from argparse import ArgumentParser
import csv, json, math
from fractions import Fraction
import numpy as np
from statistics import correlation

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def check(src,out):
    if not __debug__:raise ValueError('Enable assertions.')
    saved={(r['topology'],int(r['system_id'])):r for r in read(out/'system_changes_and_ranks.csv')}
    coeff={(r['topology'],r['outcome']):float(r['spearman_rho']) for r in read(out/'spearman.csv')}
    assert len(saved)==300 and len(coeff)==6
    max_rho_error=0.;checks=0;max_error={}
    for network in ('random','core_periphery','random_core'):
        xs=[];ys=[];zs=[]
        for i in range(100):
            with np.load(src/'systems'/f'{i:03}.npz',allow_pickle=False) as sys:
                cols=dict(zip(sys['columns'],sys['profiles'].T))
                eq=cols['equity'];D=cols['deposits']
                active=eq-(.138*cols['corporate']+.046*cols['mortgages'])>=0
                assert np.array_equal(active,~sys['primary'][list(sys['shock']).index('original')])
            with np.load(src/'banks'/f'{i:03}_{network}.npz',allow_pickle=False) as net:
                idx=list(net['shock']).index('original')
                aids=list(net['allocation_id']);amounts=net['seller_totals'];s=net['H'].any(axis=1)
                recovery=net['recovery'][:,idx,:];failed=net['final_defaults'][:,idx,:]
            assert np.all(s==(amounts>0))
            assert np.array_equal(failed,recovery<1)
            lo=[aids.index(f'{i:03}_{network}_{j}_decrease_20000') for j in range(5)]
            hi=[aids.index(f'{i:03}_{network}_{j}_increase_20000') for j in range(5)]
            sd=amounts[hi]-amounts[lo]
            change=math.fsum(sd[:,s].sum(0)/eq[s])/(5*int(s.sum()))
            defaults=Fraction(100*(int(failed[hi][:,active].sum())-int(failed[lo][:,active].sum())),5*int(active.sum()))
            losses=math.fsum(((recovery[lo][:,active]-recovery[hi][:,active])*D[active]).flat)*200
            xs.append(change);ys.append(float(defaults));zs.append(losses)
            q=saved[(network,i)]
            assert int(q['initially_solvent_banks'])==active.sum()
            assert int(q['active_sellers'])==s.sum()
            for label,val in [('delta_exposure',change),('delta_default_pp',float(defaults)),('delta_loss_million',losses)]:
                gap=abs(val-float(q[label]))
                max_error[label]=max(max_error.get(label,0),gap)
                assert gap<1e-10
            checks+=10
        for name,vals in [('delta_default_pp',ys),('delta_loss_million',zs)]:
            # Standard library ranking, independent of scipy.stats.
            r=correlation(xs,vals,method='ranked')
            d=abs(r-coeff[network,name])
            max_rho_error=max(max_rho_error,d)
            assert d<1e-13
    summary=dict(status='passed',original_shock_endpoints_reconstructed=checks,bank_records=checks*100,
                 max_abs_change_difference=max_error,max_abs_rho_difference=max_rho_error,
                 coefficients_verified=len(coeff))
    print(summary)
    return summary

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('task11_3_results',type=Path)
    p.add_argument('results',type=Path)
    p.add_argument('--record',action='store_true')
    a=p.parse_args()
    result=check(a.task11_3_results,a.results)
    if a.record:(a.results/'bank_level_check.json').write_text(json.dumps(result,indent=2)+'\n')
