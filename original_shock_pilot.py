"""RISE shock-only pilot. Monetary units: USD billions. Requires NumPy.
Run: python shock_pilot.py --out ./pilot_results
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
N=100
CAL_SEED=20261125
VAL_SEED=20261126
N_SYSTEMS=500
TARGET=.175
BOUNDS=np.array([[.10,.14],[.35,.45],[.24,.32],[.16,.24]])
LOW=np.repeat([.5,2.,15.],[25,55,20]); HIGH=np.repeat([1.5,10.,75.],[25,55,20])
RISK=np.array([0.,1.,.30,.75])
MORTGAGE_PCT=np.arange(3.0,6.01,.1).round(1)

def portfolios(rng):
    # Uniform on bounded simplex via rejection in first three coordinates.
    accepted=[]; total=0
    while total<N:
        a=rng.uniform(BOUNDS[:3,0],BOUNDS[:3,1],size=(2*N,3))
        residual=1-a.sum(axis=1)
        ok=(residual>=BOUNDS[3,0])&(residual<=BOUNDS[3,1])
        batch=np.column_stack((a[ok],residual[ok])); accepted.append(batch); total+=len(batch)
    return np.concatenate(accepted)[:N]

def loans(rng, assets, lend, equity):
    # 495 directed links, every lender >=1; size-weighted borrowers and weights.
    # Retry topology only if deposits invalid; never replace bank profiles.
    for attempt in range(1,101):
        degrees=1+rng.multinomial(395,np.full(N,1/N))
        W=np.zeros((N,N))
        for i in rng.permutation(N):
            eligible=(W[:,i]==0); eligible[i]=False
            ids=np.flatnonzero(eligible)
            if len(ids)<degrees[i]: break
            js=rng.choice(ids,size=degrees[i],replace=False,p=assets[ids]/assets[ids].sum())
            w=assets[js]*rng.uniform(.5,1.5,len(js)); W[i,js]=lend[i]*w/w.sum()
        else:
            dep=assets-equity-W.sum(axis=0)
            if np.all(dep>=0):
                assert np.count_nonzero(W)==495
                assert np.all(np.diag(W)==0) and not np.any((W>0)&(W.T>0))
                assert np.allclose(W.sum(axis=1),lend,rtol=0,atol=1e-10)
                assert np.allclose(assets,equity+dep+W.sum(axis=0),rtol=0,atol=1e-10)
                return W,dep,attempt
    raise RuntimeError('No feasible loan network in 100 attempts; profiles not silently replaced')

def sample(seed, count):
    rng=np.random.default_rng(seed); result=[]; audit=[]; networks=[]
    for j in range(count):
        assets=rng.uniform(LOW,HIGH); shares=portfolios(rng); amounts=shares*assets[:,None]
        car=rng.uniform(.10,.14,N); rwa=amounts@RISK; equity=car*rwa
        W,dep,attempt=loans(rng,assets,amounts[:,3],equity)
        assert np.all(shares>=BOUNDS[:,0]-1e-12) and np.all(shares<=BOUNDS[:,1]+1e-12)
        assert np.allclose(shares.sum(axis=1),1) and np.allclose(amounts.sum(axis=1),assets)
        result.append(np.column_stack((assets,amounts,car,equity,dep))); networks.append(W)
        audit.append([j+1,attempt,float(dep.min()),float(np.max(np.abs(W.sum(axis=1)-amounts[:,3]))),float(np.max(np.abs(assets-equity-dep-W.sum(axis=0))))])
    return np.array(result),audit,np.array(networks)

def default_counts(data, hc, hm):
    return (data[:,:,6] - hc*data[:,:,2] - hm*data[:,:,3] < 0).sum(axis=1)

def stats(counts):
    return dict(mean=float(np.mean(counts)),sd=float(np.std(counts,ddof=1)),median=float(np.median(counts)),p05=float(np.quantile(counts,.05)),p95=float(np.quantile(counts,.95)),minimum=int(np.min(counts)),maximum=int(np.max(counts)),within_10_25=float(np.mean((counts>=10)&(counts<=25))),zero=int(np.sum(counts==0)),all=int(np.sum(counts==100)))

def csv_write(path, headers, rows):
    with open(path,'w',newline='') as f:
        w=csv.writer(f); w.writerow(headers); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=Path('pilot_results')); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    cal,ca,cw=sample(CAL_SEED,N_SYSTEMS)
    print('Calibration systems generated:',len(cal),flush=True)
    records=[]; counts_all=[]
    for m in MORTGAGE_PCT:
        c=round(3*m,1); counts=default_counts(cal,c/100,m/100); counts_all.append(counts)
        records.append(dict(corporate_pct=c,mortgage_pct=float(m),**stats(counts)))
    chosen=min(records,key=lambda row:(abs(row['mean']/100-TARGET),row['corporate_pct']))
    val,va,vw=sample(VAL_SEED,N_SYSTEMS)
    print('Validation systems generated:',len(val),flush=True)
    hc=chosen['corporate_pct']/100; hm=chosen['mortgage_pct']/100
    vcounts=default_counts(val,hc,hm); ccounts=default_counts(cal,hc,hm)
    csv_write(a.out/'candidate_shocks.csv',list(records[0]),[r.values() for r in records])
    csv_write(a.out/'calibration_counts.csv',['system_id']+[f'C{r["corporate_pct"]:.1f}_M{r["mortgage_pct"]:.1f}' for r in records],[[i+1,*[x[i] for x in counts_all]] for i in range(N_SYSTEMS)])
    csv_write(a.out/'selected_shock_counts.csv',['sample','system_id','primary_defaults'],[[label,i+1,int(x)] for label,counts in [('calibration',ccounts),('validation',vcounts)] for i,x in enumerate(counts)])
    csv_write(a.out/'balance_sheet_audit.csv',['sample','system_id','network_attempts','min_deposits_bn','max_loan_row_error_bn','max_balance_sheet_error_bn'],[[label,*row] for label,rows in [('calibration',ca),('validation',va)] for row in rows])
    np.savez_compressed(a.out/'bank_profiles.npz',calibration=cal,validation=val,columns=['assets','safe','corporate','mortgages','interbank_assets','CAR','equity','deposits'],calibration_W=cw,validation_W=vw)
    audit=np.array(ca+va)
    group_stats={name:{'calibration_rate_pct':float((cal[:,sl,6]-hc*cal[:,sl,2]-hm*cal[:,sl,3]<0).mean()*100),'validation_rate_pct':float((val[:,sl,6]-hc*val[:,sl,2]-hm*val[:,sl,3]<0).mean()*100)} for name,sl in [('small',slice(0,25)),('medium',slice(25,80)),('large',slice(80,100))]}
    combined=np.concatenate([cal,val])
    summary=dict(calibration_seed=CAL_SEED,validation_seed=VAL_SEED,systems_per_sample=N_SYSTEMS,candidates=len(records),target_primary_pct=100*TARGET,selected=chosen,validation=stats(vcounts),original_15_5=next(r for r in records if r['corporate_pct']==15),group_stats=group_stats,network_attempts=int(audit[:,1].sum()),networks_first_attempt=int((audit[:,1]==1).sum()),max_attempts=int(audit[:,1].max()),minimum_deposits_bn=float(audit[:,2].min()),max_loan_row_error_bn=float(audit[:,3].max()),max_balance_sheet_error_bn=float(audit[:,4].max()),mean_asset_shares=(combined[:,:,1:5]/combined[:,:,0,None]).mean(axis=(0,1)).tolist(),elapsed_seconds=time.perf_counter()-start,numpy_version=np.__version__)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
