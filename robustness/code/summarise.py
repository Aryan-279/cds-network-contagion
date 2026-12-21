"""Reproduce paired endpoints. Report 100 independent system contrasts per condition."""
from engine import CONFIG,BASE
from experiment import SHOCKS, KINDS, levels
import pandas as pd
import numpy as np
import sys, csv
from pathlib import Path
from pipeline import jwrite

def combine(path):
    files=sorted((path/'blocks').glob('*.csv'))
    assert len(files)==300
    with (path/'cases.csv').open('wb') as out:
        for j,p in enumerate(files):
            with p.open('rb') as f:
                hdr=f.readline()
                if j==0: original=hdr;out.write(hdr)
                else: assert hdr==original
                out.write(f.read())
    return load(path)

def load(path):
    return pd.read_csv(path/'cases.csv',float_precision='round_trip')

def summarise(path,a):
    assert len(a)==73500 and a.case_id.is_unique and a.allocation_id.nunique()==31500
    assert a.source.value_counts().to_dict()=={'task8':21000,'task11':52500}
    assert a.allocation_hash.nunique()==31500 and a.profile_loan_hash.nunique()==100
    assert a.bank_shock_hash.nunique()==300 and a.topology_hash.nunique()==300
    assert a.system_id.nunique()==100 and (a.groupby('system_id').size()==735).all()
    assert not a.duplicated(['allocation_id','shock']).any()
    assert (a.groupby('allocation_id')[['hhi','gini','allocation_hash','topology_hash','dominant_seller_id','total_cds_notional_bn']].nunique()==1).all().all()
    assert (a.groupby(['system_id','shock'])[['primary_defaults','initially_solvent_banks','initially_solvent_deposits_bn','profile_loan_hash','bank_shock_hash']].nunique()==1).all().all()
    assert (a.groupby(['system_id','topology','shock','start_id']).size()==21).all()
    assert (a.groupby(['system_id','topology','shock']).size()==105).all()
    assert set(zip(a.topology,a.shock))=={(k,s) for k in KINDS for s in levels(k)}
    assert (a.groupby(['topology','shock']).size()==10500).all()
    assert (a.groupby(['system_id','topology']).topology_hash.nunique()==1).all()
    assert (a.groupby(['system_id']).profile_loan_hash.nunique()==1).all()
    assert (a.groupby('allocation_id').size().value_counts().to_dict()=={1:10500,3:21000})
    assert a.contagious_default_rate.isna().eq(a.initially_solvent_banks.eq(0)).all()
    assert a.normalised_unpaid_deposits.isna().eq(a.initially_solvent_deposits_bn.eq(0)).all()
    assert a.fallback.sum()==0 and (a.iterations<=10000).all()
    assert a.dense_tight_recovery_difference.count()==126
    assert (a.final_defaults==a.primary_defaults+a.contagious_defaults).all()
    ref=pd.read_csv(BASE/'main_dataset.csv',float_precision='round_trip').set_index('case_id').sort_index()
    old=a.loc[a.source=='task8'].set_index('allocation_id').sort_index()
    assert ref.index.equals(old.index)
    for col in ['system_id','topology','start_id','direction','successful_transfers','hhi','gini','allocation_hash','topology_hash','primary_defaults','contagious_defaults','final_defaults','contagious_default_rate','unpaid_deposits_bn','normalised_unpaid_deposits']:
        assert ref[col].equals(old[col]),col
    key=['topology','shock','system_id','start_id']
    end=a[a.successful_transfers==20000]
    inc=end[end.direction=='increase'].set_index(key).sort_index()
    dec=end[end.direction=='decrease'].set_index(key).sort_index()
    assert len(inc)==len(dec)==3500 and inc.index.equals(dec.index)
    assert (inc.hhi>dec.hhi).all() and (inc.gini>dec.gini).all()
    endpoints=pd.DataFrame(index=inc.index)
    for metric,col,mult in [('hhi','hhi',1),('gini','gini',1),('default_percent','contagious_default_rate',100),('loss_million','unpaid_deposits_bn',1000),('loss_ppm','normalised_unpaid_deposits',1e6),('contagious_count','contagious_defaults',1)]:
        endpoints[metric+'_low']=dec[col]*mult
        endpoints[metric+'_high']=inc[col]*mult
        endpoints['delta_'+metric.replace('default_percent','default_pp')]=(inc[col]-dec[col])*mult
    # The denominator is shared within system and shock. Count failures first,
    # so exact ties do not inherit the sign of floating-point cancellation.
    denom=inc.initially_solvent_banks
    assert denom.equals(dec.initially_solvent_banks) and (denom>0).all()
    endpoints['delta_default_pp']=100*endpoints.delta_contagious_count/denom
    endpoints.to_csv(path/'endpoint_starts.csv')
    paired=endpoints.groupby(level=key[:3]).mean()
    assert len(paired)==700
    num=endpoints.delta_contagious_count.groupby(level=key[:3]).sum()
    den=denom.groupby(level=key[:3]).sum()
    paired['delta_default_pp']=100*num/den
    assert (paired.delta_default_pp.eq(0)==paired.delta_contagious_count.eq(0)).all()
    paired.to_csv(path/'endpoint_systems.csv')
    summary=[]
    for kind in KINDS:
        for s in levels(kind):
            block=a[(a.topology==kind)&(a.shock==s)]
            r=paired.loc[kind,s]
            assert len(r)==100
            q=dict(topology=kind,shock=s,systems=len(r),cases=len(block),corporate_haircut=SHOCKS[s][0],mortgage_haircut=SHOCKS[s][1],
                   mean_primary=block.primary_defaults.mean(),min_primary=block.primary_defaults.min(),max_primary=block.primary_defaults.max(),
                   min_hhi=block.hhi.min(),max_hhi=block.hhi.max(),min_gini=block.gini.min(),max_gini=block.gini.max())
            for col in paired.columns: q['mean_'+col]=r[col].mean()
            for col in ['delta_default_pp','delta_loss_million','delta_loss_ppm']:
                q['median_'+col]=r[col].median()
                for label,t in [('up',r[col]>0),('down',r[col]<0),('tied',r[col]==0)]:
                    q[col+'_'+label]=int(t.sum())
            summary.append(q)
    out=pd.DataFrame(summary)
    out.to_csv(path/'summary.csv',index=False)
    print(out[['topology','shock','mean_primary','mean_hhi_low','mean_hhi_high','mean_default_percent_low','mean_default_percent_high','mean_delta_default_pp','mean_loss_million_low','mean_loss_million_high','mean_delta_loss_million','median_delta_loss_million','delta_loss_million_up','delta_loss_million_down','delta_loss_million_tied']].to_string(index=False))
    y=out[out.shock=='original'].iloc[:2]
    assert np.allclose(y.mean_delta_default_pp,[-.247,-2.049],rtol=0,atol=.0005)
    assert np.allclose(y.mean_delta_loss_million,[10.833,-1.699],rtol=0,atol=.0005)
    assert list(y.delta_loss_million_up)==[75,21]
    assert list(y.delta_loss_million_down)==[19,70]
    a.groupby(['system_id','shock'],as_index=False)[['primary_defaults','initially_solvent_banks','initially_solvent_deposits_bn']].first().to_csv(path/'shock_systems.csv',index=False)
    nt=end[end.topology=='random_core']
    assert nt.successful_transfers.sum()==20000000 and int(nt.proposals.sum())==int(nt.rejected_proposals.sum())+20000000
    retries=a.groupby(['topology','system_id']).cds_topology_attempts.first().loc['random_core']
    report=dict(status='passed',cases=len(a),systems=100,baseline=len(old),added=len(a)-len(old),random_core_cases=10500,
        new_shock_cases=42000,design_shock_cells=7,distinct_allocations=a.allocation_id.nunique(),cases_per_cell=10500,
        paired_endpoints=len(inc),system_pairs_by_condition=len(paired),baseline_outcomes_matched=len(old),
        missing_default_rates=int(a.contagious_default_rate.isna().sum()),missing_normalised=int(a.normalised_unpaid_deposits.isna().sum()),
        additional_transfers=int(nt.successful_transfers.sum()),proposals=int(nt.proposals.sum()),rejected=int(nt.rejected_proposals.sum()),
        new_link_draws=int(retries.sum()),systems_retrying_links=int((retries>1).sum()),max_draws=int(retries.max()),
        min_initially_solvent=int(a.initially_solvent_banks.min()),fallbacks=int(a.fallback.sum()),discarded_cases=0,
        dense_and_tight_checks=int(a.dense_tight_recovery_difference.count()),min_abs_margin=float(a.min_abs_relative_margin.min()),
        maxima={k:float(a[k].max()) for k in ['iterations','coverage_relative_error','fixed_point_residual','covered_identity_bn','payment_residual_bn','conservation_bn','dense_tight_recovery_difference']})
    jwrite(path/'validation.json',report)
if __name__=='__main__':
    path=Path(sys.argv[1])
    summarise(path,combine(path) if (path/'blocks').exists() else load(path))
