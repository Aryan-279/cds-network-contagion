"""Verify persisted pilot data and exact replay; no outcome associations."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from pipeline import digest,filehash,jwrite
from allocation import concentration

def main():
    p=argparse.ArgumentParser();p.add_argument('first',type=Path);p.add_argument('second',type=Path);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    x,y=[json.loads((d/'validation.json').read_text()) for d in (a.first,a.second)]
    assert x['status']==y['status']=='passed' and x['file_sha256']==y['file_sha256']
    for d in (a.first,a.second):
        for name,h in x['file_sha256'].items():assert filehash(d/name)==h
    with (a.first/'pilot_dataset.csv').open() as f: rows={r['case_id']:r for r in csv.DictReader(f)}
    checked=set();max_loss_error=0.;max_hhi_error=0.;max_gini_error=0.
    for path in sorted((a.first/'allocations').glob('*.npz')):
        with np.load(path) as z,np.load(a.first/'systems'/(path.name[:3]+'.npz')) as bank:
            p=bank['primary'];D=bank['profiles'][:,7];bh=digest(bank['profiles'],bank['W'],bank['external_assets'],p);th=digest(z['H'],z['s'],z['b'],z['k'])
            for key,n,r,f,t in zip(z['case_id'],z['notionals'],z['recovery'],z['final_defaults'],z['seller_totals']):
                q=rows[key];assert key not in checked;checked.add(key);assert q['bank_hash']==bh and q['topology_hash']==th and q['allocation_hash']==digest(z['s'],z['b'],z['k'],n)
                assert q['stage']=='pilot' and np.all(~p|f)
                s=t/t.sum();h=float(np.sum(s*s));g=float(np.abs(s[:,None]-s).sum()/200)
                he=abs(h-float(q['hhi']));ge=abs(g-float(q['gini']));assert max(he,ge)<1e-12
                max_hhi_error=max(max_hhi_error,he);max_gini_error=max(max_gini_error,ge)
                assert int(q['primary_defaults'])==p.sum() and int(q['final_defaults'])==f.sum() and int(q['contagious_defaults'])==(f&~p).sum() and int(q['initially_solvent_banks'])==(~p).sum()
                assert float(q['contagious_default_rate'])==(f&~p).sum()/(~p).sum()
                loss=float(np.sum(D[~p]*(1-r[~p])));le=abs(loss-float(q['unpaid_deposits_bn']));assert le<1e-10 and abs(float(q['normalised_unpaid_deposits'])-loss/D[~p].sum())<1e-12
                max_loss_error=max(max_loss_error,le)
    assert len(checked)==len(rows)==1050
    report=dict(status='passed',identical_data_files=len(x['file_sha256']),identical_csv_rows=len(rows),rechecked_persisted_cases=len(checked),max_hhi_error=max_hhi_error,max_gini_error=max_gini_error,max_loss_error_bn=max_loss_error,first_elapsed_seconds=x['elapsed_seconds'],second_elapsed_seconds=y['elapsed_seconds'],first_hashes=x['file_sha256'],second_hashes=y['file_sha256'])
    jwrite(a.report,report);print({k:v for k,v in report.items() if not k.endswith('hashes')})
if __name__=='__main__':main()
