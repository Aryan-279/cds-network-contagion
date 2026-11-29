"""Optional historical check using previous archives; no simulation or outcome analysis."""
import argparse,zipfile,io,json
from pathlib import Path
import numpy as np
from pipeline import digest,jwrite
p=argparse.ArgumentParser();p.add_argument('--archives',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
main={digest(np.load(f)['profiles']) for f in (a.run/'systems').glob('*.npz')};assert len(main)==100
sources={}
for file,member,keys in [('RISE_Shock_Pilot(1).zip','rise_pilot/results/bank_profiles.npz',('calibration','validation')),('RISE_Task_7_1_Verified_Generator.zip','RISE_Task_7_1/results/fresh_test_systems.npz',('profiles',))]:
    with zipfile.ZipFile(a.archives/file) as z,np.load(io.BytesIO(z.read(member))) as n:
        for key in keys:
            h={digest(v) for v in n[key]};sources[file+':'+key]={'profiles':len(h),'overlap':len(h&main)};assert not h&main
with zipfile.ZipFile(a.archives/'RISE_Task_7_6_Integrated_Pipeline.zip') as z:
    files=[f for f in z.namelist() if '/pilot/systems/' in f and f.endswith('.npz')];h=set()
    for f in files:
        with np.load(io.BytesIO(z.read(f))) as n:h.add(digest(n['profiles']))
    sources['RISE_Task_7_6_Integrated_Pipeline.zip:pilot']={'profiles':len(h),'overlap':len(h&main)};assert not h&main
jwrite(a.report,dict(status='passed',main_profiles=len(main),historical_profiles=sum(v['profiles'] for v in sources.values()),sources=sources));print(sources)
