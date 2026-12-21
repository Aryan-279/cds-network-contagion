"""Read-only Task 8 archive checks. Supply the original main_run folder."""
from engine import ROOT,ENGINE,BASE,CONFIG
from pathlib import Path
import json,subprocess,sys
from pipeline import filehash, jwrite
from verify_main import verify
p=Path(sys.argv[1]).resolve()
assert filehash(p/'main_dataset.csv')==filehash(BASE/'main_dataset.csv')=='9f557378cc0187348cc877e0eb39199d419305c4506155ed26f903682d8845a6'
for f in ('config.json','validation.json'):
    assert filehash(p/f)==filehash(BASE/f)
out=Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True,parents=True)
subprocess.run([sys.executable,str(ENGINE/'test_benchmarks.py')],cwd=out.parent,check=True)
report=verify(p)
report.pop('elapsed_seconds')
jwrite(out/'verified_inputs.json',report)
print('Archived input checks passed',report['cases'],report['file_hashes_verified'])
