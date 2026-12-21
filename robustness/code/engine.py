"""Load a private, unaccelerated copy of the archived kernels. No change to model calculations."""
import os, sys, json, hashlib
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT.parent
BASE=SRC/'main_run'
ENGINE=ROOT/'_portable'
CONFIG=json.loads((BASE/'config.json').read_text())
def prepare():
    ENGINE.mkdir(exist_ok=True)
    for name,sha in CONFIG['source_sha256'].items():
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==sha, name
    for name in [*CONFIG['source_sha256'], 'verify_main.py', 'test_benchmarks.py']:
        p=SRC/name
        body=p.read_text()
        if p.name=='allocation.py':
            assert body.count('@njit(cache=True)')==2
            body=body.replace('from numba import njit\n','').replace('@njit(cache=True)\n','')
        if p.name=='pipeline.py':
            body=body.replace('import numba,mpmath','import mpmath').replace('numba.__version__',"'unaccelerated'")
        out=ENGINE/p.name
        if not out.is_file() or out.read_text()!=body:
            temp=ENGINE/(p.name+str(os.getpid())+'.tmp')
            temp.write_text(body)
            temp.replace(out)
if not __debug__: raise ValueError('Enable assertions')
prepare()
sys.path.insert(0,str(ENGINE))
