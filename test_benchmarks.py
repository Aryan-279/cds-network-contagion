import csv
import numpy as np
from production import clear,outcomes,TOL,CAP,UnresolvedBoundary
from clearing import dense_map,solve
rows=[];empty=np.array([],dtype=int);no=np.array([])
def test(name,W,D,x,s,b,k,N,truth,primary):
    r,f,info=clear(W,D,x,s,b,k,N,np.array(primary,dtype=bool));err=float(max(abs(r-truth)));assert err<1e-11 and np.array_equal(f,np.array(truth)<1),(name,r,f,truth)
    dr,*_=solve(dense_map(W,D,x,s,b,k,N),len(D),1e-15,CAP);assert np.max(abs(dr-r))<1e-11
    rows.append(dict(case=name,status='passed',recovery_error=err,high_precision=info['fallback']))
W=np.zeros((3,3));W[0,1]=2;D=np.array([3.,2.,1.]);s=np.array([2]);b=np.array([0]);k=np.array([1]);N=np.array([2.])
test('no shock/full payment',W,D,np.array([1.,4.,1.]),s,b,k,N,np.ones(3),[0,0,0]);test('seller distress and buyer loss',W,D,np.array([.5,2.,1.]),s,b,k,N,np.array([2/3,.5,.5]),[1,1,0]);test('fully paying seller offsets loan loss',W,D,np.array([1.25,2.,2.25]),s,b,k,N,np.array([1.,.5,1.]),[0,1,0]);test('uninsured loan diagnostic outside baseline',W,D,np.array([1.,2.,1.25]),empty,empty,empty,no,np.array([2/3,.5,1.]),[0,1,0])
W=np.zeros((1,1));D=np.ones(1)
for name,x,truth,p in [('small true default',1-1e-12,1-1e-12,True),('small solvent surplus',1+1e-12,1,False),('exact full-payment boundary',1,1,False),('zero recovery',0,0,True)]:test(name,W,D,np.array([x]),empty,empty,empty,no,np.array([truth]),[p])
try:clear(np.zeros((2,2)),np.ones(2),np.array([1.,.5]),empty,empty,empty,no,np.array([False,True]));raise AssertionError('Expected unresolved')
except UnresolvedBoundary:rows.append(dict(case='mixed exact boundary flagged',status='passed',recovery_error='',high_precision=True))
W=np.roll(np.eye(3),1,axis=1)
try:clear(W,np.full(3,.001),np.full(3,.0005),empty,empty,empty,no,np.ones(3,dtype=bool));raise AssertionError('Expected cap')
except RuntimeError:rows.append(dict(case='slow convergence cap flagged',status='passed',recovery_error='',high_precision=False))
assert outcomes(np.ones(1),np.ones(1,dtype=bool),np.ones(1,dtype=bool),np.ones(1))==dict(contagious_default_rate=None,unpaid_deposits_bn=0.,normalised_unpaid_deposits=None)
rows.append(dict(case='undefined denominator explicitly reported',status='passed',recovery_error='',high_precision=False))
with open('results/benchmarks.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(*rows,sep='\n')
