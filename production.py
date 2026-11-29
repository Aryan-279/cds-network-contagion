"""Production clearing wrapper: no replacement on numerical failure."""
from fractions import Fraction
import numpy as np
import mpmath as mp
from clearing import sparse_map, solve
TOL=1e-12; CAP=10000; BOUNDARY=1e-10
class UnresolvedBoundary(ArithmeticError): pass

def precise_classify(W,D,x,s,b,k,N):
    n=len(D); f=lambda v:Fraction(float(v))
    if all(f(x[i])+sum(map(f,W[i,:]))>=f(D[i])+sum(map(f,W[:,i])) for i in range(n)):
        return np.ones(n),np.zeros(n,dtype=bool)
    with mp.workdps(80):
        m=lambda v:mp.mpf(float(v)); dep=list(map(m,D)); ext=list(map(m,x)); base=dep.copy()
        edges=[(int(i),int(j),m(W[i,j])) for i,j in zip(*np.where(W>0))]
        for i,j,w in edges:base[j]+=w
        contracts=[(int(i),int(j),int(h),m(v)) for i,j,h,v in zip(s,b,k,N)];r=[mp.mpf(1)]*n
        for it in range(CAP+1):
            a=ext.copy();l=base.copy()
            for i,j,w in edges:a[i]+=r[j]*w
            for i,j,h,v in contracts:
                q=v*(1-r[h]);l[i]+=q;a[j]+=r[i]*q
            gap=[(aa-ll)/ll for aa,ll in zip(a,l)];nxt=[min(mp.mpf(1),aa/ll) for aa,ll in zip(a,l)]
            if max(abs(u-v) for u,v in zip(nxt,r))<=mp.mpf('1e-55'):
                if any(abs(g)<=mp.mpf('1e-45') for g in gap):raise UnresolvedBoundary('Boundary unresolved; investigate, do not replace')
                return np.array(list(map(float,r))),np.array([g<0 for g in gap],dtype=bool)
            r=nxt
    raise UnresolvedBoundary('High precision cap; investigate, do not replace')

def clear(W,D,x,s,b,k,N,primary):
    ev=sparse_map(W,D,x,s,b,k,N);r,it,res,inc,a,l=solve(ev,len(D),TOL,CAP);gap=(a-l)/l
    fallback=bool(np.any(abs(gap)<=BOUNDARY))
    if fallback:r,defaults=precise_classify(W,D,x,s,b,k,N)
    else:
        defaults=gap<0
        if np.any(defaults!=(r<1-BOUNDARY/2)):raise ArithmeticError('Recovery/margin mismatch')
    nxt,a,l=ev(r);res=float(np.max(abs(nxt-r)))
    if res>TOL or inc>1e-12 or np.any(primary & ~defaults):raise ArithmeticError('Residual, monotonicity or primary persistence failed')
    return r,defaults,dict(iterations=it,residual=res,max_increase=inc,fallback=fallback,resources=a,liabilities=l)

def outcomes(r,defaults,primary,D):
    solvent=~primary;denom=int(solvent.sum());dep=float(D[solvent].sum());loss=float(np.dot(D[solvent],1-r[solvent]))
    return dict(contagious_default_rate=float(np.count_nonzero(defaults&solvent)/denom) if denom else None,unpaid_deposits_bn=loss,normalised_unpaid_deposits=loss/dep if dep>0 else None)
