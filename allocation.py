"""Approved allocation rules. USD billions. No clearing."""
from dataclasses import dataclass
import numpy as np
from numba import njit
COVER_TOL=1e-12
@dataclass(frozen=True)
class Support:
    s: np.ndarray
    b: np.ndarray
    k: np.ndarray
    vals: np.ndarray
    off: np.ndarray
    @classmethod
    def build(cls,system,top):
        b,k=np.where(system.W>0); nb=len(system.W)
        m=np.bincount(top.buyers*nb+top.references,minlength=nb**2)[b*nb+k]; assert np.all(m>=2)
        assert np.array_equal(top.buyers,np.repeat(b,m)) and np.array_equal(top.references,np.repeat(k,m))
        return cls(top.sellers,top.buyers,top.references,system.W[b,k],np.r_[0,np.cumsum(m)])
    def initial(self,rng):
        n=np.concatenate([v*rng.dirichlet(np.ones(m)) for v,m in zip(self.vals,np.diff(self.off))]); assert np.all(np.isfinite(n)&(n>0)); return n
    def proposals(self,rng,count):
        loan=rng.integers(0,len(self.vals),count); m=np.diff(self.off)[loan]
        a=rng.integers(0,m); b=rng.integers(0,m-1); b+=(b>=a)
        return loan,self.off[loan]+a,self.off[loan]+b,rng.random(count)
@njit(cache=True)
def seller_totals(n,s,nb=100):
    t=np.zeros(nb)
    for i in range(len(n)): t[s[i]]+=n[i]
    return t
@njit(cache=True)
def advance(n,s,off,vals,t,loan,u,v,frac,equal,accepted,target,tol):
    rej=np.zeros(4,np.int64); used=0
    for j in range(len(u)):
        used=j+1; a,b=u[j],v[j]; sa,sb=s[a],s[b]
        if abs(t[sa]-t[sb])<=1e-12*max(t[sa],t[sb],1.): t=seller_totals(n,s,len(t))
        if (t[sa]>t[sb])!=equal: a,b=b,a; sa,sb=sb,sa
        room=n[a]
        if equal: room=min(room,(t[sa]-t[sb])/2.)
        if room<=0 or not (0.<frac[j]<1.): rej[0]+=1;continue
        d=frac[j]*room; x=n[a]-d;y=n[b]+d
        if not (np.isfinite(x) and np.isfinite(y) and x>0 and y>0): rej[1]+=1;continue
        if x==n[a] or y==n[b]: rej[2]+=1;continue
        l=loan[j]; total=0.
        for e in range(off[l],off[l+1]):
            if e==a:total+=x
            elif e==b:total+=y
            else:total+=n[e]
        if abs(total-vals[l])>tol*vals[l]: rej[3]+=1;continue
        t[sa]+=x-n[a]; t[sb]+=y-n[b]; n[a]=x;n[b]=y; accepted+=1
        if accepted%50==0: t=seller_totals(n,s,len(t))
        if accepted==target: break
    return used,accepted,rej,t

def concentration(n,s,nb=100):
    t=np.bincount(s,weights=n,minlength=nb); p=t/t.sum()
    return float(p@p),float(np.dot(2*np.arange(1,nb+1)-nb-1,np.sort(p))/nb),t

def validate(n,support,system,top):
    s,b,k=support.s,support.b,support.k
    assert n.shape==s.shape and np.all(np.isfinite(n)&(n>0))
    assert np.all((s!=b)&(s!=k)&(b!=k)) and np.all(top.H[s,b])
    covered=np.zeros_like(system.W); np.add.at(covered,(b,k),n); valid=system.W>0
    assert np.array_equal(covered>0,valid)
    err=float(np.max(np.abs(covered[valid]-system.W[valid])/system.W[valid])); assert err<=COVER_TOL
    active=np.zeros_like(top.H); active[s,b]=True
    assert np.array_equal(active,top.H) and active.sum()==990
    return err
