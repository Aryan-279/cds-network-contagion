"""Prototype clearing maps; fixed-point stopping settings NOT yet approved.
W[lender, borrower]; N[seller,buyer,reference]. USD billions.
"""
import numpy as np

def sparse_map(W,D,x,s,b,k,N):
    n=len(D); borrower=W.sum(axis=0); base=D+borrower
    def evaluate(r):
        q=N*(1-r[k])
        liabilities=base+np.bincount(s,weights=q,minlength=n)
        receipts=x+W@r+np.bincount(b,weights=r[s]*q,minlength=n)
        return np.minimum(1.,receipts/liabilities),receipts,liabilities
    return evaluate

def dense_map(W,D,x,s,b,k,N):
    n=len(D); tensor=np.zeros((n,n,n),dtype=np.float64)
    np.add.at(tensor,(s,b,k),N)
    def evaluate(r):
        L=W.T+np.einsum('ijk,k->ij',tensor,1-r,optimize=False)
        liabilities=D+L.sum(axis=1)
        payments=r[:,None]*L
        resources=x+payments.sum(axis=0)
        return np.minimum(1.,resources/liabilities),resources,liabilities
    return evaluate

def solve(evaluate,n,tol=1e-13,cap=10000):
    r=np.ones(n); max_increase=0.
    for it in range(cap+1):
        nxt,a,l=evaluate(r)
        if not(np.all(np.isfinite(nxt)) and np.all((nxt>=0)&(nxt<=1)) and np.all(l>0)):
            raise ArithmeticError('Invalid map output')
        residual=float(np.max(np.abs(nxt-r)))
        max_increase=max(max_increase,float(np.max(nxt-r)))
        if residual<=tol: return r,it,residual,max_increase,a,l
        r=nxt
    raise RuntimeError('Iteration cap reached')
