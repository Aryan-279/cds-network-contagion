"""Approved CDS topology generation. H[s,b] is permitted seller -> buyer.
Positive contract support is enumerated, not yet allocated notionals.
"""
from dataclasses import dataclass
import numpy as np
from banking import N, Stream, rng_for

WEIGHTS={'random':(1,1,1,1),'core_periphery':(8,4,2,1)}
CLASS_ID={'random':0,'core_periphery':1}
EDGE_COUNT=990
MAX_ATTEMPTS=100
MIN_SELLERS=2

@dataclass(frozen=True)
class CDSTopology:
    H: np.ndarray
    sellers: np.ndarray
    buyers: np.ndarray
    references: np.ndarray
    attempts: int
    kind: str
    def __post_init__(self):
        for a in (self.H,self.sellers,self.buyers,self.references):
            a.setflags(write=False)


def feasible(H,W):
    b,k=np.where(W>0)
    counts=H.sum(axis=0)[b]-H[k,b]
    unusable=H & ((W>0).sum(axis=1)[None,:]==1) & (W.T>0)
    return bool(np.all(counts>=MIN_SELLERS) and not unusable.any())


def generate_topology(system,kind,rng,max_attempts=MAX_ATTEMPTS):
    s,b=np.where(~np.eye(N,dtype=bool))
    core=system.core
    block=2*(~core[s]).astype(int)+(~core[b]).astype(int)
    p=np.asarray(WEIGHTS[kind],dtype=float)[block]; p/=p.sum()
    for attempt in range(1,max_attempts+1):
        sel=rng.choice(len(s),EDGE_COUNT,replace=False,p=p)
        H=np.zeros((N,N),dtype=bool); H[s[sel],b[sel]]=True
        if not feasible(H,system.W): continue
        # Enumerate all eligible triples; sorted by insured loan (buyer, reference).
        ss=[]; bb=[]; kk=[]
        for buyer,ref in zip(*np.where(system.W>0)):
            eligible=np.flatnonzero(H[:,buyer] & (np.arange(N)!=ref))
            ss.extend(eligible); bb.extend([buyer]*len(eligible)); kk.extend([ref]*len(eligible))
        return CDSTopology(H,np.asarray(ss),np.asarray(bb),np.asarray(kk),attempt,kind)
    raise RuntimeError(f'No feasible {kind} CDS topology after {max_attempts} attempts')


def generate_keyed_topology(system,kind,root_seed,system_id):
    return generate_topology(system,kind,rng_for(root_seed,system_id,Stream.TOPOLOGY,CLASS_ID[kind]))
