"""Task 7.1 banking module. All monetary quantities in USD billions.
Original sampling kernels imported unchanged from the archived source.
"""
from dataclasses import dataclass
from enum import IntEnum
import numpy as np
from original_shock_pilot import N, LOW, HIGH, BOUNDS, RISK, CAL_SEED, VAL_SEED, portfolios, loans
COLUMNS=('assets','safe','corporate','mortgages','interbank_assets','CAR','equity','deposits')
CORPORATE_HAIRCUT=.138
MORTGAGE_HAIRCUT=.046
TEST_ROOT=71020261125
class Stream(IntEnum):
    BANKING=0
    TOPOLOGY=1
    ALLOCATION=2
    TRANSFER=3
    ANALYSIS=4

def rng_for(root_seed, system_id, stream=Stream.BANKING, *subkeys):
    """Keyed component streams; use stable nonnegative integer IDs, zero-based."""
    if root_seed in (CAL_SEED,VAL_SEED):
        raise ValueError('Pilot seeds reserved for legacy reproduction')
    return np.random.default_rng(np.random.SeedSequence(root_seed,spawn_key=(system_id,int(stream),*subkeys)))

@dataclass(frozen=True)
class BankingSystem:
    profiles: np.ndarray
    W: np.ndarray  # lender rows, borrower columns
    network_attempts: int
    def __post_init__(self):
        self.profiles.setflags(write=False)
        self.W.setflags(write=False)
    @property
    def assets(self): return self.profiles[:,0]
    @property
    def safe(self): return self.profiles[:,1]
    @property
    def corporate(self): return self.profiles[:,2]
    @property
    def mortgages(self): return self.profiles[:,3]
    @property
    def interbank_assets(self): return self.profiles[:,4]
    @property
    def car(self): return self.profiles[:,5]
    @property
    def equity(self): return self.profiles[:,6]
    @property
    def deposits(self): return self.profiles[:,7]
    @property
    def borrowing(self): return self.W.sum(axis=0)
    @property
    def core(self): return np.arange(N)>=80
    @property
    def shock_loss(self): return CORPORATE_HAIRCUT*self.corporate+MORTGAGE_HAIRCUT*self.mortgages
    @property
    def external_assets(self): return self.safe+(1-CORPORATE_HAIRCUT)*self.corporate+(1-MORTGAGE_HAIRCUT)*self.mortgages
    @property
    def primary_defaults(self): return self.equity-CORPORATE_HAIRCUT*self.corporate-MORTGAGE_HAIRCUT*self.mortgages<0

def generate_system(rng):
    """Same sampling sequence as the original pilot's sample loop."""
    assets=rng.uniform(LOW,HIGH); shares=portfolios(rng); amounts=shares*assets[:,None]
    car=rng.uniform(.10,.14,N); rwa=amounts@RISK; equity=car*rwa
    W,dep,attempt=loans(rng,assets,amounts[:,3],equity)
    assert np.all(shares>=BOUNDS[:,0]-1e-12) and np.all(shares<=BOUNDS[:,1]+1e-12)
    assert np.allclose(shares.sum(axis=1),1) and np.allclose(amounts.sum(axis=1),assets)
    return BankingSystem(np.column_stack((assets,amounts,car,equity,dep)),W,attempt)

def generate_keyed_system(root_seed,system_id):
    return generate_system(rng_for(root_seed,system_id))

def sample_legacy(seed,count):
    rng=np.random.default_rng(seed); result=[]; audit=[]; networks=[]
    for j in range(count):
        s=generate_system(rng); result.append(s.profiles); networks.append(s.W)
        audit.append([j+1,s.network_attempts,float(s.deposits.min()),float(np.max(np.abs(s.W.sum(axis=1)-s.interbank_assets))),float(np.max(np.abs(s.assets-s.equity-s.deposits-s.W.sum(axis=0))))])
    return np.array(result),audit,np.array(networks)
