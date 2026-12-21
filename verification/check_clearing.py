"""Reconstruct every transfer path and independently solve for payment shortfalls."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'robustness' / 'code')]
import banking
import topology
from panel import load_cases, HAIRCUTS

if not __debug__:
    raise RuntimeError('Run with assertions enabled.')

CONFIG = json.loads((ROOT / 'main_run/config.json').read_text())
SEED = CONFIG['root_seed']


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def compile_probe(folder):
    target = Path(folder) / 'probe.so'
    subprocess.run([os.environ.get('CC', 'cc'), '-O3', '-ffp-contract=off', '-fPIC', '-shared',
                    str(HERE / 'probe.c'), '-lm', '-o', str(target)], check=True)
    lib = ct.CDLL(str(target))
    lib.move.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 10
    lib.verify.argtypes = [ct.c_int] + [ct.c_void_p] * 7 + [ct.c_int]
    return lib


def args(*arrays):
    for a in arrays:
        assert a.flags.c_contiguous and a.dtype in (np.float64, np.int64)
        yield a.ctypes.data


def paths(lib, rand, group, ident, amounts, counts, sellers):
    """Use the published stream keys and an independent transfer implementation."""
    offset = np.r_[0, counts.cumsum()]
    n = len(sellers)
    assert len(amounts) == 495 and offset[-1] == n and counts.min() >= 2
    values = np.empty((105, n))
    proposals = np.zeros(105, np.int64)
    labels = []
    for start in range(5):
        init = rand(2, group, start)
        values[start * 21] = np.concatenate([
            loan * init.dirichlet(np.ones(size)) for loan, size in zip(amounts, counts)
        ])
        labels.append(f'{ident}_{start}_initial_00000')
        for equal, direction in enumerate(('increase', 'decrease')):
            labels.extend(f'{ident}_{start}_{direction}_{step:05}' for step in range(2000, 20001, 2000))
            rng = rand(3, group, start, equal)
            loan = rng.integers(0, len(amounts), 25000)
            first = rng.integers(0, counts[loan])
            other = rng.integers(0, counts[loan] - 1)
            other += (other >= first)
            frac = rng.random(25000)
            j = start * 21 + 1 + equal * 10
            x = values[start * 21].copy()
            a, b = offset[loan] + first, offset[loan] + other
            accepted = lib.move(n, equal, *args(sellers, offset, amounts, x, loan, a, b,
                                                frac, values[j:j+10], proposals[j:j+10]))
            assert accepted == 20000
    totals = np.add.reduceat(values, offset[:-1], axis=1)
    assert np.all(values > 0) and np.max(abs(totals / amounts - 1)) < 1e-12
    return labels, values, proposals


def verify(lib):
    for filename, h in CONFIG['source_sha256'].items():
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == h
    panel = load_cases().set_index('case_id')
    flags = pd.read_csv(HERE / 'defaults.csv.gz', dtype=str).set_index('case_id')
    assert flags.index.is_unique and flags.index.sort_values().equals(panel.index.sort_values())
    assert flags.default_flags.str.fullmatch('[01]{100}').all()
    panel = panel.join(flags)
    draws = pd.read_csv(ROOT / 'robustness/results/core_draws.csv').set_index('system_id')
    cases = allocations = max_steps = 0
    max_gap = max_loss_error = 0.
    for i in range(100):
        def rand(*key):
            return np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(i, *key)))

        system = banking.generate_keyed_system(SEED, i)
        W = system.W
        A, _, C, M, _, _, E, D = system.profiles.T
        np.testing.assert_allclose(A, E + D + W.sum(0), rtol=0, atol=2e-14)
        assert np.count_nonzero(W) == 495 and np.all(D > 0)
        assert np.array_equal(np.sort(A)[-20:], np.sort(A[80:]))
        base = A - E
        core = np.zeros(100, bool)
        core[rand(5, 2).choice(100, 20, replace=False)] = True
        assert np.array_equal(np.flatnonzero(core), draws.filter(regex='^bank_').loc[i].values)
        for group, name in enumerate(('random', 'core_periphery', 'random_core')):
            membership = (np.zeros(100, bool), np.arange(100) >= 80, core)[group]
            top = topology.generate_topology(SimpleNamespace(core=membership, W=W),
                                             'core_periphery' if group else 'random', rand(1, group))
            H = top.H
            b0, k0 = np.nonzero(W)
            counts = H.sum(0)[b0] - H[k0, b0]
            s, b, k = top.sellers, top.buyers, top.references
            assert np.all((s != b) & (s != k) & (b != k)) and np.all(H[s, b])
            assert H.sum() == len(np.unique(s * 100 + b)) == 990
            labels, values, proposals = paths(lib, rand, group, f'{i:03}_{name}', W[b0, k0], counts, s)
            ref = panel.loc[['original_' + label for label in labels]]
            assert np.array_equal(proposals, ref.proposals)
            assert ref.topology_hash.eq(digest(H, s, b, k)).all()
            assert [digest(s, b, k, x) for x in values] == list(ref.allocation_hash)
            allocations += len(labels)
            for level in (['original'] if name == 'random_core' else HAIRCUTS):
                rows = panel.loc[[level + '_' + label for label in labels]]
                expected = np.array([list(f) for f in rows.default_flags]) == '1'
                hc, hm = HAIRCUTS[level]
                resources = A - hc * C - hm * M
                primary = E < hc * C + hm * M
                assert expected[:, primary].all() and rows.primary_defaults.eq(primary.sum()).all()
                assert np.array_equal(expected[:, ~primary].sum(1), rows.contagious_defaults)
                np.testing.assert_allclose(rows.initially_solvent_deposits_bn, D[~primary].sum(), rtol=1e-12)
                rec = np.empty((2, 105, 100))
                for j, x in enumerate(values):
                    for high in (0, 1):
                        steps = lib.verify(len(s), *args(s, b, k, x, base, resources, rec[high, j]), high)
                        assert steps > 0
                        max_steps = max(max_steps, steps)
                for recovery in rec:
                    assert np.array_equal(recovery < 1, expected), (i, name, level)
                    loss = (1 - recovery[:, ~primary]) @ D[~primary]
                    err = np.max(abs(loss - rows.unpaid_deposits_bn.to_numpy())) * 1e9
                    max_loss_error = max(max_loss_error, err)
                max_gap = max(max_gap, np.max(abs(rec[0] - rec[1])))
                cases += len(rows)
        if (i + 1) % 10 == 0:
            print(f'{i+1} systems, {allocations} allocations, {cases} cases', flush=True)
    assert (allocations, cases) == (31500, 73500)
    print(f'Maximum recovery gap between starting points {max_gap:.4g}')
    print(f'Maximum absolute unpaid deposit difference in USD {max_loss_error:.6g}')
    print('Maximum iterations', max_steps)
    assert max_gap < 5e-12 and max_loss_error < 1
    print('All allocation hashes, proposal counts and bank default indicators agree.')


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        verify(compile_probe(folder))
