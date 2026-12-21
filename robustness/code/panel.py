"""Assemble the archived runs and check every paired endpoint. No simulation needed."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError('Run with assertions enabled.')

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'robustness' / 'results'
HAIRCUTS = {'mild': (0.132, 0.044), 'original': (0.138, 0.046), 'harsh': (0.144, 0.048)}


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def load_cases():
    """Return one row per clearing case, with the shared outcome and design columns."""
    base = read(ROOT / 'main_run' / 'main_dataset.csv')
    assert len(base) == 21000 and base.case_id.is_unique
    base['allocation_id'] = base.case_id
    base['case_id'] = 'original_' + base.allocation_id
    base['source'] = 'task8'
    base['shock'] = 'original'
    base['corporate_haircut'], base['mortgage_haircut'] = HAIRCUTS['original']
    # In the original random network, dominant_seller_core is a bank size flag.
    base['dominant_seller_large'] = base.dominant_seller_core
    base['dominant_seller_in_core'] = base.dominant_seller_core.where(base.topology != 'random')
    base['bank_shock_hash'] = base.bank_hash
    extra = []
    for path in sorted((RESULTS / 'cases').glob('*.csv.xz')):
        data = read(path)
        assert len(data) == 10500 and data.source.eq('task11').all()
        assert (data.topology + '_' + data.shock + '.csv.xz').eq(path.name).all()
        extra.append(data)
    assert len(extra) == 5
    fields = [f for f in extra[0] if f in base]
    panel = pd.concat([frame[fields] for frame in [base, *extra]], ignore_index=True)
    assert len(panel) == 73500 and panel.case_id.is_unique
    assert (panel.case_id == panel.shock + '_' + panel.allocation_id).all()
    assert panel.allocation_id.nunique() == panel.allocation_hash.nunique() == 31500
    assert panel.system_id.nunique() == 100 and panel.topology_hash.nunique() == 300
    assert panel.groupby('system_id').size().eq(735).all()
    assert panel.groupby('allocation_id').size().value_counts().to_dict() == {1: 10500, 3: 21000}
    assert panel.groupby('allocation_id')[['allocation_hash', 'topology_hash', 'hhi', 'gini']].nunique().eq(1).all().all()
    for level, (corp, mort) in HAIRCUTS.items():
        part = panel[panel.shock == level]
        assert part.corporate_haircut.eq(corp).all() and part.mortgage_haircut.eq(mort).all()
    assert (panel.primary_defaults + panel.contagious_defaults == panel.final_defaults).all()
    assert (panel.primary_defaults + panel.initially_solvent_banks == 100).all()
    np.testing.assert_allclose(panel.contagious_defaults / panel.initially_solvent_banks,
                               panel.contagious_default_rate, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(panel.unpaid_deposits_bn / panel.initially_solvent_deposits_bn,
                               panel.normalised_unpaid_deposits, rtol=1e-12, atol=1e-15)
    return panel


def check_pairs(panel):
    keys = ['topology', 'shock', 'system_id', 'start_id']
    end = panel[panel.successful_transfers == 20000]
    low = end[end.direction == 'decrease'].set_index(keys).sort_index()
    high = end[end.direction == 'increase'].set_index(keys).sort_index()
    assert len(low) == len(high) == 3500 and low.index.equals(high.index)
    assert (high.hhi > low.hhi).all() and (high.gini > low.gini).all()
    pairs = pd.DataFrame(index=high.index)
    for field, label, scale in [('hhi', 'hhi', 1), ('gini', 'gini', 1),
                                ('contagious_default_rate', 'default_percent', 100),
                                ('unpaid_deposits_bn', 'loss_million', 1000),
                                ('normalised_unpaid_deposits', 'loss_ppm', 1e6),
                                ('contagious_defaults', 'contagious_count', 1)]:
        pairs[label + '_low'] = low[field] * scale
        pairs[label + '_high'] = high[field] * scale
        if label == 'default_percent':
            assert high.initially_solvent_banks.equals(low.initially_solvent_banks)
            counts = high.contagious_defaults - low.contagious_defaults
            pairs['delta_default_pp'] = 100 * counts / high.initially_solvent_banks
        else:
            pairs['delta_' + label] = (high[field] - low[field]) * scale
    systems = pairs.groupby(level=keys[:-1]).mean()
    assert len(systems) == 700
    for frame, filename in [(pairs, 'endpoint_starts.csv'), (systems, 'endpoint_systems.csv')]:
        target = read(RESULTS / filename).set_index(frame.index.names).sort_index()
        pd.testing.assert_frame_equal(frame, target, check_dtype=False, check_exact=False,
                                      rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Save the common columns as a new CSV.')
    args = parser.parse_args()
    panel = load_cases()
    check_pairs(panel)
    print(panel.groupby(['topology', 'shock']).size().to_string())
    print('Verified 73,500 cases, 31,500 allocations, 3,500 starts and 700 system comparisons.')
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(args.out, index=False, mode='x')
