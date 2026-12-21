"""Compare the numeric and categorical values in all 31 reference tables."""
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCES = {
    'baseline': ('baseline', 19),
    'RISE_11_4': ('sellers', 2),
    'RISE_11_5': ('losses', 2),
    'RISE_11_6': ('prediction', 5),
    'RISE_11_7': ('medians', 3),
}


def check(root):
    for folder, (target, count) in SOURCES.items():
        expected = sorted((HERE / folder / 'results').glob('*.csv'))
        if len(expected) != count:
            raise ValueError(f'Expected {count} CSV tables in {folder}')
        for path in expected:
            saved = pd.read_csv(path, float_precision='round_trip')
            replay = pd.read_csv(root / target / path.name, float_precision='round_trip')
            pd.testing.assert_frame_equal(saved, replay, obj=path.name,
                                          check_exact=False, atol=1e-10, rtol=1e-10)
        print(f'{target} passed ({count} tables)')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, default=HERE / 'replay')
    check(parser.parse_args().replay)
