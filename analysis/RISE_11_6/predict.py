"""Task 11.6. Add two system controls to the original Task 9 regressions.

Run 'python predict.py replay' in this folder to use the included study inputs.
Use --cases path/to/main_dataset.csv to use the original Task 8 file directly.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / 'baseline' / 'results'
ORIGINAL_SHA = '9f557378cc0187348cc877e0eb39199d419305c4506155ed26f903682d8845a6'
EXTRACT_SHA = 'ffba2cd2260f44db09e3bee6ad4dfbb1e05d853f798097d013200ebaecf6cc8c'
CONTROLS_SHA = 'bae4d418988169b832f19c6d85b485609008bc75025b39a1d521c10ac51078e5'
DESIGNS = ('random', 'core_periphery')
TARGETS = {
    'contagious_default_rate': ('percentage points', 100.0, 1.0),
    'unpaid_deposits_bn': ('USD millions', 1000.0, np.inf),
    'normalised_unpaid_deposits': ('parts per million', 1e6, 1.0)
}
FAMILIES = ('linear', 'quadratic', 'cubic', 'spline')
FOLDS = range(5)
CONTROLS = ['primary_default_rate', 'system_car']
MEASURES = ('hhi', 'gini')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def study_data(path, control_path):
    blob = path.read_bytes()
    digest = sha(gzip.decompress(blob) if path.suffix == '.gz' else blob)
    require(digest in (ORIGINAL_SHA, EXTRACT_SHA), 'Expected archived Task 8 data or extract')
    require(sha(control_path.read_bytes()) == CONTROLS_SHA, 'Unexpected controls file')
    fields = ['case_id', 'system_id', 'topology', 'primary_defaults', *MEASURES, *TARGETS]
    data = pd.read_csv(path, usecols=fields)
    ctr = pd.read_csv(control_path).query("shock == 'original'").copy()
    require(len(ctr) == 100 and set(ctr.system_id) == set(range(100)), 'System coverage')
    require((ctr.fold == ctr.system_id % 5).all(), 'Unexpected control folds')
    require(len(data) == 21000 and data.case_id.is_unique, 'Allocation coverage')
    require(set(data.topology) == set(DESIGNS), 'Unexpected network')
    df = data.merge(ctr[['system_id', 'fold', *CONTROLS]], how='left',
                    on='system_id', sort=False, validate='many_to_one')
    require(not df.isna().any().any(), 'Missing allocation or control')
    require((df.primary_defaults / 100 == df.primary_default_rate).all(), 'Shock mismatch')
    require((df.groupby(['system_id', 'topology']).size() == 105).all(), 'Unbalanced sample')
    require(df.groupby('fold').system_id.nunique().to_dict() == {k: 20 for k in FOLDS},
            'Incorrect training groups')
    require((df.groupby('system_id')[CONTROLS].nunique() == 1).all().all(), 'Controls vary')
    original = pd.read_csv(INPUTS/'folds.csv').sort_values('system_id').reset_index(drop=True)
    now = df[['system_id', 'fold']].drop_duplicates().sort_values('system_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(original, now)
    return df, digest


def basis(tr, test, metric, use_controls):
    """Learn all transforms only from the current training split."""
    train, valid = [np.ones(len(tr))], [np.ones(len(test))]
    if use_controls:
        for field in CONTROLS:
            lo, hi = tr[field].min(), tr[field].max()
            require(hi > lo, 'Constant control')
            for src, dest in ((tr, train), (test, valid)):
                dest.append((src[field].to_numpy() - lo) / (hi-lo))
    if metric:
        lo, hi = tr[metric].min(), tr[metric].max()
        require(hi > lo, 'Constant concentration')
        z = (tr[metric].to_numpy() - lo) / (hi-lo)
        knots = np.quantile(z, [.25, .50, .75])
        for vec, dest in ((z, train), ((test[metric].to_numpy() - lo)/(hi-lo), valid)):
            dest.extend((vec, vec**2, vec**3))
            dest.extend(np.maximum(vec-k, 0)**3 for k in knots)
    return np.column_stack(train), np.column_stack(valid)


def fit(tr, test, metric=None, use_controls=True):
    """Simultaneous RHS columns are three separate OLS fits with the same design."""
    require(set(tr.system_id).isdisjoint(test.system_id), 'Train/validation overlap')
    x, v = basis(tr, test, metric, use_controls)
    target = tr[list(TARGETS)].to_numpy()
    widths = dict(zip(FAMILIES, (1, 2, 3, 6))) if metric else {'controls': 0}
    output = {}
    for name, width in widths.items():
        p = 1 + 2*int(use_controls) + width
        coef, _, rank, _ = np.linalg.lstsq(x[:, :p], target, rcond=None)
        require(rank == p, 'Rank deficient design')
        raw = v[:, :p] @ coef
        upper = np.array([r[2] for r in TARGETS.values()])
        pred = np.clip(raw, 0., upper)
        output[name] = pred, (pred != raw)
    return output


def evaluate(y, p, clipped, scale):
    error = p - y
    require(np.isfinite(error).all() and np.var(y)>0, 'Invalid score')
    return dict(mae=scale*np.abs(error).mean(),
                r2=1.0-np.mean(error**2)/np.var(y), clipped=int(clipped.sum()),
                observations=len(y))


def run(cases, controls, out):
    data, digest = study_data(cases, controls)
    scores, fold_scores, selections, predictions = [], [], [], []
    for network in DESIGNS:
        df = data[data.topology == network].reset_index(drop=True)
        y = df[list(TARGETS)].to_numpy()
        indices = df.fold.to_numpy()
        models = {}

        def record(name, family, loc, p, bad):
            key = name, family
            if key not in models:
                models[key] = np.full_like(y, np.nan), np.zeros_like(y, dtype=bool)
            require(np.isnan(models[key][0][loc]).all(), 'Duplicate prediction')
            models[key][0][loc] = p
            models[key][1][loc] = bad

        for fold in FOLDS:
            tr, te = df[df.fold != fold], df[df.fold == fold]
            loc = te.index.to_numpy()
            record('controls', 'controls', loc, *fit(tr, te)['controls'])
            for use_controls in (False, True):
                for metric in MEASURES:
                    model = ('controls_' if use_controls else '') + metric
                    validation = []
                    for inner in FOLDS:
                        if inner == fold:
                            continue
                        it, iv = tr[tr.fold != inner], tr[tr.fold == inner]
                        require(it.system_id.nunique()==60 and iv.system_id.nunique()==20,
                                'Inner split coverage')
                        fitted = fit(it, iv, metric, use_controls)
                        truth = iv[list(TARGETS)].to_numpy()
                        validation.append([np.abs(fitted[m][0]-truth).mean(axis=0)
                                           for m in FAMILIES])
                    inner_mae = np.mean(validation, axis=0)
                    tolerance = .01*tr[list(TARGETS)].mean().to_numpy()
                    allowed = inner_mae <= inner_mae.min(axis=0) + tolerance
                    choice = np.argmax(allowed, axis=0)  # first acceptable family
                    refit = fit(tr, te, metric, use_controls)
                    for family in FAMILIES:
                        record(model, family, loc, *refit[family])
                    selected = np.empty((len(te), len(TARGETS)))
                    clipped = np.empty_like(selected, dtype=bool)
                    for j, (target, (unit, scale, _)) in enumerate(TARGETS.items()):
                        family = FAMILIES[choice[j]]
                        selected[:,j] = refit[family][0][:,j]
                        clipped[:,j] = refit[family][1][:,j]
                        selections.append(dict(topology=network, outcome=target, model=model,
                            fold=fold, selected=family, mae_unit=unit, tolerance=tolerance[j]*scale,
                            **dict(zip(FAMILIES, inner_mae[:,j]*scale))))
                    record(model, 'nested', loc, selected, clipped)

        for j, (target, (unit, scale, _)) in enumerate(TARGETS.items()):
            sub = df[['case_id','system_id','fold','topology']].copy()
            sub['outcome'] = target
            sub['actual'] = y[:,j]
            for (model, family), (p, bad) in models.items():
                key = dict(topology=network, outcome=target, model=model, family=family, mae_unit=unit)
                scores.append(dict(**key, **evaluate(y[:,j], p[:,j], bad[:,j], scale)))
                for f in FOLDS:
                    k = indices == f
                    fold_scores.append(dict(**key, fold=f,
                        **evaluate(y[k,j], p[k,j], bad[k,j], scale)))
                sub[model if family in ('controls','nested') else model+'_'+family] = p[:,j]
            predictions.append(sub)

    perf = pd.DataFrame(scores)
    comparison = []
    for (topology, outcome), block in perf.groupby(['topology','outcome'],sort=False):
        chosen = block[block.family.isin(['controls','nested'])].set_index('model')
        base = chosen.loc['controls']
        for m in MEASURES:
            full, only = chosen.loc['controls_'+m], chosen.loc[m]
            comparison.append(dict(topology=topology, outcome=outcome, metric=m,
                mae_unit=base.mae_unit, controls_r2=base.r2, augmented_r2=full.r2,
                delta_r2=full.r2-base.r2, controls_mae=base.mae, augmented_mae=full.mae,
                delta_mae=full.mae-base.mae, index_alone_r2=only.r2, index_alone_mae=only.mae))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('incremental',comparison),('scores',scores),('fold_scores',fold_scores),
                       ('selection',selections)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'), index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out/'predictions.csv.gz', index=False,
             compression={'method':'gzip', 'compresslevel':4, 'mtime':0})
    report = dict(input_sha256_uncompressed=digest, original_sha256=ORIGINAL_SHA,
                  controls_sha256=CONTROLS_SHA, systems=100, original_shock_cases=len(data),
                  design_specific_rows=10500, outer_folds=5, systems_per_test_fold=20,
                  outer_training_systems=80, inner_training_systems=60,
                  inner_validation_systems=20, selection_count=len(selections),
                  versions={'Python':platform.python_version(), 'NumPy':np.__version__,
                            'pandas':pd.__version__})
    (out/'run.json').write_text(json.dumps(report,indent=2)+'\n')
    print(pd.DataFrame(comparison).round(7).to_string(index=False))
    print(pd.DataFrame(selections).groupby(['model','selected']).size())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--cases', type=Path, default=HERE.parents[1]/'main_run'/'main_dataset.csv')
    cli.add_argument('--controls', type=Path, default=HERE/'controls'/'data'/'controls.csv')
    args = cli.parse_args()
    run(args.cases, args.controls, args.output)
