"""Independent checks of the stored predictions and scoring for Task 11.6.

Optional --archive points to the unmodified Task_9_Reproduced.zip.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FAMILIES = ['linear', 'quadratic', 'cubic', 'spline']
UNITS = {'contagious_default_rate': 100., 'unpaid_deposits_bn': 1000.,
         'normalised_unpaid_deposits': 1e6}
EDGES = np.array([1., np.inf, 1.])
CHECKS = {}


def same(name, a, b, tol=1e-10):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f'{name} incompatible shapes {a.shape} and {b.shape}')
    error = np.max(np.abs(a - b))
    if not error <= tol:
        raise ValueError(f'{name} discrepancy {error} exceeds {tol}')
    CHECKS[name] = max(CHECKS.get(name, 0.), float(error))


def csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def qr(train, valid, model):
    """Use centred predictors and a QR solve, independent of the main least squares code."""
    x = np.ones((len(train),1))
    v = np.ones((len(valid),1))
    for field in (['primary_default_rate','system_car'] if 'controls' in model else []):
        mean, sd = train[field].mean(), train[field].std()
        x = np.column_stack((x, (train[field]-mean)/sd))
        v = np.column_stack((v, (valid[field]-mean)/sd))
    if model == 'controls':
        widths = [3]
    else:
        metric = model.split('_')[-1]
        mean, sd = train[metric].mean(), train[metric].std()
        z = (train[metric].values-mean)/sd
        zz = (valid[metric].values-mean)/sd
        knots = np.percentile(z, [25,50,75])

        def expand(mat, values):
            pieces = [np.where(values>k, (values-k)**3, 0.) for k in knots]
            return np.column_stack((mat, values, values**2, values**3, *pieces))

        widths = [x.shape[1]+d for d in (1,2,3,6)]
        x, v = expand(x, z), expand(v, zz)
    q, r = np.linalg.qr(x, mode='reduced')
    qty = q.T @ train[list(UNITS)].values
    fitted = []
    for k in widths:
        b = np.linalg.solve(r[:k,:k], qty[:k])
        fitted.append(v[:,:k] @ b)
    return np.stack(fitted)


def check_task9(base, pred, sel, scores, archive):
    n = 0
    ref = csv(base/'regression.csv')
    before = csv(base/'selection.csv')
    for metric in ('hhi','gini'):
        for _, row in before[before.metric==metric].iterrows():
            i = (row.topology, row.outcome, metric, row.fold)
            now = sel.loc[i]
            assert now.selected == row.selected
            same('original_inner_mae', row[FAMILIES].astype(float),
                 now[FAMILIES].astype(float)/UNITS[row.outcome])
        for _, row in ref[(ref.metric==metric) & ref.model.isin(FAMILIES+['nested'])].iterrows():
            now = scores.loc[(row.topology,row.outcome,metric,row.model)]
            same('original_pooled_r2', now.r2, row.r2)
            same('original_pooled_mae', now.mae/UNITS[row.outcome], row.mae)
            n += 1
    assert n == 60
    report = dict(archived_model_rows_compared=n, archived_selection_rows_compared=len(before))
    if archive:
        report['original_zip_sha256'] = hashlib.sha256(archive.read_bytes()).hexdigest()
        with ZipFile(archive) as z:
            for name in ('folds.csv','selection.csv','regression.csv'):
                assert z.read(name) == (base/name).read_bytes()
            original = pd.read_csv(io.BytesIO(z.read('oof_predictions.csv.gz')),
                                   compression='gzip',float_precision='round_trip')
        assert len(original)==126000
        key = ['case_id','system_id','fold','topology','outcome']
        for metric in ('hhi','gini'):
            a = original[original.metric==metric].set_index(key).sort_index()
            b = pred.set_index(key).sort_index()
            assert a.index.equals(b.index) and a.index.is_unique
            same('archived_actuals', a.actual, b.actual)
            for name in FAMILIES+['nested']:
                column = metric if name=='nested' else metric+'_'+name
                same('archived_predictions', a[name], b[column])
        report['archived_individual_predictions_compared'] = len(original)*5
    return report


def verify(output, archive):
    if not __debug__:
        raise ValueError('Run without -O to enable all checks')
    inputs = HERE.parent/'baseline'/'results'
    data = pd.read_csv(HERE.parents[1]/'main_run'/'main_dataset.csv')
    ctrl = pd.read_csv(HERE/'controls/data/controls.csv')
    ctrl = ctrl.loc[ctrl.shock=='original'].set_index('system_id')
    data = data.join(ctrl[['primary_default_rate','system_car']],on='system_id',validate='m:1')
    data['fold'] = data.system_id % 5
    assert data.case_id.is_unique and len(data)==21000
    pred = csv(output/'predictions.csv.gz')
    assert len(pred)==63000 and not pred.isna().any().any()
    keys = ['topology','outcome','model']
    sel = csv(output/'selection.csv').set_index(keys+['fold']).sort_index()
    scores = csv(output/'scores.csv').set_index(keys+['family']).sort_index()
    fold = csv(output/'fold_scores.csv').set_index(keys+['family','fold']).sort_index()
    deltas = csv(output/'incremental.csv').set_index(['topology','outcome','metric'])
    assert (len(sel),len(scores),len(fold),len(deltas))==(120,126,630,12)
    report = check_task9(inputs, pred, sel, scores, archive)
    comparisons = []
    scales = np.array(list(UNITS.values()))
    for t, sample in data.groupby('topology'):
        actual = sample[list(UNITS)].values
        saved = []
        for target in UNITS:
            sub = pred[(pred.topology==t)&(pred.outcome==target)]
            rows = sub.set_index('case_id').loc[sample.case_id]
            assert len(rows)==10500 and rows.index.is_unique
            assert (rows.system_id.values==sample.system_id.values).all()
            assert (rows.fold.values==sample.fold.values).all()
            same('outcome_alignment',rows.actual,sample[target])
            saved.append(rows)
        for model in ('controls','hhi','gini','controls_hhi','controls_gini'):
            names = ['controls'] if model=='controls' else FAMILIES+['nested']
            for outer in range(5):
                train = sample.loc[sample.fold!=outer]
                test = sample.loc[sample.fold==outer]
                assert train.system_id.nunique()==80 and test.system_id.nunique()==20
                assert set(train.system_id).isdisjoint(test.system_id)
                raw = qr(train,test,model)
                choices = []
                if model!='controls':
                    inner = []
                    for f in set(range(5))-{outer}:
                        a, b = train.loc[train.fold!=f],train.loc[train.fold==f]
                        fit = np.clip(qr(a,b,model),0.,EDGES)
                        inner.append(np.mean(np.abs(fit - b[list(UNITS)].values),axis=1))
                    err = np.mean(inner, axis=0)
                    for j, target in enumerate(UNITS):
                        rec = sel.loc[(t,target,model,outer)]
                        threshold = train[target].mean()/100
                        same('inner_mae_in_reporting_units',rec[FAMILIES].astype(float),
                             err[:,j]*scales[j],tol=1e-8)
                        same('tolerance',rec.tolerance,threshold*scales[j])
                        chosen = int(np.where(err[:,j] <= err[:,j].min()+threshold)[0][0])
                        assert FAMILIES[chosen]==rec.selected
                        choices.append(chosen)
                for j,target in enumerate(UNITS):
                    for k,name in enumerate(names):
                        column = model if name in ('nested','controls') else model+'_'+name
                        candidate = raw[choices[j] if name=='nested' else k,:,j]
                        values = np.clip(candidate,0.,EDGES[j])
                        same('qr_predictions',values,saved[j][column].to_numpy()[sample.fold==outer])
                        ref = fold.loc[(t,target,model,name,outer)]
                        assert np.count_nonzero(values!=candidate)==ref.clipped
            for j,target in enumerate(UNITS):
                for name in names:
                    col = model if name in ('nested','controls') else model+'_'+name
                    for f in [None,0,1,2,3,4]:
                        mask = (sample.fold==f).to_numpy() if f is not None else np.ones(len(sample),bool)
                        obs = actual[mask,j]
                        res = obs - saved[j][col].values[mask]
                        ratio = 1. - (res@res)/((obs-obs.mean())@(obs-obs.mean()))
                        key = t,target,model,name
                        ref = scores.loc[key] if f is None else fold.loc[(*key,f)]
                        same('r2_recalculated',ref.r2,ratio)
                        same('mae_recalculated',ref.mae,np.mean(np.abs(res))*scales[j])
                        assert len(obs)==ref.observations
                        if model.startswith('controls_') and name=='nested':
                            metric = model.split('_')[1]
                            key0 = (t,target,'controls','controls')
                            ctrl_ref = scores.loc[key0] if f is None else fold.loc[(*key0,f)]
                            dr, dm = ratio-ctrl_ref.r2, ref.mae-ctrl_ref.mae
                            if f is None:
                                row = deltas.loc[(t,target,metric)]
                                same('delta_r2',row.delta_r2,dr)
                                same('delta_mae',row.delta_mae,dm)
                            else:
                                comparisons.append(dict(topology=t,outcome=target,metric=metric,
                                    fold=f,delta_r2=ref.r2-ctrl_ref.r2,delta_mae=dm,mae_unit=ref.mae_unit))
    assert len(comparisons)==60
    pd.DataFrame(comparisons).to_csv(output/'fold_changes.csv',index=False)
    report.update(status='passed', selections_checked=len(sel), pooled_scores_checked=len(scores),
                  fold_scores_checked=len(fold), changes_checked=len(deltas),
                  selected_counts=sel.groupby('model').selected.value_counts().unstack(fill_value=0).to_dict(),
                  max_abs_differences=CHECKS)
    (output/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--archive', type=Path)
    args=p.parse_args()
    verify(args.output,args.archive)
