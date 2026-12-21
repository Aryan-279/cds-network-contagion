# Task 11.6 · Does seller concentration improve predictions for unseen systems?

20 December 2026

The original experiment contributed 21,000 allocations under the original shock, split equally between random and large-bank core CDS networks. Each network has 100 independent systems and 105 allocations per system. Using the original sample lets us compare these results directly with the prediction table in the submitted draft. The randomly selected core and the other two shocks belong to separate sensitivity exercises.

## Main result

For the large-bank core, adding Gini to the primary default rate and initial capital ratio raised out-of-sample R² for the contagious default rate from 0.1075 to 0.2194. Mean absolute error fell from 1.559 to 1.449 percentage points, a reduction of 7.1%. HHI yielded a similar reduction. Each index improved both scores in all five test groups.

In the random network, the two indices added little to predictions of default rates. For either index, R² rose slightly in four test groups. One larger decline outweighed those gains in the pooled score. For unpaid deposits, both indices improved the pooled scores in both networks. The gains were larger in the random network. There, Gini gave a slightly higher R², while HHI gave a lower mean absolute error.

Differences between systems accounted for 82.0% of default-rate variation in the random network and 61.6% in the large-bank core in the original analysis. The two controls capture only some of those differences. The variance split uses observed system means. Predicting another system requires learning from characteristics available before clearing. The gains measure predictive information conditional on these two controls and this shock. They do not isolate a causal effect.

## Prediction scores

The controls are the primary default rate and the aggregate initial capital ratio. Each augmented model adds one concentration index, fitted separately. Positive changes in R² and negative changes in mean absolute error (MAE) indicate better predictions. Differences are calculated before rounding.

### Out-of-sample R²

| Network | Outcome | Controls | With HHI | Change | With Gini | Change |
|---|---|---:|---:|---:|---:|---:|
| Random | Default rate | 0.1217 | 0.1204 | −0.0013 | 0.1204 | −0.0013 |
| Large-bank core | Default rate | 0.1075 | 0.2128 | +0.1053 | 0.2194 | +0.1119 |
| Random | Unpaid deposits | 0.0597 | 0.1191 | +0.0595 | 0.1216 | +0.0620 |
| Large-bank core | Unpaid deposits | 0.0785 | 0.0870 | +0.0085 | 0.0916 | +0.0131 |
| Random | Normalised losses | 0.0698 | 0.1251 | +0.0553 | 0.1276 | +0.0578 |
| Large-bank core | Normalised losses | 0.0861 | 0.0936 | +0.0075 | 0.0979 | +0.0118 |

### Mean absolute error

| Network | Outcome and unit | Controls | With HHI | Change | With Gini | Change |
|---|---|---:|---:|---:|---:|---:|
| Random | Default rate, percentage points | 1.9879 | 1.9919 | +0.0040 | 1.9903 | +0.0025 |
| Large-bank core | Default rate, percentage points | 1.5589 | 1.4505 | −0.1083 | 1.4486 | −0.1102 |
| Random | Unpaid deposits, USD millions | 8.5171 | 8.3027 | −0.2145 | 8.3485 | −0.1686 |
| Large-bank core | Unpaid deposits, USD millions | 3.2867 | 3.2360 | −0.0507 | 3.2228 | −0.0639 |
| Random | Normalised losses, parts per million | 12.4429 | 12.1377 | −0.3052 | 12.1990 | −0.2439 |
| Large-bank core | Normalised losses, parts per million | 4.7980 | 4.7323 | −0.0657 | 4.7152 | −0.0828 |

All outcomes refer to banks that survived the external shock. Normalised losses divide unpaid deposits by total deposits at those banks.

## Method

1. Use the primary default rate after the corporate and mortgage haircuts of 13.8% and 4.6%. Compute the capital ratio as the sum of initial equity divided by the sum of risk-weighted assets. The [control notes](controls/README.md) document the IMF aggregation precedent and the simulated inputs. All allocations for a system share these two values.
2. Fit ordinary least squares separately for each network and outcome. The controls-only model has an intercept and two linear terms. The augmented models keep both terms and add a function of HHI or Gini. The original concentration-only models are also reproduced. Each model is refitted on its own training data.
3. Assign the 100 systems to their original five folds by system ID modulo five. Each outer split trains on 80 systems and tests on 20 unseen systems. In each of four inner splits, 60 systems train and 20 validate. No allocation from a held-out system enters training.
4. Consider a linear, quadratic or cubic polynomial and a cubic regression spline. Estimate min–max scaling and the spline's three quartile knots using each training split alone. Clip negative predictions to zero and cap predicted rates and fractions at one before scoring. The CSV scores report how many predictions needed clipping.
5. Average the four inner MAEs. Select the simplest family within 0.01 times the outer training mean of the outcome above the minimum MAE. Refit it on all 80 training systems, then evaluate on the remaining 20. This matches the original selection rule.
6. Pool the held-out predictions for each network and outcome before scoring. R² equals one minus the sum of squared errors divided by the sum of squared deviations from the full observed mean. Per-fold R² uses that fold's mean. Each reported change subtracts the controls-only score from the augmented score.

All 60 controlled selections retained a linear concentration term. Linear had the smallest inner MAE in 17 of those 60 selections and fell within the original tolerance in the other 43. All 60 concentration-only selections also retained linear terms. The original fixed quadratic Gini result of R² = 0.10134 for the large-bank core remains valid. The corresponding selected model without controls scored 0.10121, and the selected model with controls scored 0.21937. Avoid using the outer test scores to choose another family after the fact.

## Files and verification

- [Incremental performance](results/incremental.csv) contains all 12 comparisons, including each concentration index alone. The default rate uses percentage points, absolute loss uses USD millions and normalised loss uses parts per million for MAE.
- [Pooled scores](results/scores.csv) and [test-group scores](results/fold_scores.csv) distinguish fixed families and the selection procedure, called nested in the data. [Test-group changes](results/fold_changes.csv) shows how each comparison varies across the five splits.
- [Model choices](results/selection.csv) lists all four inner validation errors and their selection tolerance. The regenerated predictions.csv.gz file contains 63,000 rows, one per case and outcome. Unsuffixed model columns contain predictions after model selection. The predictions and actuals use the original fractions and USD billions.
- [Run details](results/run.json) and [verification](results/verification.json) document the software, checksums and accuracy. A separate QR calculation with centred, standardised predictors verified the selected families and predictions. Both the compact extract and the full original CSV produced identical scores. All 630,000 archived predictions for the four fixed families and the selected concentration-only models matched within 4.4 × 10⁻¹² in source units.
- The scripts use the original [Task 8 data](../../main_run/main_dataset.csv) and [Task 9 reference tables](../baseline/results/). The [controls folder](controls/) contains the code for regenerating both controls.

## Reproduction

Use Python 3.12 and the packages in requirements.txt. From the analysis/RISE_11_6 folder run

```sh
python predict.py replay
python verify.py replay
```

To compare every original prediction as well, give the second command the optional arguments `--archive path/to/Task_9_Reproduced.zip`. The full original dataset is used by default. No external archive is necessary for the ordinary replay. The controls can also be regenerated from the bank records generated by the [simulation](../../robustness/README.md) with `python controls/controls.py ../../robustness/work/run rebuilt_controls` and passed to the first command with `--controls rebuilt_controls/controls.csv`.

