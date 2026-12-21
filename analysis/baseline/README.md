# Original concentration and contagion analysis

The [original experiment](../../main_run/main_dataset.csv) compares two CDS networks on the same 100 banking systems. Each system contributes five starts and 21 retained allocations per start for each network. The [reference tables](results/) contain the original Task 9 results.

- [Endpoint differences](results/endpoints.csv) compare the concentrating and equalising endpoints within each network. [Paired network comparisons](results/paired_topology.csv) use matched banking systems.
- [Within-system correlations](results/within_summary.csv) and [pooled correlations](results/pooled_correlations.csv) describe different sources of variation.
- [Regression scores](results/regression.csv), [model selection](results/selection.csv) and [fold membership](results/folds.csv) describe prediction on unseen banking systems. All observations from a system use the same fold.

Run from the repository root in the analysis environment.

```sh
python analysis/baseline/reproduce.py main_run/main_dataset.csv --out analysis/replay/baseline
```

The script verifies the input hash and generates all 19 reference tables and an audit record. It also builds `oof_predictions.csv.gz` with individual held-out predictions. The reference run used Python 3.13.5. Small floating-point differences can occur across numerical libraries. For example, the largest absolute difference across these tables in the Python 3.12.16 replay was below 7 × 10⁻¹². The original reference tables are retained unchanged.
