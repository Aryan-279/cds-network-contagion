# Reproducing the analysis

Run the commands below from the repository root with Python 3.12.16 and assertions enabled. They read the archived inputs, leaving the reference tables in place. Use a fresh output directory for each run. On Linux or macOS, these commands create a separate environment.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python robustness/code/panel.py
python analysis/baseline/reproduce.py main_run/main_dataset.csv --out analysis/replay/baseline
python analysis/RISE_11_4/correlations.py robustness/results analysis/RISE_11_4/exposure/data analysis/replay/sellers
python analysis/RISE_11_5/decompose.py analysis/RISE_11_5/inputs analysis/replay/losses
python analysis/RISE_11_6/predict.py analysis/replay/prediction
python analysis/RISE_11_6/verify.py analysis/replay/prediction
python analysis/RISE_11_7/paired.py main_run/main_dataset.csv robustness/results analysis/replay/medians
python analysis/check_tables.py
```

The last command compares each generated table with its archived counterpart. The two prediction scripts generate individual held-out predictions locally. Each system stays in the same fold across allocations. See the [original analysis](baseline/) for units and the reference sample.

| Analysis | Input | Output |
|---|---|---|
| [Seller exposure](RISE_11_4/) | Gross notional sold relative to initial equity | [Rank correlations](RISE_11_4/results/spearman.csv) |
| [Unpaid deposits](RISE_11_5/) | Default counts, deposits and unpaid fraction | [Contributions averaged over all six orders](RISE_11_5/results/contributions.csv) |
| [Controlled regressions](RISE_11_6/) | Original observations, primary default rate and aggregate capital adequacy | [Change in predictive performance](RISE_11_6/results/incremental.csv) |
| [Paired comparisons](RISE_11_7/) | Endpoints matched within each system | [Means, medians and signs](RISE_11_7/results/paired_summary.csv) |

The [simulation replay](../robustness/README.md) regenerates the individual bank records under `robustness/work/run`. The instructions in each analysis folder describe how to rebuild the inputs from those records.
