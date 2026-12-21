# CDS seller concentration and financial contagion

How does concentrating credit default swap (CDS) obligations among sellers affect bank defaults and unpaid deposits after a credit shock?

This repository contains the simulation, data and analysis for a study of 100 banking systems with 100 banks each. The main experiment compares a random CDS network with a core–periphery network whose core consists of the 20 largest banks. Within each comparison, the insured loans, balance sheets, total coverage and initial shock stay fixed as protection moves between sellers.

## What changed at higher concentration?

Each entry is the mean difference between the concentrating and equalising endpoints under the original shock. Five paired starts are averaged within each system, then the 100 systems receive equal weight. Both outcomes cover banks that were solvent immediately after the external shock.

| Network | Contagious default rate, percentage points | Unpaid deposits, USD millions |
|---|---:|---:|
| Random | −0.247 | +10.833 |
| Large-bank core | −2.049 | −1.699 |

The default rate counts banks. Unpaid deposits also depend on the deposits held by those banks and the fraction left unpaid. The [loss decomposition](analysis/RISE_11_5/) explains why the two measures moved in opposite directions in the random network.

When the 20 core banks were selected at random, the mean change in unpaid deposits was **+USD 14.540 million**. This sensitivity check shows how the result depends on core membership. The [full comparisons](robustness/results/summary.csv) also report both main networks under milder and harsher shocks. These are simulated endpoint differences, and the networks can reach different levels of concentration.

## Data and results

| Experiment | Clearing cases | Data |
|---|---:|---|
| Main experiment, two networks at the original shock | 21,000 | [Original CSV](main_run/main_dataset.csv) · [Variable definitions](DATA_DICTIONARY.md) |
| Milder and harsher shocks on the same allocations | 42,000 | [Four case files](robustness/results/cases/) |
| Randomly selected core at the original shock | 10,500 | [Case file](robustness/results/cases/random_core_original.csv.xz) · [Core membership](robustness/results/core_draws.csv) |

The 73,500 clearing cases use 31,500 distinct allocations. The additional shocks reuse the original allocations. Each banking system is one independent unit. The random core is a separate sensitivity check and is excluded from the main predictive comparison.

- [Original analysis](analysis/baseline/) covers concentration, contagion and prediction using the Herfindahl–Hirschman index and Gini coefficient.
- [Robustness checks](robustness/) describe the seven combinations of network and shock and how to read the compressed case files.
- [Further analysis](analysis/) covers seller exposure relative to equity, unpaid deposits, controlled regressions and paired comparisons.
- [Numerical verification](verification/) checks transfer paths, bank defaults, unpaid deposits and held-out predictions.

## Reproduce the results

For the analysis and sensitivity checks, use Python 3.12 with assertions enabled in a fresh virtual environment. From the repository root, run

```sh
python -m pip install -r analysis/requirements.txt
python robustness/code/panel.py
```

The second command checks the stored cases against all paired endpoints. Add `--out robustness/work/panel.csv` to export the combined data. Follow the [analysis instructions](analysis/README.md) to reproduce 31 result tables. The [simulation instructions](robustness/README.md) regenerate the larger contract arrays and bank recoveries locally.

The [original Task 8 instructions](TASK_8_README.md) describe the baseline run and its separate software environment. The original simulator, data and validation records are unchanged. The archive extraction instructions there apply to the original standalone release.
