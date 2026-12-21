# Numerical checks

These commands use the [analysis environment](../analysis/README.md) and run from the repository root. Leave Python assertions enabled. The clearing check also needs a C compiler on a 64-bit Linux system. It builds the shared library in a temporary directory and removes it on exit.

```sh
python verification/check_predictions.py
python verification/check_clearing.py
```

## Transfer paths and clearing

[defaults.csv.gz](defaults.csv.gz) contains the archived final default classifications for every clearing case. Read `default_flags` as a string to retain leading zeros. Its 100 characters correspond to bank IDs 0 through 99, with 1 for default and 0 for full payment. The `case_id` matches the [combined data](../robustness/code/panel.py).

The check uses the original banking system and topology generators and the recorded random stream keys. A separate [C implementation](probe.c) replays the transfers. It checks the proposal counts, full coverage, positive contract values and allocation hashes. It then solves for shortfalls from two starting points, zero and one, and compares the resulting bank classifications and unpaid deposits with the archived observations. The shortfall formulation uses full loan coverage to express lost receipts as the part of a CDS claim the seller fails to pay.

In the verification run, all 31,500 allocation hashes matched. Both starting points reproduced all 7,350,000 bank classifications across 73,500 clearing cases. The largest gap between the two computed recovery rates was 2.554 × 10⁻¹⁵. The largest absolute difference in total unpaid deposits from the archived value was below USD 0.046. These are numerical checks on the sampled systems. Agreement from two starting points does not establish uniqueness in general.

## Prediction

The independent QR calculation rebuilds the polynomial and spline bases in each training fold. It checks the held-out systems, 120 nested selections and 480 fixed-family fold scores for the original and augmented concentration models. The [full regression replay](../analysis/RISE_11_6/) also includes controls-only models, pooled scores and comparisons with the original experiment.

The [analysis replay](../analysis/README.md) includes a separate check of all 31 reference tables. Full transfer arrays, bank recovery matrices and individual predictions are generated locally from the documented inputs.
