# Do changes in seller exposure track changes in contagion?

19 December 2026 · Task 11.4

The mean exposure ratio fell in every large-bank core system when the five starts were averaged. The size of that fall was only weakly associated with the size of the change in either outcome. The average reduction in exposure therefore offers limited evidence for the proposed explanation of the lower default rate and unpaid deposits in this design.

## Original shock results

The entries are Spearman rank correlations between paired changes, with 100 independent banking systems per network design. Each column compares the change in the exposure measure with one change in contagion.

| CDS network | Contagious default rate | Unpaid deposits at initially solvent banks |
|---|---:|---:|
| Random | 0.360 | 0.325 |
| Large-bank core | 0.101 | 0.158 |
| Randomly selected core | 0.373 | 0.257 |

A positive coefficient means that systems with larger signed exposure changes tended to have larger signed outcome changes. Two decreases can also contribute to a positive correlation. A correlation of 0.360 does not imply a 36% change in defaults.

In the large-bank core, the default rate fell in 83 systems, rose in 6 and remained unchanged in 11. Unpaid deposits fell in 70, rose in 21 and stayed unchanged in 9. Knowing that both exposure and contagion often fell does not tell us whether they fell most in the same systems. These results concern the ordering of the changes. The comparisons are descriptive and do not identify how much of the outcome is caused by bank size, capital, connectivity or concentration. No significance test or comparison of the differences between correlation coefficients was undertaken.

## Method

1. Use the original corporate and mortgage haircuts of 13.8% and 4.6%. All three designs share the same 100 banking systems. The two additional shocks belong to the separate sensitivity check.
2. At each allocation, calculate gross CDS protection sold divided by initial book equity for every active seller, then take the arithmetic mean over those sellers. All strictly positive positions are included. For exposure definitions and checks see [the calculation notes](exposure/README.md).
3. For each start subtract the equalising endpoint from the concentrating endpoint after 20,000 accepted transfers on each branch. Perform the same subtraction for exposure, the contagious default rate and unpaid deposits. The two contagion outcomes refer to banks solvent immediately after the external shock. Average the five paired differences in each system. Because the denominator is common across starts, aggregating integer changes in default counts before dividing by five times that denominator preserves exact ties.
4. Within each network design, rank the 100 signed exposure changes and rank each outcome change. Use the average of occupied ranks for ties. Calculate Spearman's rho separately for each outcome, retaining all zeros. The designs reuse systems and should not be pooled as 300 independent observations.

## Checks and files

- [Six coefficients](results/spearman.csv) includes sign counts and information on tied outcomes. All 100 exposure changes in each design had distinct ranks.
- [System changes and ranks](results/system_changes_and_ranks.csv) contains the 300 matched records. Rates are in percentage points, changes in unpaid deposits are in USD millions and exposure ratios are multiples of initial equity.
- [Calculation checks](results/checks.json) records the input hashes and versions. The scripts compare Spearman's rho with a separate calculation using pairwise rank counts and exact fractions for changes in default rates.
- [Bank-level verification](results/bank_level_check.json) covers 300,000 bank observations at the 3,000 endpoints. Reconstructing all six coefficients from balances, contracts aggregated by seller, recoveries and default indicators agreed with the first calculation to within 6 × 10⁻¹⁷.

## Reproduction

Use Python 3.12.16 and the versions in requirements.txt. Generate the bank records using the [simulation replay](../../robustness/README.md). Run the following commands inside RISE_11_4 to reproduce both the exposure measure and the correlations. The saved outputs remain separate.

```sh
python exposure/exposure.py ../../robustness/work/run replay/exposure
python exposure/check.py ../../robustness/work/run replay/exposure
python correlations.py ../../robustness/work/run replay/exposure replay/results
python verify.py ../../robustness/work/run replay/results --record
```
