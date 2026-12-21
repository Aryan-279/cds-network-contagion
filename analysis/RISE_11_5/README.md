# Task 11.5 · Why did mean unpaid deposits rise in the random network?

20 December 2026 · Original shock

In the random CDS network, the mean loss rose from USD 4.898 million to USD 15.731 million at the more concentrated endpoint. The banks that defaulted through contagion held fewer deposits on average, and fewer such defaults occurred. The fraction of their aggregate deposits left unpaid rose from 0.0906% to 0.3374%. Its USD 12.419 million contribution outweighed the combined USD 1.586 million reduction attributable to the other two factors.

## Change in mean unpaid deposits

Each entry is in USD millions per allocation. A positive value increases the difference between the concentrating and equalising endpoints.

| CDS network | Number of contagious defaults | Deposits per failed bank | Fraction unpaid | Total change |
|---|---:|---:|---:|---:|
| Random | −0.956 | −0.630 | +12.419 | +10.833 |
| Large-bank core | −4.865 | +4.543 | −1.376 | −1.699 |
| Randomly selected core | −2.499 | −2.135 | +19.173 | +14.540 |

Totals use unrounded values. Rounding each component separately can change the displayed sum by USD 0.001 million.

The randomly selected core shows the same pattern of signs as the random network. In the large-bank core, the fall in the number of defaults and the lower unpaid fraction together outweighed an increase in deposits per failed bank. These are accounting contributions. They cannot establish why recoveries changed. The set of banks that defaulted can differ across endpoints.

## Underlying factors

| CDS network | Mean defaults | Mean deposits per failed bank, USD bn | Deposit-weighted unpaid fraction | Mean unpaid deposits, USD m |
|---|---:|---:|---:|---:|
| Random | 2.362 → 2.160 | 2.290 → 2.159 | 0.0906% → 0.3374% | 4.898 → 15.731 |
| Large-bank core | 2.220 → 0.570 | 2.438 → 7.650 | 0.0712% → 0.0494% | 3.855 → 2.156 |
| Randomly selected core | 2.358 → 1.970 | 2.583 → 2.215 | 0.0889% → 0.4574% | 5.417 → 19.957 |

Each row compares the two endpoints after 20,000 accepted transfers per branch, with the original corporate and mortgage haircuts of 13.8% and 4.6%. Each design uses the same 100 systems with five matched starts per system. The system is the independent unit.

Count a bank only if it survived the external shock and defaulted during clearing. For each network and endpoint separately, pool the 500 allocations. Let F be the total count of these failures, B the total deposits at those banks and L the amount left unpaid. A bank contributes once for every allocation in which it meets the condition. Use the factors

- N = F / 500, the mean number of contagious defaults per allocation.
- D = B / F, mean deposits per failure.
- U = L / B, the fraction of deposits left unpaid at these banks.

Then N × D × U = L / 500 exactly. All zero-failure allocations enter the denominator of N and add zero to the totals. The ratios D and U are defined at the pooled level. This avoids assigning a recovery rate to a nonexistent failure. U has a narrower denominator than the manuscript's loss measure normalised by deposits at all initially solvent banks. The decomposition applies to the difference in mean dollar losses. It describes the pooled change and gives no distribution of contributions across systems.

## Allocating the change

For each of the six orders of N, D and U, begin at the low-concentration values. Replace one factor at a time with its high-concentration value and record the change in the product after each replacement. Each factor's Shapley contribution is the arithmetic mean of its six recorded changes. The intermediate combinations are hypothetical. The calculation assigns no chronological sequence to the simulated events.

As a check, for any factor x and the other two factors y and z, the contribution equals

    (x1 − x0) × (2 y0 z0 + y0 z1 + y1 z0 + 2 y1 z1) / 6

Here 0 and 1 denote the low and high endpoints. For a product of three factors, averaging over orders gives the same contributions as integrating along the straight line between endpoints. See Yi Sun and Mukund Sundararajan (2011), [Axiomatic Attribution for Multilinear Functions](https://arxiv.org/pdf/1102.0989#page=13), Theorem 4.1 and Example 4.2 in the [full paper](https://arxiv.org/abs/1102.0989).

## Reproduction

Run the following in the RISE_11_5 directory. The decomposition uses the Python standard library. The release was tested with Python 3.12.16.

```sh
python decompose.py inputs replay
```

- [Mean contributions](results/contributions.csv) gives the three splits and the original dollar changes.
- [Six orders](results/all_orders.csv) gives 18 calculations. In the order column, NDU means replacing first the count, then deposits per failure, then the unpaid fraction.
- [Checks](results/checks.json) records the checks on the 3,000 endpoints, the agreement of both formulas, sign reversal, reconciliation to original paired results and input hashes. Exact checks use the stored decimal factors as rational numbers. Comparisons to separately rounded source data allow small floating-point differences.
- [Endpoint records](inputs/endpoints.csv), [factor values](inputs/factors.csv), [changes](inputs/changes.csv), [zero counts](inputs/zero_checks.csv) and [aggregation checks](inputs/checks.json) are the verified Task 11.5.1 inputs. Monetary fields in the CSV files use USD millions, and fractions use a scale of 0 to 1. Network identifiers are random, core_periphery for the large-bank core and random_core for the randomly selected core.

To rebuild the factors from individual bank records, first follow the [simulation replay](../../robustness/README.md). The aggregation step requires NumPy 2.3.5.

```sh
python aggregate.py ../../robustness/work/run rebuilt
python decompose.py rebuilt replay_from_banks
```
