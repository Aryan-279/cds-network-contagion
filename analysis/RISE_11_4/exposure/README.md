# Seller exposure relative to initial equity

Task 11.4.1 · 19 December 2026 · RISE

For each allocation, divide gross CDS protection sold by the seller's initial equity, then average these ratios equally over active sellers. The score is in multiples of equity. For example, a seller with a score of 4 has written four dollars of notional for each dollar of initial equity. Only a fraction of the notional may become payable. The system score is an average of individual ratios and cannot be interpreted as the ratio of total protection to total equity.

Eisfeldt, Herskovic, Rajan and Siriwardane, [OTC Intermediaries](https://www.financialresearch.gov/working-papers/files/OFRwp-18-05_OTC-Intermediaries.pdf), revised May 2021, equation (20) and the following paragraph, scale dealers’ net CDS exposure by market capitalisation and average across dealers. The simulation uses gross selling obligations and initial book equity. This change reflects the experiment's allocation of protection-selling obligations.

An active seller has strictly positive gross notional. All positive amounts are included. Across the 300 networks, between 98 and 100 banks were active. Seller identities stayed fixed within each network. All 100 banks in each system had positive initial equity. The score is calculated once per allocation before the shock. This gives 31,500 distinct observations joined by allocation_id to the 73,500 clearing cases.

## Paired endpoints

| Network | Equalising | Concentrating | Mean change | Systems with a decrease |
|---|---:|---:|---:|---:|
| Random | 12.97 | 13.43 | +0.46 | 48 of 100 |
| Large-bank core | 12.77 | 3.52 | −9.24 | 100 of 100 |
| Randomly selected core | 12.98 | 14.08 | +1.11 | 46 of 100 |

Each comparison pairs the 20,000-transfer endpoints of the same start. The change is the concentrating endpoint minus the equalising endpoint, calculated before rounding. Average the five differences within a system, then weight the 100 systems equally. A decline in the score means that the reallocation reduced exposure relative to equity on average. Some individual sellers may have taken on much larger positions.

Moving an amount d from seller u to seller v changes the score by d times (1/E_v − 1/E_u) divided by the number of active sellers, where E is initial equity. A transfer to a bank with greater equity decreases the score. This calculation uses absolute equity, so it does not establish a difference in regulatory capital adequacy. It also does not identify the causal mechanism of default or depositor losses.

## Reproduction

Use Python 3.12 and NumPy 2.3.5. After the [simulation replay](../../../robustness/README.md), run these commands from this folder.

```sh
python exposure.py ../../../robustness/work/run reproduced
python check.py ../../../robustness/work/run reproduced
```

The data directory contains [31,500 mean exposures by allocation](data/allocations.csv.xz) in an XZ-compressed CSV, 1,500 paired starts, 300 system contrasts and three network summaries. The labels low and high refer to seller concentration. Join to the Task 11.3 system comparisons using topology and system_id, retaining a separate shock label for each outcome. Each system is one independent unit. The three shocks reuse an exposure measure wherever the allocation is the same.

The replay writes the same allocation table as an uncompressed CSV. The calculation checks all allocation IDs, archived total notional, strictly positive equity, and fixed active membership. The independent check recomputes each score using notional shares and reciprocal equity. The largest discrepancy was below 2 × 10⁻¹⁴. The parent folder contains the matched analysis of exposure and contagion.
