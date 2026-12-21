# Task 11.7 · Paired medians and changes in unpaid deposits

20 December 2026

The original shock reduces corporate loans by 13.8% and mortgages by 4.6%. For each banking system, subtract unpaid deposits at the equalising endpoint from those at the concentrating endpoint for each of five matched starts. Both branches end after 20,000 accepted transfers. Average those five changes first. Each of the 100 systems then contributes one observation to the mean, median and counts below.

## Results under the original shock

All amounts are in millions of US dollars. The approximate 95% t intervals apply to the mean paired change.

| Network | Mean | Interval for mean | Median | Rose | Fell | Unchanged |
|---|---:|---:|---:|---:|---:|---:|
| Random | +10.833 | +7.458 to +14.209 | +3.317 | 75 | 19 | 6 |
| Large-bank core | −1.699 | −2.694 to −0.704 | −0.793 | 21 | 70 | 9 |

Both medians have the same sign as their respective means and smaller absolute magnitudes. A few large changes can affect a mean much more than a median. In the mild-shock extension, both medians were zero. Keep the finding about agreement in direction tied to the original shock.

## Separate comparison of network types

For each system, average all 105 allocations under each network design and subtract the large-bank core average from the random network average. Under the original shock, the mean difference in unpaid deposits was +5.138 million, with an approximate 95% interval of +3.454 to +6.823 million. The median was +1.827 million. The random design had higher losses in 78 systems, lower losses in 17 and equal losses in 5. These figures compare networks. The endpoint results above compare concentrations within a network.

## Interpretation and verification

The median is the midpoint of the 50th and 51st ordered system differences. The original intervals use the mean plus or minus 1.984 times the sample standard deviation divided by the square root of 100. These intervals remain unchanged. The medians describe the middle of the distribution of matched differences. They do not establish interval coverage. No bootstrap, trimming, resimulation or exclusion of zero changes was used.

The [original comparisons](results/paired_summary.csv) cover five fields for each of the two endpoint contrasts and the separate network comparison. The [individual system differences](results/paired_systems.csv) preserve the signs before rounding. The [seven conditions](results/loss_by_condition.csv) give the mean, median and counts for each network and shock. The [checks](results/checks.json) record input hashes and maximum numerical discrepancies.

The script verifies all 21,000 original allocations, all 15 sets of archived means, interval endpoints and sign counts, and the 3,500 matched start pairs from Task 11.3. Default-rate changes use the integer change in counts before division to retain exact ties. The two Task 9 reference tables use their original units. Our output uses USD millions, percentage points or parts per million as indicated in each row.

## Reproduce

Python 3.12 with the standard library suffices. From the analysis/RISE_11_7 directory run

```sh
python paired.py ../../main_run/main_dataset.csv ../../robustness/results replay
```

The first argument can also point to the unmodified main_run/main_dataset.csv in the original project. The second requires endpoint_starts.csv, endpoint_systems.csv and summary.csv. The last is the destination for the four results files.
