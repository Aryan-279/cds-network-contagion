# Task 11.6.1 · System controls for the prediction comparison

20 December 2026 · Option B

The controls are the primary default rate and the system's initial capital ratio. Both are available once the external shock is specified and before interbank and CDS payments are cleared. The prediction exercise is conditional on knowing the shock. This stage prepares the controls and leaves the regressions for the next stage.

## Results for 100 systems

| Control | Mean | Minimum | Maximum |
|---|---:|---:|---:|
| Initial capital ratio | 11.98% | 11.37% | 12.40% |
| Primary default rate under the original shock | 18.40% | 10% | 27% |
| Primary default rate under the mild shock | 7.63% | 2% | 14% |
| Primary default rate under the harsh shock | 29.98% | 17% | 42% |

Each system has equal weight in these summaries. Initial capital is the same under all three shocks. The extended shock data are included for reuse without committing to a particular sample for the prediction comparison.

## Definitions and source

For each system, sum initial equity across all 100 banks and divide by the sum of their risk-weighted assets. Each bank's risk-weighted assets equal its corporate loans plus 30% of mortgages and 75% of interbank assets. Safe assets have zero weight. This uses the same balance sheets and weights as the original experiment. Banks that later default remain in both sums.

The reason for this choice is consistency with the IMF's approach to aggregating bank capital ratios. The [IMF's 2006 Financial Soundness Indicators Compilation Guide, Appendix II, paragraphs 9–10](https://www.imf.org/external/pubs/ft/fsi/guide/2006/pdf/appendix.pdf#page=12) aggregates capital and risk-weighted assets separately at sector level. The [2019 guide, paragraphs 7.9–7.12](https://www.imf.org/-/media/files/data/2019/2019-fsi-guide.pdf#page=100) distinguishes supervisory capital from accounting equity. Our model applies the aggregation rule using simulated equity and stylised risk weights. The IMF references support the aggregation rule alone.

The primary default rate is the share of all 100 banks with losses from the external shock strictly greater than initial equity. For the original shock, each bank loses 13.8% of corporate loans and 4.6% of mortgages. The mild pair is 13.2% and 4.4%, and the harsh pair is 14.4% and 4.8%. Subsequent defaults are excluded from this control.

## Files and checks

- [Controls](data/controls.csv) contains one row per system and shock. Join to the Task 11.3 cases on both system_id and shock, with many cases matching each control row. For the original Task 8 sample, restrict to the original shock before joining on system_id. Rates are fractions and balances are USD billions.
- [Summary](data/summary.csv) reports the unrounded summaries and sample standard deviations. The capital ratio is summarised once per system.
- [Checks](data/checks.json) records the software versions, source hashes and numerical checks. The script checks 10,000 individual bank ratios, verifies the aggregate ratio against the risk-weighted average of individual ratios, reconstructs 30,000 primary default flags and checks all 73,500 case records against the controls.
- The fold column is the original system ID modulo five. Each of the five groups contains 20 systems. Use primary_default_rate and system_car as predictors. Identifiers, folds and audit fields are for matching and verification only. Keep all versions of the same system together when training and testing.

## Reproduction

First generate the bank records using the [simulation replay](../../../robustness/README.md). Run the following inside this folder using Python 3.12 with NumPy 2.3.5.

```sh
python controls.py ../../../robustness/work/run replay
```

The script reads the 100 system files and cases.csv. It does not rerun the simulation.
