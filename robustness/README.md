# Sensitivity of CDS contagion to shock severity and core membership

[Baseline simulation](../README.md) · [Seven-condition summary](results/summary.csv) · [Paired system results](results/endpoint_systems.csv)

The same 100 simulated banking systems are used throughout. The two original network designs are each evaluated under three external shocks, holding loans and the CDS allocation fixed across shock levels. A third design repeats the original shock with a uniformly selected core of 20 banks. This separates the two robustness checks. The randomly selected core was evaluated only at the original shock.

| Shock | Corporate haircut | Mortgage haircut | Networks | Clearing cases |
|---|---:|---:|---|---:|
| Mild | 13.2% | 4.4% | Random and large-bank core | 21,000 |
| Original | 13.8% | 4.6% | Random, large-bank core and randomly selected core | 31,500 |
| Harsh | 14.4% | 4.8% | Random and large-bank core | 21,000 |

The 73,500 cases include 21,000 original outcomes and 52,500 additional outcomes. There are 31,500 distinct allocations. The independent unit is the banking system.

## Access the individual cases

The [case files](results/cases/) contain five XZ-compressed CSVs with 10,500 rows each. The two main networks under the original shock are stored once in the [original CSV](../main_run/main_dataset.csv). Read individual compressed files with pandas.read_csv or run the following from the repository root in the [analysis environment](../analysis/README.md).

```sh
python robustness/code/panel.py --out robustness/work/panel.csv
```

This assembles the shared columns, checks all 3,500 pairs and 700 system comparisons and writes a new file. Omit the output argument to run the checks alone. The resulting `case_id` is the shock label followed by an underscore and `allocation_id`. The original CSV calls the allocation identifier `case_id`. The panel distinguishes a seller's size from its core membership. Core membership is blank for random networks. Run-specific solver diagnostics remain in their source CSVs.

## Reading the results

In each network and system, five initial allocations each lead to two paths with a shared start and ten checkpoints on each branch. Each paired difference is the value at the concentrating endpoint minus the value at the equalising endpoint, after 20,000 accepted transfers per branch. Each system receives equal weight after averaging its five pairs. Aggregate integer default counts before dividing by the common denominator to preserve exact ties.

- **summary.csv** gives the seven conditions. Default-rate changes are in percentage points, unpaid deposit changes are in USD millions and normalised losses are in parts per million of deposits. Only initially solvent banks contribute to these outcomes. Raw case-level amounts use USD billions.
- **endpoint_starts.csv** contains 3,500 pairs. **endpoint_systems.csv** contains 700 system-level comparisons. **shock_systems.csv** records the initially solvent group size and deposits in each system under each shock.
- **core_draws.csv** identifies the 20 banks selected without replacement in each system. Retrying an inadmissible link draw retains the same core. IDs start at 0. The large-bank core is labelled `core_periphery` and the randomly selected core is labelled `random_core`.
- **validation.json** records run counts and numerical checks. **contract_checks.json** and **readback.json** document separate checks with and without raw notionals. The latter checks all outcomes from bank records alone. **verified_inputs.json**, **benchmarks.csv** and **baseline_reclearing.json** report checks on the archived baseline.

Networks can reach different concentration values after the same number of transfers. These endpoint comparisons do not isolate the causal effect of bank size at fixed concentration.

## Reproduction from the repository

Use this folder directly below the repository root. The source modules in the parent directory and the original files in `../main_run/` are read without modification. The baseline corresponds to commit `35028643b74959d1d37006425ed6b9cefc519c99`. Preserve the original line endings for SHA-256 checks. Use Python 3.12.16 with assertions enabled and the dependencies here in a separate environment. The scripts create local outputs under `work/`. Choose a fresh directory for each run.

Run from the repository root in the following order.

```sh
cd robustness
python -m pip install -r requirements.txt
python code/paths.py work/allocations --original
python code/experiment.py work/allocations work/allocations work/run
python code/summarise.py work/run
python code/check.py work/run --archives work/allocations work/allocations --record
```

Compare the new `work/run/summary.csv` with `results/summary.csv`. The generation step replays four original paths first and checks their allocation hashes and proposal counts. The experiment checks every original allocation hash and baseline outcome against the original CSV. The separate archived recovery-vector check requires the original binary archives and is documented below. Machine-level rounding differences are possible.

The experiment retains root seed `82020261129`. The additional core draw uses NumPy SeedSequence with key `(system_id, 5, 2)`. Network, initial split and transfer streams use the original rules with topology ID 2 for the new core. The link weights are 8, 4, 2 and 1 for both endpoints in the core, seller only, buyer only and neither. The portable runner uses the original source with the Numba decorators disabled in a local copy. It uses NumPy bincount for repeated seller sums in contract order.

## Optional checks using the original Task 8 archives

These checks need the complete original main_run directory with all 100 systems and 200 allocation archives. Replace the example path with its location. The published summary can be regenerated from the repository without those archives.

```sh
python code/verify_source.py /path/to/RISE_Task_8/main_run work/archive/results
python code/baseline.py /path/to/RISE_Task_8/main_run work/archive/results
```
