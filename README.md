# RISE Task 8 — Main simulation experiment

Status: PASS. The authorized full experiment ran with root seed `82020261129` using the unchanged Task 7.6 pipeline and model modules. No concentration–outcome analyses were performed.

## Download and extract

The deliverable is split into a core ZIP (source, master CSV, documentation, validation) and four bank-level/allocation ZIPs (systems 000–024, 025–049, 050–074, 075–099). Extract all five ZIPs into the same parent directory; each contains paths rooted at `RISE_Task_8/`. Extracting only the core is sufficient for the approved Task 9 statistical analysis. The other four archives are required to independently audit the full saved dataset. `RISE_Task_8_SHA256.txt` lists archive checksums. The data dictionary explains every field and array.

## Reproduce from scratch

Use Python 3.13.5, NumPy 2.3.5, Numba 0.65.1, mpmath 1.3.0 (requirements.txt). From `RISE_Task_8/`:

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pipeline.py --stage main --root 82020261129 --out reproduced_main
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify_main.py reproduced_main --report reproduced_verification.json
```

Windows PowerShell: set `$env:OPENBLAS_NUM_THREADS='1'` and `$env:OMP_NUM_THREADS='1'`, then execute the two Python commands without shell variable prefixes. Do not run with `-O`. Output directory must not already exist. To audit the provided saved files after extracting all parts, run `python verify_main.py main_run --report audit.json`. The original pilot and benchmark programs are retained, not needed to reproduce the main run. The optional `check_seed_separation.py` requires the previous shock pilot, Task 7.1 and Task 7.6 ZIPs; see `--help`. The historical comparison report is already included. No full second main run was executed; deterministic replay was tested in Task 7.6, while all main-run persisted data and file hashes were independently verified. Platform-specific floating-point variations are possible. Use the recorded seed and pinned versions.

## Main-run verification

- 100 distinct systems, 200 topologies, 1,000 initial allocations, 21,000 retained cases, 2,100,000 bank classifications.
- 40,000,000 successful transfers; 12,740 rejected no-op proposals; no discarded simulations; no higher-precision fallback.
- All 21,000 contractual, control, convergence, payment, primary-default and conservation assertions passed. Largest map residual 9.999778782798785e-13; maximum 16 iterations. Maximum conservation residual 1.028475082875957e-10 billion USD (~$0.103). Max relative coverage error 1.2594597188441504e-15.
- Independent saved-data verification passed for every case and all 302 deterministic input/data files; no undefined outcome denominators. It recomputed concentration measures and outcomes separately, and did not examine their associations.
- 100 main banking profiles had no exact matches among 1,105 historical profiles (500 calibration, 500 validation, 100 generator tests, five Task 7.6 systems). This is a disjointness check, not a proof of statistical independence; RNG streams use independent keyed SeedSequence streams by design.
- Main pipeline measured 90.323 s; additional independent audit 11.771 s. Saved dataset 806,182,506 bytes before validation report, ~806 MB (decimal). Runtime depends on hardware. Pilot-only dense/tight comparisons intentionally remain blank in the main CSV; no other missing outcome values. The main run uses the previously validated sparse solver.

## File layout

- `main_run/main_dataset.csv`: master analysis dataset, 21,000 rows; `main_run/config.json` and `validation.json`: settings and checksum manifest.
- `main_run/systems/`, `main_run/allocations/`: full bank-level, topology and allocation data (four supplemental archives).
- `pipeline.py`, `banking.py`, `topology.py`, `allocation.py`, `clearing.py`, `production.py`, `original_shock_pilot.py`: unchanged model and orchestration from Task 7.6. `source_provenance.json` verifies equality to archived source.
- `verify_main.py`, `check_seed_separation.py`: new read-only diagnostic scripts; `persisted_verification.json`, `seed_separation.json`: results. Main and verification logs and exit codes included.
- `DATA_DICTIONARY.md`: complete variable descriptions. `TASK_7_6_README.md`: earlier validation context.

Implementation choices: new root seed, storage split into four equally sized system blocks, separate read-only verification script, and archival profile comparisons. No approved modelling assumptions, calibration or analysis protocol changed. The full run did not require resolving numerical exceptions. This report is evidence of implementation integrity, not a proof of model realism or of the research hypothesis. Group by `system_id` for Task 9.
