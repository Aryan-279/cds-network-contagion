# RISE Task 7.6 — Integrated pipeline

**Status:** Pilot passed; main experiment not executed. Monetary units: USD billions. The pilot is separate from the main dataset and must not be used to tune the model or study concentration–contagion associations. Python 3.13.5, NumPy 2.3.5, Numba 0.65.1, mpmath 1.3.0. All six model modules are unchanged from the Task 7.5 final archive; provenance also checked against Tasks 7.1, 7.2 and 7.4. The only new core orchestration is `pipeline.py`.

## Reproduce the pilot

Install the requirements in an appropriate Python environment. From this directory (on Unix-like shells):

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pipeline.py --stage pilot --out reproduced_a
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pipeline.py --stage pilot --out reproduced_b
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify_replay.py reproduced_a reproduced_b --report reproduced_replay.json
mkdir -p results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_benchmarks.py
```

Windows users can set the two environment variables using PowerShell `$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'` and run the Python commands separately. Never run Python with `-O`. Output directories must not already exist. The pilot seed is 76020261129; the same root is split by `SeedSequence` spawn keys into bank, topology, allocation and transfer streams. The five pilot profiles were compared against all 1,100 archived calibration/validation/generator profiles and none was identical. Same versions and environment reproduced every deterministic file byte-for-byte; cross-platform bitwise identity is not guaranteed. To compare to the supplied archive, run `python verify_replay.py pilot reproduced_a --report compare_archive.json` in the same pinned environment.

## Main run (Task 8, not executed here)

After authorization, choose and record a new root seed, distinct from all prior seeds. Run `python pipeline.py --stage main --root NEW_INTEGER_SEED --out main_run` (replace the placeholder with an integer). This mode fixes 100 banking systems and 21,000 rows. It uses the same production clearing wrapper, contractual and accounting assertions, and saves all retained allocations. Pilot-only dense and tight-reference checks are not repeated in main mode. No automatic regeneration or replacement on failed validation or unresolved numerical clearing; the program raises, records `failure.json`, and preserves the seed and available inputs. A failed run is not a completed dataset. The proposal cap and existing topology/loan-generation retry caps are safeguards, not economic selection rules. Duplicate-case detection is an integrity check; if triggered, investigate, do not replace. Main-mode branch has not been run at full scale. A fresh output directory is required for any rerun.

## Contents and data dictionary

- `pilot/pilot_dataset.csv`: exactly 1,050 rows, one per retained allocation, with IDs (`system_id` is the grouping variable; `topology`, `start_id`, `direction`, `successful_transfers` identify the nested design). `direction=initial` denotes the shared initial allocation, retained once. Indices `hhi`, `gini` use all 100 gross-selling shares. `primary_defaults`, `final_defaults`, `contagious_defaults`, `initially_solvent_banks` are counts; `contagious_default_rate` is contagious count divided by initially solvent count. `unpaid_deposits_bn` and `normalised_unpaid_deposits` include initially solvent banks only; denominators are recorded. Rates are proportions, not percentages. Blank dense crosscheck cells are intentionally not applicable (30 selected cases); in main mode both pilot-only comparison columns are blank. Undefined outcomes, if any, are left blank, never imputed. `bank_hash`, `topology_hash`, `allocation_hash` are deterministic identifiers; proposal counts are cumulative within each branch, not additive across checkpoint rows. `dominant_seller_id` is zero-based; `dominant_seller_core` is 0/1. Diagnostics retain residuals, conservation, iteration counts and coverage error.
- `pilot/systems/*.npz`: banking profiles, lender-by-borrower W, external assets, shock losses, frozen primary mask, core membership and loan attempts.
- `pilot/allocations/*.npz`: fixed topology H and sparse triple arrays s,b,k, with aligned case IDs, all retained notionals, recoveries, default labels and seller totals.
- `pilot/config.json`: seeds, settings, versions, source hashes; `pilot/validation.json`: first run diagnostics and deterministic file checksums.
- `results/reproducibility.json`: second-run hash manifest, all persisted outcomes rechecked against bank-level arrays. `results/replay_validation.json`: full second-run validation (duplicate 40 MB raw data not included, can regenerate). `results/provenance.json`: archived source comparisons and profile non-overlap; `results/benchmarks.csv`: all 11 existing analytical tests rerun. Run logs in root.
- `pipeline.py`: generation and main/pilot orchestration; `verify_replay.py`: independently reload stored outputs, check hash equality and recompute outcomes and indices. `test_benchmarks.py` and six unchanged archived modules retained. Original shock pilot entry point is for historical reproduction only; do not recalibrate for Task 8.

## Validation and limits

Both complete pilot runs passed 1,050/1,050 cases, with no replacements, no boundary fallback, 2,000,000 successful transfers each. 538 rejected transfer proposals in each run were no-ops at floating-point precision; no simulation was discarded. 30 dense crosschecks and 1,050 tight-reference crosschecks per run; no classification disagreement. Maximum residual 9.9654e-13; maximum coverage relative error 8.8859e-16; maximum system accounting discrepancy 5.3420e-11 bn (~$0.0534). All eleven archived analytical tests passed (the benchmark script initially needed its expected `results/` directory created; no model changes). The two runs matched all 17 deterministic data files; timing logs and validation reports differ by design. All 1,050 stored outcomes rechecked independently. Runtime measured 6.30 s and 5.40 s (pipeline, including data writing and pilot-only checks, excluding setup). Data size per run 40,236,254 bytes (~40.2 MB); scaling by 20 implies approximately 0.80 GB and 108–126 s in the same environment. These are approximate extrapolations, not measured full-scale results; allow headroom. At least 1–2 GB free disk space is prudent. The pilot cannot guarantee every future network will converge or meet all assertions; it is not an equilibrium-uniqueness proof, nor evidence for any research hypothesis. No concentration–outcome correlations, regressions or other association analyses have been performed. The main dataset is not present. Implementer chose the fresh pilot seed, output schema, diagnostic crosscheck subset, and file layout; no economic assumptions changed.
