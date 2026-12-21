"""Build pre-clearing system controls using Task 11.3 bank profiles.

Usage: python controls.py ../../../robustness/work/run replay
Units are fractions (0 to 1) and USD billions.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import platform
import statistics

import numpy as np

SHOCKS = {"mild": (0.132, 0.044), "original": (0.138, 0.046), "harsh": (0.144, 0.048)}
SYSTEMS = range(100)
N = 100
DESIGNS = ("random", "core_periphery", "random_core")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def write(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def describe(name, shock, values):
    return dict(control=name, shock=shock, systems=len(values), mean=statistics.mean(values),
                sample_sd=statistics.stdev(values), minimum=min(values), maximum=max(values))


def run(src, out):
    controls, capital, primary = [], {}, {}
    max_car_error = 0.0
    max_bank_error = 0.0
    bank_hash = hashlib.sha256()
    for sid in SYSTEMS:
        path = src / "systems" / f"{sid:03d}.npz"
        bank_hash.update(path.read_bytes())
        with np.load(path, allow_pickle=False) as saved:
            fields, profiles = list(saved["columns"]), saved["profiles"]
            require(profiles.shape == (N, len(fields)), f"Bad profiles for {sid}")
            require(np.isfinite(profiles).all(), f"Nonfinite balance in {sid}")
            x = dict(zip(fields, profiles.T))
            # The safe assets have zero weight. Use the original simulated weights.
            rwa = x["corporate"] + 0.30*x["mortgages"] + 0.75*x["interbank_assets"]
            require((rwa > 0).all(), f"Nonpositive risk-weighted assets in {sid}")
            bank_error = float(np.max(np.abs(x["equity"]/rwa - x["CAR"])))
            max_bank_error = max(bank_error, max_bank_error)
            require(bank_error < 1e-12, f"Bank CAR mismatch in {sid}")
            equity_total, rwa_total = math.fsum(x["equity"]), math.fsum(rwa)
            car = equity_total / rwa_total
            weighted = float(np.average(x["CAR"], weights=rwa))
            max_car_error = max(max_car_error, abs(car - weighted))
            require(0.10 <= car <= 0.14 and abs(car - weighted) < 1e-12, f"CAR in {sid}")
            capital[sid] = car
            labels = list(saved["shock"])
            require(len(labels) == 3 and set(labels) == set(SHOCKS), f"Shock set in {sid}")
            for shock, (hc, hm) in SHOCKS.items():
                # A primary default is determined before interbank and CDS clearing.
                mask = (x["equity"] - hc*x["corporate"] - hm*x["mortgages"]) < 0
                require(np.array_equal(mask, saved["primary"][labels.index(shock)]),
                        f"Primary mask mismatch in {sid}, {shock}")
                count = int(mask.sum())
                primary[sid, shock] = count
                controls.append(dict(system_id=sid, shock=shock, fold=sid % 5,
                                     primary_default_rate=count/N, system_car=car,
                                     primary_defaults=count, banks=N,
                                     initial_equity_usd_bn=equity_total,
                                     risk_weighted_assets_usd_bn=rwa_total))

    # Validate the join and the availability of both controls. No outcomes are used.
    seen, frequencies = set(), Counter()
    for row in read(src / "cases.csv"):
        sid, shock, network = int(row["system_id"]), row["shock"], row["topology"]
        require(row["case_id"] not in seen, f"Duplicate case {row['case_id']}")
        seen.add(row["case_id"])
        count = primary[sid, shock]
        require(int(row["primary_defaults"]) == count and
                int(row["initially_solvent_banks"]) == N-count, "Primary count mismatch")
        require((float(row["corporate_haircut"]), float(row["mortgage_haircut"])) == SHOCKS[shock],
                "Unexpected shock parameters")
        frequencies[sid, network, shock] += 1
    expected = Counter({(sid, net, shock): 105 for sid in SYSTEMS for net in DESIGNS
                        for shock in SHOCKS if net != "random_core" or shock == "original"})
    require(frequencies == expected, "Unexpected number of records by system, design or shock")
    require(len(controls) == len(primary) == 300, "Unexpected controls row count")
    require(Counter(sid % 5 for sid in SYSTEMS) == Counter({k: 20 for k in range(5)}),
            "Incorrect split")
    stats = [describe("system_car", "all", list(capital.values()))]
    for shock in SHOCKS:
        stats.append(describe("primary_default_rate", shock,
                              [primary[sid, shock]/N for sid in SYSTEMS]))
    report = dict(status="passed", systems=len(capital), bank_profiles=N*len(capital),
                  primary_flags_verified=len(primary)*N, unique_system_shock_keys=len(primary),
                  case_rows_checked=len(seen), original_two_design_rows=sum(
                      v for (_, net, sh), v in frequencies.items()
                      if sh=="original" and net in ("random","core_periphery")),
                  max_bank_car_discrepancy=max_bank_error,
                  max_weighted_car_discrepancy=max_car_error,
                  fold_rule="system_id modulo 5", models_fitted=0,
                  cases_sha256=hashlib.sha256((src/"cases.csv").read_bytes()).hexdigest(),
                  system_npz_concatenated_sha256=bank_hash.hexdigest(),
                  versions=dict(python=platform.python_version(), numpy=np.__version__))
    out.mkdir(exist_ok=True, parents=True)
    write(out/"controls.csv", controls)
    write(out/"summary.csv", stats)
    (out/"checks.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_11_3_results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.task_11_3_results, args.output)
