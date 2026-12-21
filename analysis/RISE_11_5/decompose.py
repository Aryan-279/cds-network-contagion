"""Task 11.5.2. Shapley attribution of differences between pooled mean losses.

Run with Python 3.12. CSV money amounts are in USD millions.
N counts contagious defaults per allocation, D is deposits per failure,
and U is the deposit-weighted fraction unpaid at those banks.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
from fractions import Fraction
from pathlib import Path

DESIGNS = ("random", "core_periphery", "random_core")
FACTORS = ("mean_failures", "mean_deposits_per_failure_usd_m",
           "deposit_weighted_unpaid_fraction")
COLUMNS = ("count_contribution_usd_m", "deposits_contribution_usd_m",
           "unpaid_fraction_contribution_usd_m")
SIDES = ("low", "high")
KEYS = {(s, j) for s in range(100) for j in range(5)}


def load(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(value, expected, label):
    error = abs(float(value) - float(expected))
    if not error <= 1e-10:
        raise ValueError(f"{label} mismatch: {value} vs {expected}")
    return error


def ordered(low, high, order):
    # Replace one factor at a time. Keep the contribution in its original column.
    state = list(low)
    marginal = [None] * 3
    for i in order:
        before = math.prod(state)
        state[i] = high[i]
        marginal[i] = math.prod(state) - before
    return tuple(marginal)


def closed_form(low, high):
    # Sun and Sundararajan (2011), Example 4.2, for a three-factor product.
    out = []
    for i in range(3):
        j, k = [t for t in range(3) if t != i]
        weight = (2 * low[j] * low[k] + low[j] * high[k]
                  + high[j] * low[k] + 2 * high[j] * high[k]) / 6
        out.append((high[i] - low[i]) * weight)
    return tuple(out)


def rebuild(rows, design, side):
    # A separate check from individual observations, including every zero.
    by_pair = {}
    for row in rows:
        if (row["topology"], row["concentration"]) != (design, side):
            continue
        key = int(row["system_id"]), int(row["start_id"])
        if key in by_pair:
            raise ValueError(f"Duplicate {design}, {side}, {key}")
        count = int(row["contagious_defaults"])
        balance = Fraction(row["failed_bank_deposits_usd_m"])
        unpaid = Fraction(row["unpaid_deposits_usd_m"])
        if not (0 <= unpaid <= balance and 0 <= count <= 100
                and (count == 0) == (balance == 0) == (unpaid == 0)):
            raise ValueError(f"Invalid balance or default count for {key}")
        by_pair[key] = count, balance, unpaid
    if set(by_pair) != KEYS:
        raise ValueError(f"Missing or unexpected endpoints for {design}, {side}")
    n, d, u = [sum(col) for col in zip(*by_pair.values())]
    return (Fraction(n, len(KEYS)), d / n, u / d), by_pair


def run(src, output):
    factor_rows = load(src / "factors.csv")
    change_rows = load(src / "changes.csv")
    endpoints = load(src / "endpoints.csv")
    factors = {(r["topology"], r["concentration"]): r for r in factor_rows}
    changes = {r["topology"]: r for r in change_rows}
    if (len(factor_rows) != 6 or set(factors) != set(itertools.product(DESIGNS, SIDES))
            or len(change_rows) != 3 or set(changes) != set(DESIGNS)
            or len(endpoints) != 3000 or len({r["allocation_id"] for r in endpoints}) != 3000):
        raise ValueError("Unexpected input coverage")
    audit = json.loads((src / "checks.json").read_text())
    if (audit["status"], audit["shock"], audit["excluded_pairs"]) != ("passed", "original", 0):
        raise ValueError("Expected verified original-shock inputs with all pairs retained")

    rows, summary, checks = [], [], {}
    for design in DESIGNS:
        data, raw = {}, {}
        ref = changes[design]
        for side in SIDES:
            row = factors[design, side]
            data[side] = tuple(Fraction(row[k]) for k in FACTORS)
            rebuilt, raw[side] = rebuild(endpoints, design, side)
            for name, x, y in zip(FACTORS, data[side], rebuilt):
                check(x, y, name)
            check(math.prod(data[side]), ref[side + "_usd_m"], "endpoint mean")

        low, high = data["low"], data["high"]
        delta = math.prod(high) - math.prod(low)
        paired = sum(raw["high"][k][2] - raw["low"][k][2] for k in KEYS) / len(KEYS)
        contributions = []
        for p in itertools.permutations(range(3)):
            v = ordered(low, high, p)
            if sum(v) != delta:
                raise ArithmeticError("Marginal contributions do not sum to the change")
            contributions.append(v)
            rows.append({"topology": design, "order": "".join("NDU"[i] for i in p),
                         **dict(zip(COLUMNS, map(float, v))), "sum_usd_m": float(sum(v))})

        phi = tuple(sum(values) / 6 for values in zip(*contributions))
        if phi != closed_form(low, high) or sum(phi) != delta:
            raise ArithmeticError("Shapley identity failed")
        if closed_form(high, low) != tuple(-x for x in phi):
            raise ArithmeticError("Reverse path identity failed")
        errors = [check(sum(phi), v, "mean change") for v in
                  (ref["change_usd_m"], ref["mean_of_original_paired_changes_usd_m"], paired)]
        summary.append({"topology": design, "pairs": len(KEYS),
                        **dict(zip(COLUMNS, map(float, phi))),
                        "sum_usd_m": float(sum(phi)), "original_change_usd_m": ref["change_usd_m"]})
        checks[design] = {"orders_verified": len(contributions),
                          "all_order_sums_exact": True, "closed_form_exact": True,
                          "reverse_sign_exact": True,
                          "max_difference_from_source_usd_m": max(errors)}
        print(design, *(f"{float(x):+.9f}" for x in (*phi, sum(phi))))

    output.mkdir(parents=True, exist_ok=True)
    save(output / "contributions.csv", summary)
    save(output / "all_orders.csv", rows)
    report = {"status": "passed", "shock": "original", "systems": 100,
              "starts_per_system": 5, "endpoints_checked": len(endpoints),
              "excluded_pairs": 0, "absolute_tolerance_usd_m": 1e-10,
              "python": platform.python_version(), "networks": checks,
              "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(src.iterdir()) if p.suffix in (".csv", ".json")}}
    (output / "checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.inputs, args.output)
