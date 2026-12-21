"""Task 11.7. Paired medians and signs, with the original t intervals for means."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as stats

HERE = Path(__file__).resolve().parent
BASE_SHA = "9f557378cc0187348cc877e0eb39199d419305c4506155ed26f903682d8845a6"
NETS = ("random", "core_periphery")
FIELDS = {
    "unpaid_deposits_bn": ("USD millions", 1000, "delta_loss_million"),
    "normalised_unpaid_deposits": ("parts per million", 1000000, "delta_loss_ppm"),
    "contagious_default_rate": ("percentage points", 100, "delta_default_pp"),
    "hhi": ("index", 1, "delta_hhi"),
    "gini": ("index", 1, "delta_gini"),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    require(len(values)==100 and all(map(math.isfinite,values)), "Expected 100 system changes")
    ordered = sorted(values)
    median = (ordered[49]+ordered[50])/2
    require(median==stats.median(values), "Median check")
    return dict(systems=100, mean=stats.mean(values), median=median,
                positive=sum(v>0 for v in values), negative=sum(v<0 for v in values),
                tied=sum(v==0 for v in values))


def system_difference(left, right, field):
    # Lists are aligned by start for endpoints and by allocation labels for topology.
    # The topology contrast is between two within-system averages over all 105 cases.
    scale = FIELDS[field][1]
    if field == "contagious_default_rate":
        denominators = {int(x["initially_solvent_banks"]) for x in left+right}
        require(len(denominators)==1 and min(denominators)>0, "Unmatched denominator")
        change = sum(int(x["contagious_defaults"]) - int(y["contagious_defaults"])
                     for x,y in zip(left,right,strict=True))
        result = scale*change/(len(left)*min(denominators))
    else:
        result = scale*math.fsum(float(x[field])-float(y[field])
                                 for x,y in zip(left,right,strict=True))/len(left)
    alternative = scale*(stats.mean(float(x[field]) for x in left) -
                         stats.mean(float(y[field]) for y in right))
    require(abs(result-alternative)<1e-9, "Pairing check")
    return result


def run(main, expanded, dest):
    require(hashlib.sha256(main.read_bytes()).hexdigest()==BASE_SHA, "Original CSV differs")
    rows = defaultdict(dict)
    ids = set()
    for r in read(main):
        s, t = int(r["system_id"]), r["topology"]
        k = (int(r["start_id"]),r["direction"],int(r["successful_transfers"]))
        require(r["case_id"] not in ids and k not in rows[s,t], "Duplicate allocation")
        ids.add(r["case_id"])
        rows[s,t][k] = r
    keys = sorted([(j,"initial",0) for j in range(5)] +
                  [(j,d,k) for j in range(5) for d in ("increase","decrease")
                   for k in range(2000,20001,2000)])
    require(len(ids)==21000 and len(rows)==200, "Coverage")
    require(all(sorted(rows[s,t])==keys for s in range(100) for t in NETS), "Path check")
    refs = {(r["topology"],r["field"]):r for r in read(HERE.parent/"baseline/results/endpoints.csv")}
    refs.update({("random_minus_core",r["field"]):r for r in read(HERE.parent/"baseline/results/paired_topology.csv")})
    endpoint = {(r["topology"],r["shock"],int(r["system_id"])):r
                for r in read(expanded/"endpoint_systems.csv")}
    require(len(endpoint)==700, "Missing system endpoints")
    summaries,individual,task9_errors,task11_errors = [],[],[],[]
    for design in (*NETS,"random_minus_core"):
        by_field = defaultdict(list)
        for s in range(100):
            if design == "random_minus_core":
                left,right = ([rows[s,t][k] for k in keys] for t in NETS)
            else:
                left,right = ([rows[s,design][j,d,20000] for j in range(5)]
                              for d in ("increase","decrease"))
                require(all(float(x["hhi"])>float(y["hhi"]) for x,y in zip(left,right)),
                        "Reversed concentration comparison")
            detail = dict(contrast=design,system_id=s)
            for field, (_,_,col) in FIELDS.items():
                diff = system_difference(left,right,field)
                if design in NETS:
                    task11_errors.append(abs(diff-float(endpoint[design,"original",s][col])))
                by_field[field].append(diff)
                detail[col]=diff
            individual.append(detail)
        for field, values in by_field.items():
            unit,scale,_ = FIELDS[field]
            summary = describe(values)
            half_width = 1.984*stats.stdev(values)/math.sqrt(len(values))
            summary.update(low=summary["mean"]-half_width,high=summary["mean"]+half_width)
            ref = refs[design,field]
            for k in ("mean","low","high"):
                task9_errors.append(abs(summary[k]-float(ref[k])*scale))
            for k in ("positive","negative"):
                require(summary[k]==int(ref[k]), f"Sign count differs for {design}, {field}")
            summaries.append(dict(contrast=design,field=field,unit=unit,**summary))
    require(max(task9_errors+task11_errors)<1e-9, "Reference mismatch")

    # Check all seven previously reported endpoint summaries directly from the five pairs.
    pairs = defaultdict(dict)
    for r in read(expanded/"endpoint_starts.csv"):
        key = r["topology"],r["shock"],int(r["system_id"])
        j = int(r["start_id"])
        require(j not in pairs[key], "Repeated start")
        pairs[key][j] = float(r["loss_million_high"])-float(r["loss_million_low"])
    require(set(pairs)==set(endpoint) and all(set(a)==set(range(5)) for a in pairs.values()),
            "Expected five pairs per system and condition")
    extra = []
    for ref in read(expanded/"summary.csv"):
        t,h = ref["topology"],ref["shock"]
        values = [stats.mean(pairs[t,h,s].values()) for s in range(100)]
        for s,v in enumerate(values):
            require(abs(v-float(endpoint[t,h,s]["delta_loss_million"]))<1e-9, "Start check")
        summary = describe(values)
        for k in ("mean","median"):
            require(abs(summary[k]-float(ref[k+"_delta_loss_million"]))<1e-9, "Summary check")
        for k,d in (("positive","up"),("negative","down"),("tied","tied")):
            require(summary[k]==int(ref["delta_loss_million_"+d]), "Count check")
        extra.append(dict(topology=t,shock=h,unit="USD millions",**summary))
    require(len(extra)==7 and len(summaries)==15, "Unexpected summary size")
    dest.mkdir(parents=True,exist_ok=True)
    write(dest/"paired_summary.csv",summaries)
    write(dest/"paired_systems.csv",individual)
    write(dest/"loss_by_condition.csv",extra)
    audit = dict(status="passed",baseline_sha256=BASE_SHA,baseline_allocations=len(ids),
                 systems=100,starts_per_system=5,original_contrasts=len(summaries),
                 paired_starts_rechecked=sum(map(len,pairs.values())),conditions=len(extra),
                 max_abs_difference_task9_in_display_units=max(task9_errors),
                 max_abs_difference_task11_3_in_display_units=max(task11_errors),
                 mean_interval_multiplier=1.984,bootstrap_used=False,
                 input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [expanded/"summary.csv",expanded/"endpoint_starts.csv",
                     expanded/"endpoint_systems.csv",HERE.parent/"baseline/results/endpoints.csv",
                     HERE.parent/"baseline/results/paired_topology.csv"]})
    (dest/"checks.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_csv",type=Path)
    parser.add_argument("task_11_3_results",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.original_csv,args.task_11_3_results,args.output)
