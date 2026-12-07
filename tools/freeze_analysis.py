import csv
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import mean

root = Path("docs/freeze")
def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))
data = read(root/"SIMPLE_BASELINE_RESULTS.csv")
groups = defaultdict(dict)
for row in data:
    groups[(row["dataset"], row["seed"], row["estimator"])][row["arm"]] = row
print("arms, harm, benefit, trivial clean interventions")
for arm in ("estimator_aware","native","conventional","rule","max_mean","guarded"):
    v=[row for row in data if row["arm"]==arm]
    print(arm,len(v),*[sum(row[k]=="True" for row in v) for k in ("harmful_vs_conventional","beneficial_vs_conventional","unnecessary_on_clean")])
missed=avoided=0
for g in groups.values():
    guard=g["guarded"]
    if guard["abstained"] != "True": continue
    ref=float(g["estimator_aware"]["score"])
    alt=float(g["max_mean"]["score"])
    margin=.02 if guard["metric"]=="balanced_accuracy" else .02*abs(float(g["conventional"]["score"]))
    delta=(alt-ref)*(1 if guard["metric"]=="balanced_accuracy" else -1)
    missed+=delta>margin
    avoided+=delta< -margin
print("relative to fallback abstentions avoiding harm and missing benefit",avoided,missed)
for method in ("statistical","provenance","combined"):
    v=read(Path("docs/effectiveness/PROVENANCE_BENCHMARK_RESULTS.csv"))
    print(method, Counter((r["true_leakage"],r["decision"]) for r in v if r["assessment"]==method))
raw=read(root/"TIMING_RAW.csv")
for arm in ("guarded","estimator_aware"):
    v=[r for r in raw if r["arm"]==arm]
    print("timing",arm,mean(float(r["seconds"]) for r in v),sum(int(r["fits"]) for r in v))
for factor in (0.5,1,2):
    full=short=total=0
    for line in Path("docs/effectiveness/DEVELOPMENT_RAW.jsonl").read_text().splitlines():
        row=json.loads(line)["selection"]["selection_evidence"]
        def accepts(deltas):
            limit=row["practical_margin"]*factor
            return mean(deltas)>limit and sum(x>0 for x in deltas)>=ceil(.8*len(deltas)) and min(deltas)>=-limit
        full+=any(accepts(c["deltas"]) for c in row["comparisons"])
        n=len(row["comparisons"][0]["deltas"])
        total+=n
        short+=sum(any(accepts(c["deltas"][:i]+c["deltas"][i+1:]) for c in row["comparisons"]) for i in range(n))
    print("margin factor/adoptions/drop-one adoptions",factor,full,short,total)
