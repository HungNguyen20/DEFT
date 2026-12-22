#!/bin/bash
# CPA_faithful.py (CPA as in its paper, Fisher-z tests on the data, PC as the subroutine) on the Table 2 data:
# (A) d=400/e=800 and (B) d=500/e=1000, 1,000 samples, 10 graphs each.
# Run from the DEFT folder: bash scripts/lib/cpa_faithful.sh
# Options: SMOKE=1 (checks the superstructure, the partition and the merge, then one 50-variable graph) GRAPHS="0" SIZES="400-800 500-1000"
#          JOBS=8 TIMEOUT=24h ARGS="--merge separated" (passed to CPA_faithful.py; use another OUT then) OUT=folder
# Scores and test counts are compared with the old code's results (runs/frameworks/smoke and table2) where they exist.
# Finished runs are skipped when the script is started again.
set -uo pipefail
export ROOT=$PWD
if [ ! -f "$ROOT/CPA/CPA_faithful.py" ]; then echo "run this from the DEFT folder"; exit 1; fi
export SMOKE=${SMOKE:-0}; JOBS=${JOBS:-8}; export TIMEOUT=${TIMEOUT:-24h} ARGS=${ARGS:-}
if [ "$SMOKE" = 1 ]; then SIZES="50-100"; GRAPHS="0"; OUT=${OUT:-runs/frameworks/cpa_faithful_smoke}
else SIZES=${SIZES:-"400-800 500-1000"}; GRAPHS=${GRAPHS:-"0 1 2 3 4 5 6 7 8 9"}; OUT=${OUT:-runs/frameworks/cpa_faithful}; fi
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); export OUT
export CASTLE_BACKEND=pytorch CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ "$SMOKE" = 1 ]; then
  PYTHONPATH=$ROOT/CPA python - <<'P' || { echo "check FAILED"; exit 1; }
from itertools import combinations
import numpy as np, pandas as pd
from CPA_faithful import FisherZ, drop_separated, partition_superstructure, superstructure
X = pd.read_csv("data/ER-gauss-1000-50-100/0/data.csv").to_numpy(dtype=float)
alpha, d = 1e-4, 14
tests = FisherZ(X[:, :d], alpha)
for k_par in range(3):
    graph, _ = superstructure(tests, k_par)
    for i, j in combinations(range(d), 2):
        others = [v for v in range(d) if v not in (i, j)]
        separated = any(tests.p_value(i, j, list(Z)) > alpha for k in range(k_par + 1) for Z in combinations(others, k))
        assert graph.has_edge(i, j) == (not separated), (k_par, i, j)
print("superstructure agrees with single tests for k_par 0, 1 and 2")
graph, _ = superstructure(FisherZ(X, alpha), 1)
covered = set()
for part in partition_superstructure(graph):
    V1, V2 = set(part.v1), set(part.v2)
    covered |= V1 | V2
    assert not any(graph.has_edge(u, v) for u in V1 - V2 for v in V2 - V1)
assert covered == set(range(50))
one, two = np.zeros((3, 3), dtype=int), np.zeros((3, 3), dtype=int)
one[0, 1], one[1, 2], two[1, 2] = 1, 1, 1                      # variables 0 1 2 and 1 2 3: edge 1 -> 2 only in the first
one, two = drop_separated([(0, 1, 2), (1, 2, 3)], [one, two])
assert one.tolist() == [[0, 1, 0], [0, 0, 0], [0, 0, 0]] and two.tolist() == [[0, 0, 0], [0, 0, 1], [0, 0, 0]]
print("partition ok: no superstructure edge between the two sides; merge rule ok")
P
fi

one() {  # size, graph
  dir=$OUT/$1/$2; log=$dir/run.log; res=$dir/result.csv; name="$1 graph $2"
  if [ -s "$res" ] && [ "$(wc -l < "$res")" -ge 2 ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  data=$ROOT/data/ER-gauss-1000-$1/$2; mkdir -p "$dir"
  cmd="python $ROOT/CPA/CPA_faithful.py --data_path $data/data.csv --groundtruth_path $data/groundtruth.csv --output $res $ARGS"
  { echo "# Purpose: CPA as in its paper, with PC and Fisher-z tests, d-e = $1, graph $2"
    echo "# Bash Command: timeout $TIMEOUT $cmd"; echo "# Log:"; } > "$log"
  if timeout -k 60 "$TIMEOUT" $cmd >> "$log" 2>&1; then echo "[$(date +%H:%M:%S)] $name: $(tail -n 1 "$log")"
  else echo "[$(date +%H:%M:%S)] $name FAILED or stopped after $TIMEOUT: $(tail -n 1 "$log" | cut -c1-160)"; return 1; fi
}
export -f one

echo "[$(date +%H:%M:%S)] output folder: $OUT, $JOBS jobs at a time, options: ${ARGS:-defaults}"
status=0
for g in $GRAPHS; do for z in $SIZES; do echo "$z $g"; done; done | xargs -P "$JOBS" -n 2 bash -c 'one "$0" "$1"' || status=1

python - <<'P' | tee "$OUT/summary.txt"
import glob, os
import pandas as pd
rows = []
for path in sorted(glob.glob(os.path.join(os.environ["OUT"], "*", "[0-9]*", "result.csv"))):
    r = pd.read_csv(path).iloc[-1]
    rows.append({"d-e": path.split(os.sep)[-3], "precision": r["P"], "recall": r["R"], "F1": r["F1"], "spurious": r["S"],
                 "SHD": r["shd"], "runtime_s": r["time"], "nCIT": r["CIT"]})
if rows:
    groups = pd.DataFrame(rows).groupby("d-e")
    columns = ["precision", "recall", "F1", "spurious", "SHD", "runtime_s", "nCIT"]
    summary = pd.DataFrame({c: groups[c].mean().map("{:.2f}".format) + " ± " + groups[c].std().map("{:.2f}".format) for c in columns})
    summary.insert(0, "graphs", groups.size())
    print("mean ± standard deviation over finished graphs")
    print(summary.to_string())
old_root = os.path.join("runs", "frameworks", "smoke" if os.environ["SMOKE"] == "1" else "table2")
same, other = 0, []
for path in sorted(glob.glob(os.path.join(os.environ["OUT"], "*", "[0-9]*", "result.csv"))):
    size, graph = path.split(os.sep)[-3:-1]
    old = os.path.join(old_root, size, "cpa", graph, "result.csv")
    if os.path.exists(old):
        a, b = pd.read_csv(path).iloc[-1], pd.read_csv(old).iloc[-1]
        if all(abs(a[c] - b[c]) < 1e-9 for c in ["P", "R", "F1", "S", "shd", "CIT"]):
            same += 1
        else:
            other.append(f"{size} graph {graph}: F1 {a['F1']:.4f} (old {b['F1']:.4f}), SHD {a['shd']} ({b['shd']}), tests {a['CIT']} ({b['CIT']})")
print(f"\nsame scores and number of tests as the old code: {same} of {same + len(other)} graphs", *other, sep="\n")
P
if [ $status = 1 ]; then echo "[$(date +%H:%M:%S)] finished, but some runs FAILED"; else echo "[$(date +%H:%M:%S)] all runs finished"; fi
exit $status
