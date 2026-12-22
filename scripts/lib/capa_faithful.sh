#!/bin/bash
# CAPA_faithful.py (CAPA as in its paper, Fisher-z tests on the data, PC as the base algorithm) on the Table 2 data:
# (A) d=400/e=800 and (B) d=500/e=1000, 1,000 samples, 10 graphs each.
# Run from the DEFT folder: bash scripts/lib/capa_faithful.sh
# Options: SMOKE=1 (checks the fast tests against single tests, then one 50-variable graph) GRAPHS="0" SIZES="400-800 500-1000"
#          JOBS=8 TIMEOUT=24h ARGS="--sigma 2" (passed to CAPA_faithful.py; use another OUT then) OUT=folder
# Finished runs are skipped when the script is started again.
set -uo pipefail
export ROOT=$PWD
if [ ! -f "$ROOT/CAPA/CAPA_faithful.py" ]; then echo "run this from the DEFT folder"; exit 1; fi
SMOKE=${SMOKE:-0}; JOBS=${JOBS:-8}; export TIMEOUT=${TIMEOUT:-24h} ARGS=${ARGS:-}
if [ "$SMOKE" = 1 ]; then SIZES="50-100"; GRAPHS="0"; OUT=${OUT:-runs/frameworks/capa_faithful_smoke}
else SIZES=${SIZES:-"400-800 500-1000"}; GRAPHS=${GRAPHS:-"0 1 2 3 4 5 6 7 8 9"}; OUT=${OUT:-runs/frameworks/capa_faithful}; fi
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); export OUT
export CASTLE_BACKEND=pytorch CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ "$SMOKE" = 1 ]; then
  PYTHONPATH=$ROOT/CAPA python - <<'P' || { echo "check FAILED"; exit 1; }
from itertools import combinations
import numpy as np, pandas as pd
from CAPA_faithful import CAPA, FisherZ
X = pd.read_csv("data/ER-gauss-1000-50-100/0/data.csv").to_numpy(dtype=float)[:, :14]
alpha, checked, positive = 1e-4, 0, 0
tests = FisherZ(X, alpha)
for k in range(4):
    for a, b in combinations(range(14), 2):
        others = np.array([v for v in range(14) if v not in (a, b)])
        single = [tests.p_value(a, b, list(Z)) > alpha for Z in combinations(others.tolist(), k)]
        expected = (True, single.index(True) + 1) if any(single) else (False, len(single))
        assert tests.separable(a, b, others, k) == expected, (a, b, k)
        checked += 1; positive += any(single)
print(f"fast tests agree with single tests in {checked} of {checked} cases ({positive} separable)")
one, two = {(0, 1): (1, .2), (1, 2): (0, -1.)}, {(0, 1): (-1, .6), (2, 3): (1, 0.)}
assert CAPA.merge(one, (0, 1, 2), two, (0, 1, 2, 3)) == {(0, 1): (-1, .6), (2, 3): (1, 0.)}
print("merge rule ok: a pair separated in one subset is dropped, the direction with the larger sv wins")
P
fi

one() {  # size, graph
  dir=$OUT/$1/$2; log=$dir/run.log; res=$dir/result.csv; name="$1 graph $2"
  if [ -s "$res" ] && [ "$(wc -l < "$res")" -ge 2 ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  data=$ROOT/data/ER-gauss-1000-$1/$2; mkdir -p "$dir"
  cmd="python $ROOT/CAPA/CAPA_faithful.py --data_path $data/data.csv --groundtruth_path $data/groundtruth.csv --output $res $ARGS"
  { echo "# Purpose: CAPA as in its paper, with PC and Fisher-z tests, d-e = $1, graph $2"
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
P
if [ $status = 1 ]; then echo "[$(date +%H:%M:%S)] finished, but some runs FAILED"; else echo "[$(date +%H:%M:%S)] all runs finished"; fi
exit $status
