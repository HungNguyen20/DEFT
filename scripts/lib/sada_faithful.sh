#!/bin/bash
# SADA_faithful.py (SADA as in its paper, Fisher-z tests on the data, PC as the causation algorithm) on the Table 2 data:
# (A) d=400/e=800 and (B) d=500/e=1000, 1,000 samples, 10 graphs each.
# Run from the DEFT folder: bash scripts/lib/sada_faithful.sh
# Options: SMOKE=1 (checks the tests, the cut and the merge, then one 50-variable graph) GRAPHS="0" SIZES="400-800 500-1000"
#          JOBS=8 TIMEOUT=24h ARGS="--theta 10" (passed to SADA_faithful.py; use another OUT then) OUT=folder
# Finished runs are skipped when the script is started again. runs/frameworks/sada_faithful has the earlier results with CPA's PC.
set -uo pipefail
export ROOT=$PWD
if [ ! -f "$ROOT/SADA/SADA_faithful.py" ]; then echo "run this from the DEFT folder"; exit 1; fi
SMOKE=${SMOKE:-0}; JOBS=${JOBS:-8}; export TIMEOUT=${TIMEOUT:-24h} ARGS=${ARGS:-}
if [ "$SMOKE" = 1 ]; then SIZES="50-100"; GRAPHS="0"; OUT=${OUT:-runs/frameworks/sada_faithful_gcastle_smoke}
else SIZES=${SIZES:-"400-800 500-1000"}; GRAPHS=${GRAPHS:-"0 1 2 3 4 5 6 7 8 9"}; OUT=${OUT:-runs/frameworks/sada_faithful_gcastle}; fi
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); export OUT
export CASTLE_BACKEND=pytorch CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ "$SMOKE" = 1 ]; then
  ARGS=${ARGS:-"--theta 20"}; export ARGS                    # 50 variables would not be cut at 80
  PYTHONPATH=$ROOT/SADA:$ROOT python - <<'P' || { echo "check FAILED"; exit 1; }
from itertools import combinations
import numpy as np, pandas as pd
from SADA_faithful import SADA
X = pd.read_csv("data/ER-gauss-1000-50-100/0/data.csv").to_numpy(dtype=float)[:, :14]
alpha, rng, positive, pairs = 1e-4, np.random.default_rng(0), 0, 0
model = SADA(X, theta=5, alpha_cit=alpha)
single = lambda a, b, Z: model.tests.p_value(a, b, list(Z)) > alpha
sets = lambda C: [Z for k in range(3) for Z in combinations(C, k)]
for _ in range(300):                                          # one variable against a set
    w, *rest = rng.permutation(14).tolist()
    U, C = rest[:rng.integers(1, 5)], rest[5:5 + rng.integers(0, 7)]
    expected = all(any(single(w, u, Z) for Z in sets(C)) for u in U)
    assert model.separated(w, U, C) == expected, (w, U, C)
    positive += expected
for u, v in combinations(range(14), 2):                       # smallest separating sets
    others = [x for x in range(14) if x not in (u, v)]
    expected = next((list(Z) for Z in sets(others) if single(u, v, Z)), None)
    assert model.smallest_separator(u, v, np.array(others)) == expected, (u, v)
    pairs += 1
V1, V2, C = model.causal_cut(tuple(range(14)))
assert sorted(V1 + V2 + C) == list(range(14)) and V1 and V2
print(f"tests agree with single tests: 300 of 300 set checks ({positive} separated), {pairs} of {pairs} smallest sets; cut ok")
directed, undirected = model.merge(({(0, 1): .0, (1, 2): .1}, {}), ({(2, 0): .2}, {(0, 1): .0}))
assert set(directed) == {(0, 1), (1, 2)} and not undirected, (directed, undirected)
print("merge rule ok: the least significant edge of a cycle is dropped, a direction replaces an undirected edge")
from utils.local_discovery import LocalSolver
Y = pd.read_csv("data/ER-gauss-1000-50-100/0/data.csv").to_numpy(dtype=float)
for cols in (tuple(range(14)), tuple(range(10, 45))):           # the same PC as in empirical_DEFT.py
    expected, _, failed = LocalSolver(Y, "pc", 0).solve(cols)
    assert not failed
    found = np.zeros_like(expected); position = {v: i for i, v in enumerate(cols)}
    for kind, part in zip((1, -1), SADA(Y).base_algorithm(cols)):
        for i, j in part:
            found[position[i], position[j]] = 1
            if kind == -1: found[position[j], position[i]] = 1
    assert (found == expected).all(), (len(cols), int((found != expected).sum()))
print("PC ok: same graphs as the PC of empirical_DEFT.py on 14 and 35 variables")
P
fi

one() {  # size, graph
  dir=$OUT/$1/$2; log=$dir/run.log; res=$dir/result.csv; name="$1 graph $2"
  if [ -s "$res" ] && [ "$(wc -l < "$res")" -ge 2 ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  data=$ROOT/data/ER-gauss-1000-$1/$2; mkdir -p "$dir"
  cmd="python $ROOT/SADA/SADA_faithful.py --data_path $data/data.csv --groundtruth_path $data/groundtruth.csv --output $res $ARGS"
  { echo "# Purpose: SADA as in its paper, with PC and Fisher-z tests, d-e = $1, graph $2"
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
