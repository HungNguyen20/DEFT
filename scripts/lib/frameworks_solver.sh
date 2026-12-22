#!/bin/bash
# HCD, CPA, CAPA and SADA with Varsort, ICALiNGAM, GOLEM or GraN-DAG as the solver on the Table 2 data: (A) d=400/e=800 and (B) d=500/e=1000, 1,000
# samples, 10 graphs. The same splitting and merging as in the runs with PC (scripts/{hcd_authors,cpa_faithful,capa_faithful,
# sada_faithful}.sh, default options); only the solver differs, with the settings of empirical_DEFT.py.
# SOLVER=varsort, icalingam, grandag or golem_1000 (GOLEM, 1,000 iterations at learning rate 0.005). Older GOLEM settings, both from Table 4 of the
# paper: golem (500 at 0.1, as inside DEFT) and golem_long (10,000 at 0.005, as for GOLEM alone)
# Run from the DEFT folder: SOLVER=golem_1000 bash scripts/lib/frameworks_solver.sh
# Options: SMOKE=1 (checks the solver option, then one 50-variable graph) METHODS="hcd cpa capa sada"
#          SIZES="400-800 500-1000" GRAPHS="0 1 2" JOBS=6 TIMEOUT=24h OUT=folder
# The summary adds practical DEFT with the same solver (golem_long: 500 iterations) from runs/empirical_DEFT/table2 (grandag: fast_search/table2) and, for GOLEM,
# GOLEM alone (10,000 iterations) from runs/empirical_DEFT/rerun_golem. Finished runs are skipped when started again.
set -uo pipefail
export ROOT=$PWD
if [ ! -f "$ROOT/scripts/lib/hcd_authors.py" ] || [ ! -f "$ROOT/HCD/model.py" ]; then echo "run this from the DEFT folder"; exit 1; fi
case ${SOLVER:-} in varsort|icalingam|golem|golem_1000|golem_long|grandag) export SOLVER;;
  *) echo "set SOLVER to varsort, icalingam, grandag, golem_1000, golem or golem_long"; exit 1;; esac
export SMOKE=${SMOKE:-0}; JOBS=${JOBS:-6}; export METHODS=${METHODS:-"hcd cpa capa sada"}; export TIMEOUT=${TIMEOUT:-24h}
if [ "$SMOKE" = 1 ]; then SIZES="50-100"; GRAPHS="0"; OUT=${OUT:-runs/frameworks/${SOLVER}_smoke}
else SIZES=${SIZES:-"400-800 500-1000"}; GRAPHS=${GRAPHS:-"0 1 2 3 4 5 6 7 8 9"}; OUT=${OUT:-runs/frameworks/$SOLVER}; fi
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); export OUT
export CASTLE_BACKEND=pytorch CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TQDM_DISABLE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ "$SMOKE" = 1 ]; then
  data=$ROOT/data/ER-gauss-1000-50-100/0; mkdir -p "$OUT/check"; rm -f "$OUT/check/hcd.csv"
  # at threshold 1 their tests separate nothing: one cluster with all variables, so the result must be the plain solver
  if ! (cd "$OUT/check" && python "$ROOT/scripts/lib/hcd_authors.py" --hcd_dir "$ROOT/HCD" --data_path "$data/data.csv" \
        --groundtruth_path "$data/groundtruth.csv" --output "$OUT/check/hcd.csv" --pre_gate 1 --solver $SOLVER) > "$OUT/check/hcd.log" 2>&1
  then echo "check FAILED: HCD, see $OUT/check/hcd.log"; tail -n 3 "$OUT/check/hcd.log"; exit 1; fi
  PYTHONPATH=$ROOT/CPA:$ROOT/CAPA:$ROOT/SADA:$ROOT python - <<'P' || { echo "check FAILED"; exit 1; }
import os
import numpy as np, pandas as pd
from CPA_faithful import cpa
from CAPA_faithful import CAPA
from utils.framework_solvers import SOLVER_NAMES, subset_solver
from utils.utils import count_accuracy
folder = "data/ER-gauss-1000-50-100/0/"
X = pd.read_csv(folder + "data.csv").to_numpy(dtype=float)
truth = (pd.read_csv(folder + "groundtruth.csv").to_numpy() != 0).astype(int)
solver = os.environ["SOLVER"]
fresh = lambda: subset_solver(X, solver)                       # sets the seed, so that every call below starts alike
sada = "sada" in os.environ["METHODS"].split()
if sada:
    from SADA_faithful import SADA
plain = fresh()(X[:, list(range(50))])
if solver != "golem_long":
    from utils.local_discovery import BASELINE_SOLVERS, BaselineLocalSolver, GaussianLocalSolver
    expected, _, failed = (BaselineLocalSolver if solver in BASELINE_SOLVERS else GaussianLocalSolver)(X, solver).solve(tuple(range(50)))
    assert not failed and (plain == expected).all(), "not the solver of empirical_DEFT.py"
    print(f"{SOLVER_NAMES[solver]} gives the same graph as in empirical_DEFT.py: ok")
assert (CAPA(X, min_fraction=2, learn=fresh()).graph() == plain).all(), "CAPA without a split"
assert not sada or (SADA(X, theta=50, learn=fresh()).graph() == plain).all(), "SADA without a cut"
found, expected = pd.read_csv(os.path.join(os.environ["OUT"], "check", "hcd.csv")).iloc[-1], count_accuracy(truth, plain)
assert int(found["K"]) == 1 and np.allclose(found[["P", "R", "F1", "S", "shd"]].to_numpy(dtype=float), np.array(expected, dtype=float)), \
    ("HCD with one cluster", found.to_dict(), expected)
print("without a split, HCD, CAPA" + " and SADA" * sada + f" give plain {SOLVER_NAMES[solver]}: ok")
variance = X.var(axis=0)
graphs = {"CPA": cpa(X, learn=fresh())[0], "CAPA": CAPA(X, learn=fresh()).graph()}
if sada:
    graphs["SADA"] = SADA(X, theta=20, learn=fresh()).graph()
for name, graph in graphs.items():
    assert set(np.unique(graph)) == {0, 1} and not ((graph == 1) & (graph.T == 1)).any(), (name, np.unique(graph))
    i, j = np.nonzero(graph)
    assert solver != "varsort" or (variance[i] < variance[j]).all(), name
print("with splits, every edge of " + ", ".join(graphs) + " has one direction" + ", towards the larger variance" * (solver == "varsort") + ": ok")
P
fi

one() {  # size, graph, method
  dir=$OUT/$1/$3/$2; log=$dir/run.log; res=$dir/result.csv; name="$3 $1 graph $2"
  if [ -s "$res" ] && [ "$(wc -l < "$res")" -ge 2 ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  data=$ROOT/data/ER-gauss-1000-$1/$2; mkdir -p "$dir"
  case $3 in
    hcd)  run="scripts/lib/hcd_authors.py --hcd_dir $ROOT/HCD --pre_gate 0.0001";;
    cpa)  run="CPA/CPA_faithful.py";;
    capa) run="CAPA/CAPA_faithful.py";;
    sada) run="SADA/SADA_faithful.py"; [ "$SMOKE" = 1 ] && run="$run --theta 20";;      # 50 variables would not be cut at 80
    *)    echo "unknown method $3"; return 1;;
  esac
  cmd="python $ROOT/$run --solver $SOLVER --data_path $data/data.csv --groundtruth_path $data/groundtruth.csv --output $res"
  { echo "# Purpose: $3 with $SOLVER, d-e = $1, graph $2"; echo "# Bash Command: timeout $TIMEOUT $cmd"; echo "# Log:"; } > "$log"
  # HCD's code appends setsinf.csv to the working folder, so every run works in its own
  if (cd "$dir" && exec timeout -k 60 "$TIMEOUT" $cmd) >> "$log" 2>&1; then echo "[$(date +%H:%M:%S)] $name: $(tail -n 1 "$log")"
  else echo "[$(date +%H:%M:%S)] $name FAILED or stopped after $TIMEOUT: $(tail -n 1 "$log" | cut -c1-160)"; return 1; fi
}
export -f one

echo "[$(date +%H:%M:%S)] output folder: $OUT, $JOBS jobs at a time"
status=0
for z in $SIZES; do for g in $GRAPHS; do for m in $METHODS; do echo "$z $g $m"; done; done; done \
  | xargs -P "$JOBS" -n 3 bash -c 'one "$0" "$1" "$2"' || status=1

python - <<'P' | tee "$OUT/summary.txt"
import glob, json, os
import pandas as pd
rows = []
for path in sorted(glob.glob(os.path.join(os.environ["OUT"], "*-*", "*", "[0-9]*", "result.csv"))):
    r = pd.read_csv(path).iloc[-1]
    size, method = path.split(os.sep)[-4:-2]
    rows.append({"d-e": size, "method": method, "precision": r["P"], "recall": r["R"], "F1": r["F1"], "spurious": r["S"],
                 "SHD": r["shd"], "runtime_s": r["time"]})
for size in sorted({row["d-e"] for row in rows}):
    solver = os.environ["SOLVER"].replace("golem_long", "golem")
    others = [("practical DEFT", os.path.join("fast_search/table2" if solver == "grandag" else "table2", size, solver))]
    if solver.startswith("golem"):
        others.append(("solver alone", os.path.join("rerun_golem", size, "standalone")))
    for method, folder in others:
        for path in sorted(glob.glob(os.path.join("runs", "empirical_DEFT", folder, "[0-9]*", "result.json"))):
            with open(path) as f:
                r = json.load(f)
            rows.append({"d-e": size, "method": method, **r["scores"], "runtime_s": r["runtime_seconds"]})
if rows:
    groups = pd.DataFrame(rows).groupby(["d-e", "method"])
    columns = ["precision", "recall", "F1", "spurious", "SHD", "runtime_s"]
    summary = pd.DataFrame({c: groups[c].mean().map("{:.2f}".format) + " ± " + groups[c].std().map("{:.2f}".format) for c in columns})
    summary.insert(0, "graphs", groups.size())
    print(f"with {os.environ['SOLVER']}, mean ± standard deviation over finished graphs")
    print(summary.to_string())
P
if [ $status = 1 ]; then echo "[$(date +%H:%M:%S)] finished, but some runs FAILED"; else echo "[$(date +%H:%M:%S)] all runs finished"; fi
exit $status
