#!/bin/bash
# Varsort, ICALiNGAM, GraN-DAG and GOLEM alone, without DEFT, on ER graphs (A) and (B) with non-Gaussian noise: 1,000 samples, 10 graphs.
# Settings are in scripts/lib/standalone_solver.py. One thread per job, CPU only. One queue for everything, fast solvers first, GOLEM last.
# First every solver runs on one Gaussian graph with 50 variables; the script stops there if one of them fails.
# Run from the DEFT folder: bash scripts/lib/standalone_solvers.sh
# Options: JOBS=12 SEMS="exp gumbel uniformvar1" (gauss, uniform) SOLVERS="varsort icalingam grandag golem" SIZES="400-800 500-1000"
#          GRAPHS="0 1 2" TIMEOUT=24h OUT=folder
# Results: runs/standalone/{noise}/{size}/{solver}/{graph}. Finished runs are skipped when the script is started again.
set -uo pipefail
if [ ! -f scripts/lib/standalone_solver.py ]; then echo "run this from the DEFT folder"; exit 1; fi
JOBS=${JOBS:-12}; SEMS=${SEMS:-"exp gumbel uniformvar1"}; SOLVERS=${SOLVERS:-"varsort icalingam grandag golem"}
SIZES=${SIZES:-"400-800 500-1000"}; GRAPHS=${GRAPHS:-"0 1 2 3 4 5 6 7 8 9"}
export OUT=${OUT:-runs/standalone} TIMEOUT=${TIMEOUT:-24h}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TQDM_DISABLE=1 CASTLE_BACKEND=pytorch CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

one() {  # solver, noise, size, graph, output folder
  data=data/ER-$2-1000-$3/$4; dir=$5/$2/$3/$1/$4; log=$dir/run.log; name="$1 $2 $3 graph $4"
  if [ -s "$dir/result.json" ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  cmd="python scripts/lib/standalone_solver.py --solver $1 --data_path $data/data.csv --groundtruth_path $data/groundtruth.csv --out_dir $dir"
  mkdir -p "$dir"
  { echo "# Purpose: $1 alone, noise $2, d-e = $3, graph $4"; echo "# Bash Command: timeout $TIMEOUT $cmd"; echo "# Log:"; } > "$log"
  if ! timeout -k 60 "$TIMEOUT" $cmd >> "$log" 2>&1; then
    echo "[$(date +%H:%M:%S)] $name FAILED or stopped after $TIMEOUT: $(tail -n 1 "$log" | cut -c1-160)"; return 1; fi
  echo "[$(date +%H:%M:%S)] $name:$(grep -E '"(runtime_seconds|F1|SHD)"' "$dir/result.json" | tr -d '\n' | tr -s ' ')"
}
export -f one

for sem in $SEMS; do for size in $SIZES; do for g in $GRAPHS; do for f in data groundtruth; do
  if [ ! -s "data/ER-$sem-1000-$size/$g/$f.csv" ]; then echo "missing: data/ER-$sem-1000-$size/$g/$f.csv"; exit 1; fi
done; done; done; done

echo "=== test on one graph with 50 variables"
for s in $SOLVERS; do echo "$s gauss 50-100 0 ${OUT}_smoke"; done \
  | xargs -P 4 -n 5 bash -c 'one "$0" "$1" "$2" "$3" "$4"' || { echo "=== test FAILED, nothing else was started"; exit 1; }

echo "=== [$(date +%H:%M:%S)] output folder: $OUT, $JOBS jobs at a time"
status=0
for s in $SOLVERS; do for sem in $SEMS; do for size in $SIZES; do for g in $GRAPHS; do echo "$s $sem $size $g $OUT"; done; done; done; done \
  | xargs -P "$JOBS" -n 5 bash -c 'one "$0" "$1" "$2" "$3" "$4"' || status=1

python - <<'P' | tee "$OUT/summary.txt"
import glob, json, os
import pandas as pd
rows = []
for path in glob.glob(os.path.join(os.environ["OUT"], "*", "*", "*", "*", "result.json")):
    noise, size, solver = path.split(os.sep)[-5:-2]
    with open(path) as f:
        r = json.load(f)
    rows.append({"noise": noise, "d-e": size, "solver": solver, **r["scores"], "runtime_s": r["runtime_seconds"]})
if not rows:
    raise SystemExit("no finished runs")
groups = pd.DataFrame(rows).groupby(["d-e", "solver", "noise"])
table = pd.DataFrame({c: groups[c].mean().map("{:.2f}".format) + " ± " + groups[c].std().map("{:.2f}".format)
                      for c in ["precision", "recall", "F1", "spurious", "SHD", "runtime_s"]})
table.insert(0, "graphs", groups.size())
print("solvers alone, mean ± standard deviation over finished graphs")
print(table.to_string())
P
if [ $status = 1 ]; then echo "=== [$(date +%H:%M:%S)] finished, but some runs FAILED"; else echo "=== [$(date +%H:%M:%S)] all runs finished"; fi
exit $status
