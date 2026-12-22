#!/bin/bash
# Practical DEFT (walk, signature grouping, stronger order search) with the local solvers of baseline.py, without SCORE, on the Table 2 data:
# ER graphs, 1,000 samples, d=400/e=800 and d=500/e=1000, 10 graphs each. One thread per job, CPU only (Appendix B.1).
# Fast solvers go first. Finished runs are skipped, so the script can be stopped and started again.
# Needs data from scripts/lib/gen_table2_data.sh. Run from the DEFT folder: bash scripts/lib/table2_solvers.sh
# Options: JOBS=4 (use JOBS=1 for runtimes without competing jobs) SOLVERS="varsort pc" SIZES="500-1000" GRAPHS="0 1 2"
#          OUT=runs/empirical_DEFT/table2_search (choose a new folder when repeating with another JOBS)
#          DATA=gauss (exp, gumbel, uniform or uniformvar1: the noise of scripts/lib/gen_table2_data.sh; use another OUT for each)
# All solvers run empirical_DEFT.py (pc: its PC with prior knowledge, --pc prior). Results of the earlier order search are in runs/empirical_DEFT/table2.
set -uo pipefail
JOBS=${JOBS:-4}
SOLVERS=${SOLVERS:-"varsort pc icalingam golem grandag"}
SIZES=${SIZES:-"400-800 500-1000"}
GRAPHS=${GRAPHS:-"0 1 2 3 4 5 6 7 8 9"}
export OUT=${OUT:-runs/empirical_DEFT/table2_search} DATA=${DATA:-gauss}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""

one() {  # solver, size, graph
  data=data/ER-$DATA-1000-$2/$3; out=$OUT/$2/$1/$3; log=$out/run.log; name="$DATA $1 $2 graph $3"
  if [ -s "$out/result.json" ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  program="empirical_DEFT.py --solver $1"
  cmd="python $program --data_path $data/data.csv --groundtruth_path $data/groundtruth.csv --out_dir $out"
  mkdir -p "$out"
  { echo "# Purpose: empirical_DEFT with local solver $1 on Table 2 data, noise $DATA, d-e = $2, graph $3"
    echo "# Bash Command: $cmd"; echo "# Log:"; } > "$log"
  if ! $cmd >> "$log" 2>&1; then echo "[$(date +%H:%M:%S)] $name FAILED, see $log"; return 1; fi
  echo "[$(date +%H:%M:%S)] $name:$(grep -E '"(runtime_seconds|F1|SHD|solver_failures)"' "$out/result.json" | tr -d '\n' | tr -s ' ')"
}
export -f one

echo "[$(date +%H:%M:%S)] noise: $DATA, output folder: $OUT, $JOBS jobs at a time"
status=0
for s in $SOLVERS; do for z in $SIZES; do for g in $GRAPHS; do echo "$s $z $g"; done; done; done \
  | xargs -P "$JOBS" -n 3 bash -c 'one "$0" "$1" "$2"' || status=1

python - <<'E' | tee "$OUT/summary.txt"
import glob, json, os
import pandas as pd
rows = []
for path in glob.glob(os.path.join(os.environ["OUT"], "*", "*", "*", "result.json")):
    size, solver = path.split(os.sep)[-4:-2]
    with open(path) as f:
        r = json.load(f)
    rows.append({"d-e": size, "solver": solver, **r["scores"], "runtime_s": r["runtime_seconds"],
                 "failures": r["statistics"].get("solver_failures", 0)})
if not rows:
    raise SystemExit("no finished runs")
groups = pd.DataFrame(rows).groupby(["d-e", "solver"])
table = pd.DataFrame({c: groups[c].mean().map("{:.2f}".format) + " ± " + groups[c].std().map("{:.2f}".format)
                      for c in ["precision", "recall", "F1", "spurious", "SHD", "runtime_s"]})
table.insert(0, "graphs", groups.size())
table["solver_failures"] = groups["failures"].sum()
print("mean ± standard deviation over graphs; solver_failures: crashed subproblems in total")
print(table.to_string())
E
if [ $status = 1 ]; then echo "[$(date +%H:%M:%S)] finished, but some runs FAILED"; else echo "[$(date +%H:%M:%S)] all runs finished"; fi
exit $status
