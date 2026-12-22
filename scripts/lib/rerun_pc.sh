#!/bin/bash
# PC alone, without DEFT, on the Table 2 data: ER graphs, 1,000 samples, (A) d=400/e=800 and (B) d=500/e=1000, 10 graphs each.
# CPU only, one thread per job, Fisher-z threshold 0.3.
#   causallearn   the implementation behind the PC rows of Table 2 (baseline.py)
#   gcastle       the implementation that empirical_DEFT.py uses inside DEFT
# The summary has a third row, causallearn_baseline_conversion: the same runs scored with the conversion of baseline.py, which loses
# about half of the directed edges (see scripts/lib/pc_standalone.py). Compare that row with the paper.
# Long runs go first. Finished runs are skipped, so the script can be stopped and started again.
# Run from the DEFT folder: bash scripts/lib/rerun_pc.sh
# Options: SMOKE=1 (one 50-variable graph) JOBS=4 THREADS=1 MODES="causallearn gcastle" SIZES="500-1000 400-800" GRAPHS="0 1 2"
#          OUT=folder (choose a new folder when changing JOBS or THREADS)
set -uo pipefail
SMOKE=${SMOKE:-0}
JOBS=${JOBS:-4}
THREADS=${THREADS:-1}
MODES=${MODES:-"causallearn gcastle"}
if [ "$SMOKE" = 1 ]; then
  SIZES="50-100"; GRAPHS="0"; export OUT=${OUT:-runs/empirical_DEFT/rerun_pc_smoke}
else
  SIZES=${SIZES:-"500-1000 400-800"}; GRAPHS=${GRAPHS:-"0 1 2 3 4 5 6 7 8 9"}; export OUT=${OUT:-runs/empirical_DEFT/rerun_pc}
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS CUDA_VISIBLE_DEVICES=""
export TQDM_DISABLE=1 CASTLE_BACKEND=pytorch

one() {  # mode, size, graph
  data=data/ER-gauss-1000-$2/$3; out=$OUT/$2/$1/$3; log=$out/run.log
  if [ -s "$out/result.json" ]; then echo "[$(date +%H:%M:%S)] $1 $2 graph $3 already done"; return 0; fi
  paths="--data_path $data/data.csv --groundtruth_path $data/groundtruth.csv --out_dir $out"
  cmd="python scripts/lib/pc_standalone.py --implementation $1 $paths"
  mkdir -p "$out"
  { echo "# Purpose: PC alone ($1) on Table 2 data, d-e = $2, graph $3"
    echo "# Bash Command: $cmd"; echo "# Log:"; } > "$log"
  if ! $cmd >> "$log" 2>&1; then echo "[$(date +%H:%M:%S)] $1 $2 graph $3 FAILED, see $log"; return 1; fi
  echo "[$(date +%H:%M:%S)] $1 $2 graph $3:$(sed '/scores_baseline/,$d' "$out/result.json" | grep -E '"(runtime_seconds|F1|SHD)"' | tr -d '\n' | tr -s ' ')"
}
export -f one

echo "[$(date +%H:%M:%S)] output folder: $OUT, $JOBS jobs at a time, $THREADS thread(s) each"
status=0
for m in $MODES; do for z in $SIZES; do for g in $GRAPHS; do echo "$m $z $g"; done; done; done \
  | xargs -P "$JOBS" -n 3 bash -c 'one "$0" "$1" "$2"' || status=1

python - <<'P' | tee "$OUT/summary.txt"
import glob, json, os
import pandas as pd
rows = []
for path in glob.glob(os.path.join(os.environ["OUT"], "*", "*", "*", "result.json")):
    size, mode, graph = path.split(os.sep)[-4:-1]
    with open(path) as f:
        r = json.load(f)
    rows.append({"d-e": size, "mode": mode, "graph": int(graph), **r["scores"], "runtime_s": r["runtime_seconds"]})
    if "scores_baseline_conversion" in r:
        rows.append({"d-e": size, "mode": mode + "_baseline_conversion", "graph": int(graph), **r["scores_baseline_conversion"],
                     "runtime_s": r["runtime_seconds"]})
if not rows:
    raise SystemExit("no finished runs")
df = pd.DataFrame(rows)
groups = df.groupby(["d-e", "mode"])
table = pd.DataFrame({c: groups[c].mean().map("{:.2f}".format) + " ± " + groups[c].std().map("{:.2f}".format)
                      for c in ["precision", "recall", "F1", "spurious", "SHD", "runtime_s"]})
table.insert(0, "graphs", groups.size())
print("mean ± standard deviation over graphs")
print(table.to_string())
print("\nF1 per graph")
print(df.pivot_table(index=["d-e", "graph"], columns="mode", values="F1").round(3).to_string())
P
if [ $status = 1 ]; then echo "[$(date +%H:%M:%S)] finished, but some runs FAILED"; else echo "[$(date +%H:%M:%S)] all runs finished"; fi
exit $status
