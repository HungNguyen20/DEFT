#!/bin/bash
# The HCD code published by its authors, with PC, on the Table 2 data: (A) d=400/e=800 and (B) d=500/e=1000, 1,000 samples, 10 graphs.
# Runs scripts/lib/hcd_authors.py on DEFT/HCD, a clone of https://github.com/HITshenrj/HCD; the clone is not changed.
# Threshold of the tests that split the variables: 0.0001, as in practical DEFT. GATES="0.8" gives the authors' default.
# Run from the DEFT folder: bash scripts/lib/hcd_authors.sh
# Options: SMOKE=1 (one 50-variable graph) GRAPHS="0" SIZES="400-800 500-1000" GATES="0.0001" JOBS=8 TIMEOUT=24h
#          HCD_DIR=HCD OUT=folder
# Finished runs are skipped when the script is started again.
set -uo pipefail
export ROOT=$PWD
if [ ! -f "$ROOT/scripts/lib/hcd_authors.py" ]; then echo "run this from the DEFT folder"; exit 1; fi
HCD_DIR=${HCD_DIR:-$ROOT/HCD}
if [ ! -f "$HCD_DIR/model.py" ]; then echo "no model.py in $HCD_DIR: set HCD_DIR to the clone of the authors' repository"; exit 1; fi
HCD_DIR=$(cd "$HCD_DIR" && pwd); export HCD_DIR
SMOKE=${SMOKE:-0}; JOBS=${JOBS:-8}; export GATES=${GATES:-"0.0001"} TIMEOUT=${TIMEOUT:-24h}
if [ "$SMOKE" = 1 ]; then SIZES="50-100"; GRAPHS="0"; OUT=${OUT:-runs/frameworks/hcd_authors_smoke}
else SIZES=${SIZES:-"400-800 500-1000"}; GRAPHS=${GRAPHS:-"0 1 2 3 4 5 6 7 8 9"}; OUT=${OUT:-runs/frameworks/hcd_authors}; fi
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); export OUT
export CASTLE_BACKEND=pytorch CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

one() {  # size, graph, threshold
  dir=$OUT/gate_$3/$1/$2; log=$dir/run.log; res=$dir/result.csv; name="threshold $3, $1 graph $2"
  if [ -s "$res" ] && [ "$(wc -l < "$res")" -ge 2 ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  data=$ROOT/data/ER-gauss-1000-$1/$2; mkdir -p "$dir"
  cmd="python $ROOT/scripts/lib/hcd_authors.py --hcd_dir $HCD_DIR --data_path $data/data.csv --groundtruth_path $data/groundtruth.csv --output $res --pre_gate $3"
  { echo "# Purpose: the authors' HCD code with PC, splitting threshold $3, d-e = $1, graph $2"
    echo "# Bash Command: timeout $TIMEOUT $cmd"; echo "# Log:"; } > "$log"
  # their code appends setsinf.csv to the working folder, so every run works in its own
  if (cd "$dir" && exec timeout -k 60 "$TIMEOUT" $cmd) >> "$log" 2>&1; then echo "[$(date +%H:%M:%S)] $name: $(tail -n 1 "$log")"
  else echo "[$(date +%H:%M:%S)] $name FAILED or stopped after $TIMEOUT: $(tail -n 1 "$log" | cut -c1-160)"; return 1; fi
}
export -f one

echo "[$(date +%H:%M:%S)] code: $HCD_DIR; output folder: $OUT, $JOBS jobs at a time"
status=0
for g in $GRAPHS; do for z in $SIZES; do for t in $GATES; do echo "$z $g $t"; done; done; done | xargs -P "$JOBS" -n 3 bash -c 'one "$0" "$1" "$2"' || status=1

python - <<'P' | tee "$OUT/summary.txt"
import glob, os
import pandas as pd
rows = []
for path in sorted(glob.glob(os.path.join(os.environ["OUT"], "gate_*", "*", "[0-9]*", "result.csv"))):
    r = pd.read_csv(path).iloc[-1]
    gate, size = path.split(os.sep)[-4:-2]
    if gate[5:] not in os.environ["GATES"].split():
        continue
    rows.append({"d-e": size, "threshold": gate[5:], "precision": r["P"], "recall": r["R"], "F1": r["F1"], "spurious": r["S"],
                 "SHD": r["shd"], "runtime_s": r["time"], "clusters": r["K"], "mean_size": r["V_mean"], "largest": r["V_max"]})
if rows:
    groups = pd.DataFrame(rows).groupby(["d-e", "threshold"])
    columns = ["precision", "recall", "F1", "spurious", "SHD", "runtime_s", "clusters", "mean_size", "largest"]
    summary = pd.DataFrame({c: groups[c].mean().map("{:.3f}".format) + " ± " + groups[c].std().map("{:.3f}".format) for c in columns})
    summary.insert(0, "graphs", groups.size())
    print("mean ± standard deviation over finished graphs")
    print(summary.to_string())
P
if [ $status = 1 ]; then echo "[$(date +%H:%M:%S)] finished, but some runs FAILED"; else echo "[$(date +%H:%M:%S)] all runs finished"; fi
exit $status
