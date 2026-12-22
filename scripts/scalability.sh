#!/bin/bash
# Ablation, scalability of DEFT's decomposition in the number of variables d (not in the paper yet): ER graphs with d = 100, 250, 500, ..., 2000
# variables and 2d edges, linear Gaussian, n = 5,000 samples, the first 5 graphs. Only the decomposition runs (steps 1 to 4 of practical DEFT,
# scripts/lib/deft_decomposition.py), no local solver; HCD's decomposition on the same data for comparison (the authors' splitting,
# scripts/lib/hcd_decomposition.py, threshold 1e-4). Measured: decomposition time and subproblem sizes. One thread per run, CPU only.
#   data     scripts/lib/gen_table2_data.sh: data/ER-gauss-5000-{d}-{2d}, graphs 0 to 4 (seeds 2025 + i)
#   smoke    the decomposition on graph 0 of (B), d=500, n=1,000: its groups.csv must equal that of DEFT's run for Table 2 (when it exists)
#   runs     RUNS/scalability/ER-gauss-5000-{d}-{2d}/{graph}: groups.csv and result.json; largest d first
#   hcd_smoke  HCD's decomposition on graph 0 of (B), d=500, n=1,000: its clusters must match those of the HCD run for Table 2 (when it exists)
#   hcd      RUNS/scalability_hcd/ER-gauss-5000-{d}-{2d}/{graph}: clusters.csv and result.json; largest d first
#   figure   RUNS/scalability/scalability.{pdf,png,csv}: decomposition time and box plots of the subproblem sizes against d, DEFT and HCD
#            (scripts/lib/plot_scalability.py, needs matplotlib); RUNS/scalability/scalability_steps.{png,csv}: DEFT's time per step,
#            stacked (scripts/lib/plot_scalability_steps.py)
# Then the table, also saved as RUNS/scalability/scalability.md: python scripts/lib/paper_tables.py scalability --runs RUNS
# Run from the DEFT folder: bash scripts/scalability.sh
# Options: PARTS="data smoke runs hcd_smoke hcd figure" RUNS=runs/paper DS="100 250 500 750 1000 1250 1500 1750 2000" GRAPHS="0 1 2 3 4" JOBS=8
#          TIMEOUT=24h HCD_DIR=HCD
# Finished runs are skipped when the script is started again.
set -uo pipefail
if [ ! -f empirical_DEFT.py ]; then echo "run this from the DEFT folder"; exit 1; fi
PARTS=${PARTS:-"data smoke runs hcd_smoke hcd figure"}; RUNS=${RUNS:-runs/paper}; DS=${DS:-"100 250 500 750 1000 1250 1500 1750 2000"}
GRAPHS=${GRAPHS:-"0 1 2 3 4"}; JOBS=${JOBS:-8}; N=5000
export TIMEOUT=${TIMEOUT:-24h} OUT=$RUNS/scalability PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OUT_HCD=$RUNS/scalability_hcd HCD_DIR=${HCD_DIR:-HCD} CASTLE_BACKEND=pytorch CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT"

one() {  # d, graph
  data=data/ER-gauss-5000-$1-$(($1 * 2))/$2; dir=$OUT/ER-gauss-5000-$1-$(($1 * 2))/$2; log=$dir/run.log; name="d=$1 graph $2"
  if [ -s "$dir/result.json" ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  cmd="python scripts/lib/deft_decomposition.py --data_path $data/data.csv --out_dir $dir"
  mkdir -p "$dir"
  { echo "# Purpose: DEFT's decomposition alone, ER graph, d = $1, n = 5,000, graph $2"; echo "# Bash Command: timeout $TIMEOUT $cmd"; echo "# Log:"; } > "$log"
  if ! timeout -k 60 "$TIMEOUT" $cmd >> "$log" 2>&1; then
    echo "[$(date +%H:%M:%S)] $name FAILED or stopped after $TIMEOUT: $(tail -n 1 "$log" | cut -c1-160)"; return 1; fi
  echo "[$(date +%H:%M:%S)] $name:$(grep -E '"(runtime_seconds|groups|group_links)"' "$dir/result.json" | head -3 | tr -d '\n' | tr -s ' ')"
}
export -f one

one_hcd() {  # d, graph
  data=data/ER-gauss-5000-$1-$(($1 * 2))/$2; dir=$OUT_HCD/ER-gauss-5000-$1-$(($1 * 2))/$2; log=$dir/run.log; name="HCD d=$1 graph $2"
  if [ -s "$dir/result.json" ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  cmd="python scripts/lib/hcd_decomposition.py --hcd_dir $HCD_DIR --data_path $data/data.csv --out_dir $dir"
  mkdir -p "$dir"
  { echo "# Purpose: HCD's decomposition alone (authors' code), ER graph, d = $1, n = 5,000, graph $2"; echo "# Bash Command: timeout $TIMEOUT $cmd"; echo "# Log:"; } > "$log"
  if ! timeout -k 60 "$TIMEOUT" $cmd >> "$log" 2>&1; then
    echo "[$(date +%H:%M:%S)] $name FAILED or stopped after $TIMEOUT: $(tail -n 1 "$log" | cut -c1-160)"; return 1; fi
  echo "[$(date +%H:%M:%S)] $name: $(tail -n 1 "$log")"
}
export -f one_hcd

status=0
for part in $PARTS; do
  case $part in
    data)
      echo "=== [$(date +%H:%M:%S)] data"
      COUNT=$(echo $GRAPHS | wc -w) NS=$N DS="$DS" TYPES=ER SEMS=gauss bash scripts/lib/gen_table2_data.sh || { echo "=== data FAILED"; exit 1; };;
    smoke)
      echo "=== [$(date +%H:%M:%S)] test: decomposition of graph 0 of (B), d=500, n=1,000"
      test_dir=${OUT}_smoke; reference=$RUNS/table2/deft/500-1000/pc/0/groups.csv
      if [ ! -s "$reference" ]; then reference=runs/empirical_DEFT/fast_search/table2/500-1000/pc/0/groups.csv; fi
      python scripts/lib/deft_decomposition.py --data_path data/ER-gauss-1000-500-1000/0/data.csv --out_dir "$test_dir" > "$test_dir.log" 2>&1 \
        || { echo "=== test FAILED, see $test_dir.log"; exit 1; }
      if [ -s "$reference" ]; then
        if cmp -s "$test_dir/groups.csv" "$reference"; then echo "=== test ok: same groups and parent groups as $reference"
        else echo "=== test FAILED: groups.csv differs from $reference"; exit 1; fi
      else echo "=== test ran; no DEFT run of Table 2 to compare with"; fi;;
    runs)
      echo "=== [$(date +%H:%M:%S)] output folder: $OUT, $JOBS jobs at a time"
      for d in $(echo $DS | tr ' ' '\n' | sort -rn); do for g in $GRAPHS; do echo "$d $g"; done; done \
        | xargs -P "$JOBS" -n 2 bash -c 'one "$0" "$1"' || status=1;;
    hcd_smoke)
      echo "=== [$(date +%H:%M:%S)] test: HCD's decomposition of graph 0 of (B), d=500, n=1,000"
      if [ ! -f "$HCD_DIR/model.py" ]; then echo "=== no model.py in $HCD_DIR: set HCD_DIR to the clone of the authors' repository"; exit 1; fi
      test_dir=${OUT_HCD}_smoke; reference=$RUNS/table2/frameworks/pc/hcd/gate_0.0001/500-1000/0/result.csv
      if [ ! -s "$reference" ]; then reference=runs/frameworks/hcd_authors/gate_0.0001/500-1000/0/result.csv; fi
      python scripts/lib/hcd_decomposition.py --hcd_dir "$HCD_DIR" --data_path data/ER-gauss-1000-500-1000/0/data.csv --out_dir "$test_dir" \
        > "$test_dir.log" 2>&1 || { echo "=== test FAILED, see $test_dir.log"; exit 1; }
      if [ -s "$reference" ]; then
        python - "$test_dir/result.json" "$reference" <<'P' || { echo "=== test FAILED: clusters differ from $reference"; exit 1; }
import csv, json, sys
sizes = json.load(open(sys.argv[1]))["statistics"]["subproblem_sizes"]
row = list(csv.DictReader(open(sys.argv[2])))[-1]
mine, theirs = (len(sizes), sum(sizes) / len(sizes), max(sizes)), (int(row["K"]), float(row["V_mean"]), int(float(row["V_max"])))
print(f"=== clusters, mean size, largest: {mine[0]}, {mine[1]:.4f}, {mine[2]} here; {theirs[0]}, {theirs[1]:.4f}, {theirs[2]} in the Table 2 run")
sys.exit(0 if mine[0] == theirs[0] and mine[2] == theirs[2] and abs(mine[1] - theirs[1]) < 1e-9 else 1)
P
        echo "=== test ok: same clusters as $reference"
      else echo "=== test ran; no HCD run of Table 2 to compare with"; fi;;
    hcd)
      echo "=== [$(date +%H:%M:%S)] HCD, output folder: $OUT_HCD, $JOBS jobs at a time"
      for d in $(echo $DS | tr ' ' '\n' | sort -rn); do for g in $GRAPHS; do echo "$d $g"; done; done \
        | xargs -P "$JOBS" -n 2 bash -c 'one_hcd "$0" "$1"' || status=1;;
    figure)
      echo "=== [$(date +%H:%M:%S)] figure"
      python scripts/lib/plot_scalability.py --runs "$RUNS" || status=1
      python scripts/lib/plot_scalability_steps.py --runs "$RUNS" || status=1;;
    *) echo "unknown part $part"; exit 1;;
  esac
done

python scripts/lib/paper_tables.py scalability --runs "$RUNS" | tee "$OUT/scalability.md"
if [ $status = 1 ]; then echo "=== [$(date +%H:%M:%S)] finished, but something FAILED"; else echo "=== [$(date +%H:%M:%S)] all finished"; fi
exit $status
