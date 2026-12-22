#!/bin/bash
# Ablation, the components of practical DEFT (not in the paper yet): DEFT with PC (empirical_DEFT.py --solver pc, its PC with prior
# knowledge) with one component changed at a time, on the synthetic data of Table 2: (A) d=400 and (B) d=500, ER, n=1,000, 10 graphs.
# DATA can add the networks of Table 3 (win95pts andes link munin). Needs bash scripts/data.sh. One thread per run, CPU only.
# Variants (VARIANTS):
#   full        practical DEFT as in the paper: signature groups, 2 passes of walks, then insertion rounds
#   walks       order search with the walks only, no insertion rounds (--insertion_rounds 0): the search of the earlier results
#   no_search   no order search: groups in the order of their characteristic number (--refine_passes 0 --insertion_rounds 0)
#   singleton   one variable per group instead of signature groups, full order search (--grouping singleton)
# Parts (PARTS):
#   smoke   full on graph 0 of (B): its graph.csv and groups.csv must equal those of DEFT's run for Table 2 (when it exists)
#   runs    RUNS/ablation_components/{data}/{variant}/{dataset}: graph.csv, groups.csv, result.json; (B) first
# Then the tables, also saved as RUNS/ablation_components/ablation_components.md: python scripts/lib/paper_tables.py ablation_components --runs RUNS
# Run from the DEFT folder: bash scripts/ablation_components.sh
# Options: PARTS="smoke runs" RUNS=runs/paper VARIANTS="full walks no_search singleton" DATA="ER-500 ER-400"
#          DATASETS="0 1 2 3 4 5 6 7 8 9" JOBS=8 TIMEOUT=24h
# Finished runs are skipped when the script is started again.
set -uo pipefail
if [ ! -f empirical_DEFT.py ]; then echo "run this from the DEFT folder"; exit 1; fi
PARTS=${PARTS:-"smoke runs"}; RUNS=${RUNS:-runs/paper}; VARIANTS=${VARIANTS:-"full walks no_search singleton"}
DATA=${DATA:-"ER-500 ER-400"}; DATASETS=${DATASETS:-"0 1 2 3 4 5 6 7 8 9"}; JOBS=${JOBS:-8}
export TIMEOUT=${TIMEOUT:-24h} OUT=$RUNS/ablation_components PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CASTLE_BACKEND=pytorch \
       CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"

folder() {  # short name -> data folder
  case $1 in
    ER-400) echo ER-gauss-1000-400-800;;
    ER-500) echo ER-gauss-1000-500-1000;;
    *)      echo "$1-gauss-w0.25-1-10000";;
  esac
}
flags() {  # variant -> options of empirical_DEFT.py
  case $1 in
    full)      echo "";;
    walks)     echo "--insertion_rounds 0";;
    no_search) echo "--refine_passes 0 --insertion_rounds 0";;
    singleton) echo "--grouping singleton";;
    *)         echo "unknown variant $1" >&2; return 1;;
  esac
}
export -f folder flags

one() {  # data folder, variant, dataset
  data=data/$1/$3; dir=$OUT/$1/$2/$3; log=$dir/run.log; name="$1 $2 dataset $3"
  if [ -s "$dir/result.json" ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  options=$(flags "$2") || return 1
  cmd="python empirical_DEFT.py --solver pc $options --data_path $data/data.csv --groundtruth_path $data/groundtruth.csv --out_dir $dir"
  mkdir -p "$dir"
  { echo "# Purpose: ablation of DEFT's components, variant $2, data $1, dataset $3"; echo "# Bash Command: timeout $TIMEOUT $cmd"; echo "# Log:"; } > "$log"
  if ! timeout -k 60 "$TIMEOUT" $cmd >> "$log" 2>&1; then
    echo "[$(date +%H:%M:%S)] $name FAILED or stopped after $TIMEOUT: $(tail -n 1 "$log" | cut -c1-160)"; return 1; fi
  echo "[$(date +%H:%M:%S)] $name:$(grep -E '"(runtime_seconds|F1)"' "$dir/result.json" | tr -d '\n' | tr -s ' ')"
}
export -f one

for v in $VARIANTS; do flags "$v" > /dev/null || exit 1; done
for x in $DATA; do f=$(folder "$x"); if [ ! -s "data/$f/0/data.csv" ]; then echo "missing data/$f: run bash scripts/data.sh"; exit 1; fi; done

status=0
for part in $PARTS; do
  case $part in
    smoke)
      echo "=== [$(date +%H:%M:%S)] test: full on graph 0 of (B), d=500, n=1,000"
      test_dir=${OUT}_smoke; reference=$RUNS/table2/deft/500-1000/pc/0
      if [ ! -s "$reference/graph.csv" ]; then reference=runs/empirical_DEFT/fast_search/table2/500-1000/pc/0; fi
      python empirical_DEFT.py --solver pc --data_path data/ER-gauss-1000-500-1000/0/data.csv \
        --groundtruth_path data/ER-gauss-1000-500-1000/0/groundtruth.csv --out_dir "$test_dir" > "$test_dir.log" 2>&1 \
        || { echo "=== test FAILED, see $test_dir.log"; exit 1; }
      if [ -s "$reference/graph.csv" ]; then
        if cmp -s "$test_dir/graph.csv" "$reference/graph.csv" && cmp -s "$test_dir/groups.csv" "$reference/groups.csv"; then
          echo "=== test ok: same graph and groups as $reference"
        else echo "=== test FAILED: graph.csv or groups.csv differs from $reference"; exit 1; fi
      else echo "=== test ran; no DEFT run of Table 2 to compare with"; fi;;
    runs)
      echo "=== [$(date +%H:%M:%S)] variants: $VARIANTS; data: $DATA; output folder: $OUT, $JOBS jobs at a time"
      for x in $DATA; do for v in $VARIANTS; do for i in $DATASETS; do echo "$(folder "$x") $v $i"; done; done; done \
        | xargs -P "$JOBS" -n 3 bash -c 'one "$0" "$1" "$2"' || status=1;;
    *) echo "unknown part $part"; exit 1;;
  esac
done

python scripts/lib/paper_tables.py ablation_components --runs "$RUNS" | tee "$OUT/ablation_components.md"
if [ $status = 1 ]; then echo "=== [$(date +%H:%M:%S)] finished, but some runs FAILED or hit the limit"; else echo "=== [$(date +%H:%M:%S)] all runs finished"; fi
exit $status
