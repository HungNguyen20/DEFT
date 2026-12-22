#!/bin/bash
# Table 7 of docs/TMLR_2027_DEFT.pdf: bipartite (BP) and scale-free (SF) graphs, d=400 and d=500, two edges per variable, n=1,000, linear
# Gaussian, the first 5 graphs; DEFT, HCD, CPA, CAPA and SADA with PC. Needs bash scripts/data.sh. One thread per run, CPU only.
# Same settings as on the ER graphs, through scripts/lib/bnlearn_frameworks.sh. SF can be slow: its hubs have many neighbours, which is hard for PC.
#   smoke   every method on one 50-variable BP graph first; stops here if one fails     RUNS/table7_smoke
#   runs    RUNS/table7/{400-800,500-1000}/{BP,SF}-gauss-1000-{size}/pc/{method}/{graph}
# Then the table, also saved as RUNS/table7/table7.md: python scripts/lib/paper_tables.py table7 --runs RUNS
# Run from the DEFT folder: bash scripts/table7.sh
# Options: PARTS="smoke runs" RUNS=runs/paper JOBS=12 GRAPHS="0 1 2 3 4" (up to 9) TYPES="BP SF" METHODS="deft_search hcd cpa capa sada" TIMEOUT=24h
# Finished runs are skipped when the script is started again.
set -uo pipefail
if [ ! -f empirical_DEFT.py ]; then echo "run this from the DEFT folder"; exit 1; fi
PARTS=${PARTS:-"smoke runs"}; RUNS=${RUNS:-runs/paper}; JOBS=${JOBS:-12}; GRAPHS=${GRAPHS:-"0 1 2 3 4"}; TYPES=${TYPES:-"BP SF"}
export METHODS=${METHODS:-"deft_search hcd cpa capa sada"} TIMEOUT=${TIMEOUT:-24h} SOLVER=pc DATA=gauss THETA=
mkdir -p "$RUNS/table7"

run() {  # size, graph type, jobs
  NAMES=$2 SAMPLES=1000-$1 DATASETS=$GRAPHS JOBS=$3 OUT=$RUNS/table7/$1 bash scripts/lib/bnlearn_frameworks.sh
}

status=0
for part in $PARTS; do
  case $part in
    smoke)   # SADA would not cut 50 variables at its usual 80
      echo "=== [$(date +%H:%M:%S)] test on one graph with 50 variables"
      NAMES=BP SAMPLES=1000-50-100 DATASETS=0 THETA=20 TIMEOUT=20m JOBS=$JOBS OUT=$RUNS/table7_smoke bash scripts/lib/bnlearn_frameworks.sh \
        || { echo "=== [$(date +%H:%M:%S)] test FAILED, nothing else was started"; exit 1; };;
    runs)
      for type in $TYPES; do
        echo "=== [$(date +%H:%M:%S)] $type"
        if [ "$type" = SF ]; then                      # both sizes at the same time, so that a few very slow runs do not hold up the rest
          run 400-800 SF $(((JOBS + 1) / 2)) & first=$!
          run 500-1000 SF $(((JOBS + 1) / 2)) || status=1
          wait $first || status=1
        else
          run 400-800 "$type" "$JOBS" || status=1
          run 500-1000 "$type" "$JOBS" || status=1
        fi
      done;;
    *) echo "unknown part $part"; exit 1;;
  esac
done

python scripts/lib/paper_tables.py table7 --runs "$RUNS" | tee "$RUNS/table7/table7.md"
if [ $status = 1 ]; then echo "=== [$(date +%H:%M:%S)] finished, but some runs FAILED or hit the limit"; else echo "=== [$(date +%H:%M:%S)] all runs finished"; fi
exit $status
