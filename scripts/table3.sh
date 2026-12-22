#!/bin/bash
# Table 3 of docs/TMLR_2027_DEFT.pdf: Win95pts, Andes, Link and Munin, linear Gaussian data with edge weights 0.25 to 1, n=10,000, 10 datasets;
# DEFT, HCD, CPA, CAPA and SADA with PC. Needs bash scripts/data.sh. One thread per run, CPU only. Runs stop after TIMEOUT (24 hours):
# SADA had no result on Munin. SADA's theta is 10 on Win95pts and 80 on the others (scripts/lib/bnlearn_frameworks.sh).
#   smoke   every method on one 50-variable ER graph first; stops here if one fails       RUNS/table3_smoke
#   runs    scripts/lib/bnlearn_frameworks.sh                                             RUNS/table3/{network}-gauss-w0.25-1-10000/pc/{method}/{dataset}
# Then the table, also saved as RUNS/table3/table3.md: python scripts/lib/paper_tables.py table3 --runs RUNS
# Run from the DEFT folder: bash scripts/table3.sh
# Options: PARTS="smoke runs" RUNS=runs/paper NAMES="win95pts andes link munin" DATASETS="0 1 2 3 4 5 6 7 8 9"
#          METHODS="deft_search hcd cpa capa sada" (deft_search is DEFT) JOBS=10 TIMEOUT=24h
# Finished runs are skipped when the script is started again.
set -uo pipefail
if [ ! -f empirical_DEFT.py ]; then echo "run this from the DEFT folder"; exit 1; fi
PARTS=${PARTS:-"smoke runs"}; RUNS=${RUNS:-runs/paper}
NAMES=${NAMES:-"win95pts andes link munin"}; DATASETS=${DATASETS:-"0 1 2 3 4 5 6 7 8 9"}; METHODS=${METHODS:-"deft_search hcd cpa capa sada"}
export JOBS=${JOBS:-10} TIMEOUT=${TIMEOUT:-24h} SOLVER=pc THETA=
mkdir -p "$RUNS/table3"
status=0
for part in $PARTS; do
  case $part in
    smoke)   # SADA would not cut 50 variables at 80
      echo "=== [$(date +%H:%M:%S)] test on one graph with 50 variables"
      NAMES=ER DATA=gauss SAMPLES=1000-50-100 DATASETS=0 METHODS="$METHODS" THETA=20 TIMEOUT=20m OUT=$RUNS/table3_smoke \
        bash scripts/lib/bnlearn_frameworks.sh || { echo "=== [$(date +%H:%M:%S)] test FAILED, nothing else was started"; exit 1; };;
    runs)
      echo "=== [$(date +%H:%M:%S)] $NAMES"
      NAMES=$NAMES DATA=gauss-w0.25-1 SAMPLES=10000 DATASETS=$DATASETS METHODS="$METHODS" OUT=$RUNS/table3 \
        bash scripts/lib/bnlearn_frameworks.sh || status=1;;
    *) echo "unknown part $part"; exit 1;;
  esac
done

python scripts/lib/paper_tables.py table3 --runs "$RUNS" | tee "$RUNS/table3/table3.md"
if [ $status = 1 ]; then echo "=== [$(date +%H:%M:%S)] finished, but some runs FAILED or hit the limit"; else echo "=== [$(date +%H:%M:%S)] all runs finished"; fi
exit $status
