#!/bin/bash
# Tables 8, 9 and 10 of docs/TMLR_2027_DEFT.pdf: ER graphs (A) d=400 and (B) d=500, n=1,000, 10 graphs, the graphs and weights of the Gaussian
# data with exponential (Table 8), Gumbel (Table 9) and uniform noise with variance 1 (Table 10). Needs bash scripts/data.sh.
# One thread per run, CPU only, the settings of the Gaussian data. PC alone is not run: in the original paper it gave no result within 24 hours.
#   deft    DEFT with each solver                         scripts/lib/table2_solvers.sh      RUNS/tables8_10/deft/{noise}/{size}/{solver}/{graph}
#   alone   Varsort, ICALiNGAM, GraN-DAG, GOLEM alone     scripts/lib/standalone_solvers.sh  RUNS/tables8_10/alone/{noise}/{size}/{solver}/{graph}
#           (first every solver on one 50-variable Gaussian graph; stops there if one fails)
# Then the tables, also saved as RUNS/tables8_10/tables8_10.md: python scripts/lib/paper_tables.py tables8_10 --runs RUNS
# The paper's DEFT + PC runs went through scripts/lib/bnlearn_frameworks.sh (legacy/scripts/nongaussian.sh), which calls empirical_DEFT.py --solver pc
# with the same options as scripts/lib/table2_solvers.sh.
# Run from the DEFT folder: bash scripts/tables8_10.sh
# Options: PARTS="deft alone" RUNS=runs/paper NOISES="exp gumbel uniformvar1" SIZES="400-800 500-1000" GRAPHS="0 1 2 3 4 5 6 7 8 9"
#          TIMEOUT=24h (solvers alone) JOBS (default: the default of each part's script)
# Finished runs are skipped when the script is started again.
set -uo pipefail
if [ ! -f empirical_DEFT.py ]; then echo "run this from the DEFT folder"; exit 1; fi
PARTS=${PARTS:-"deft alone"}; RUNS=${RUNS:-runs/paper}; NOISES=${NOISES:-"exp gumbel uniformvar1"}
export SIZES=${SIZES:-"400-800 500-1000"} GRAPHS=${GRAPHS:-"0 1 2 3 4 5 6 7 8 9"} TIMEOUT=${TIMEOUT:-24h}
T=$RUNS/tables8_10; mkdir -p "$T"
status=0
for part in $PARTS; do
  case $part in
    deft)
      for noise in $NOISES; do
        echo "=== [$(date +%H:%M:%S)] DEFT, $noise noise"
        SOLVERS="varsort pc icalingam golem grandag" DATA=$noise OUT=$T/deft/$noise bash scripts/lib/table2_solvers.sh || status=1
      done;;
    alone)
      echo "=== [$(date +%H:%M:%S)] solvers alone"
      SEMS=$NOISES SOLVERS="varsort icalingam grandag golem" OUT=$T/alone bash scripts/lib/standalone_solvers.sh || status=1;;
    *) echo "unknown part $part"; exit 1;;
  esac
done

python scripts/lib/paper_tables.py tables8_10 --runs "$RUNS" | tee "$T/tables8_10.md"
if [ $status = 1 ]; then echo "=== [$(date +%H:%M:%S)] finished, but some runs FAILED or hit the limit"; else echo "=== [$(date +%H:%M:%S)] all runs finished"; fi
exit $status
