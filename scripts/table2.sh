#!/bin/bash
# Table 2 of docs/TMLR_2027_DEFT.pdf: ER graphs (A) d=400, 800 edges and (B) d=500, 1000 edges, Gaussian noise, n=1,000, 10 graphs.
# PC, ICALiNGAM, GOLEM, Varsort and GraN-DAG alone, inside DEFT, and inside HCD, CPA, CAPA and SADA. Needs bash scripts/data.sh.
# One thread per run, CPU only. Settings: Table 6 of the paper, set in empirical_DEFT.py, utils/local_discovery.py, utils/framework_solvers.py
# and scripts/lib/standalone_solver.py. Parts, in this order (PARTS):
#   smoke      each framework with each solver on one 50-variable graph, with checks; stops here if one fails    RUNS/table2/smoke
#   deft       DEFT with each solver                          scripts/lib/table2_solvers.sh    RUNS/table2/deft/{size}/{solver}/{graph}
#   pc         HCD (the authors' code), CPA, CAPA, SADA with PC
#              scripts/lib/{hcd_authors,cpa_faithful,capa_faithful,sada_faithful}.sh
#              RUNS/table2/frameworks/pc/hcd/gate_0.0001/{size}/{graph} and RUNS/table2/frameworks/pc/{cpa,capa,sada}/{size}/{graph}
#   solvers    HCD, CPA, CAPA, SADA with Varsort, ICALiNGAM, GOLEM, GraN-DAG
#              scripts/lib/frameworks_solver.sh                RUNS/table2/frameworks/{solver}/{size}/{method}/{graph}
#   alone      Varsort, ICALiNGAM, GraN-DAG, GOLEM alone      scripts/lib/standalone_solvers.sh  RUNS/table2/alone/gauss/{size}/{solver}/{graph}
#   pc_alone   PC alone, causal-learn as in baseline.py       scripts/lib/rerun_pc.sh            RUNS/table2/alone_pc/{size}/causallearn/{graph}
# Then the table, also saved as RUNS/table2/table2.md: python scripts/lib/paper_tables.py table2 --runs RUNS
# In the paper, PC, ICALiNGAM, Varsort and GraN-DAG alone are the values of the original paper (docs/DEFT.pdf); GOLEM alone is ours.
# GOLEM inside the frameworks stops after GOLEM_TIMEOUT (2 hours): the footnote of Table 2 (CPA and CAPA). Every other run stops after TIMEOUT.
# Run from the DEFT folder: bash scripts/table2.sh
# Options: PARTS="smoke deft pc solvers alone pc_alone" RUNS=runs/paper SIZES="400-800 500-1000" GRAPHS="0 1 2 3 4 5 6 7 8 9"
#          TIMEOUT=24h GOLEM_TIMEOUT=2h JOBS (default: the default of each part's script)
# Finished runs are skipped when the script is started again.
set -uo pipefail
if [ ! -f empirical_DEFT.py ]; then echo "run this from the DEFT folder"; exit 1; fi
PARTS=${PARTS:-"smoke deft pc solvers alone pc_alone"}; RUNS=${RUNS:-runs/paper}; GOLEM_TIMEOUT=${GOLEM_TIMEOUT:-2h}
export SIZES=${SIZES:-"400-800 500-1000"} GRAPHS=${GRAPHS:-"0 1 2 3 4 5 6 7 8 9"} TIMEOUT=${TIMEOUT:-24h} SMOKE=0
T=$RUNS/table2; mkdir -p "$T"
FRAMEWORKS_PC="hcd_authors cpa_faithful capa_faithful sada_faithful"     # their scripts; the method is the part before _
FRAMEWORK_SOLVERS="varsort icalingam golem grandag"                       # in the frameworks, besides PC
status=0
step() {  # title, command...
  local title=$1; shift
  echo "=== [$(date +%H:%M:%S)] $title"
  "$@" || { echo "=== [$(date +%H:%M:%S)] FAILED or stopped: $title"; status=1; }
}

for part in $PARTS; do
  case $part in
    smoke)
      ok=1
      for f in $FRAMEWORKS_PC; do SMOKE=1 OUT=$T/smoke/pc/${f%%_*} bash scripts/lib/$f.sh || ok=0; done
      for s in $FRAMEWORK_SOLVERS; do SMOKE=1 SOLVER=$s OUT=$T/smoke/$s bash scripts/lib/frameworks_solver.sh || ok=0; done
      if [ $ok = 0 ]; then echo "=== [$(date +%H:%M:%S)] smoke tests FAILED, nothing else was started"; exit 1; fi;;
    deft)
      step "DEFT" env SOLVERS="varsort pc icalingam golem grandag" DATA=gauss OUT=$T/deft bash scripts/lib/table2_solvers.sh;;
    pc)
      for f in $FRAMEWORKS_PC; do step "${f%%_*} with PC" env OUT=$T/frameworks/pc/${f%%_*} bash scripts/lib/$f.sh; done;;
    solvers)
      for s in $FRAMEWORK_SOLVERS; do
        limit=$TIMEOUT; if [ "$s" = golem ]; then limit=$GOLEM_TIMEOUT; fi
        step "HCD, CPA, CAPA and SADA with $s" env SOLVER=$s METHODS="hcd cpa capa sada" TIMEOUT=$limit OUT=$T/frameworks/$s \
          bash scripts/lib/frameworks_solver.sh
      done;;
    alone)
      step "solvers alone" env SEMS=gauss SOLVERS="varsort icalingam grandag golem" OUT=$T/alone bash scripts/lib/standalone_solvers.sh;;
    pc_alone)
      step "PC alone" env MODES=causallearn OUT=$T/alone_pc bash scripts/lib/rerun_pc.sh;;
    *) echo "unknown part $part"; exit 1;;
  esac
done

python scripts/lib/paper_tables.py table2 --runs "$RUNS" | tee "$T/table2.md"
if [ $status = 1 ]; then echo "=== [$(date +%H:%M:%S)] finished, but some runs FAILED or hit the limit"; else echo "=== [$(date +%H:%M:%S)] all runs finished"; fi
exit $status
