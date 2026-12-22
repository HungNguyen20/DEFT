#!/bin/bash
# Every dataset of docs/TMLR_2027_DEFT.pdf (Table 5), plus the 50-variable graphs of the tests that the other scripts run first.
#   ER (A) d=400, 800 edges and (B) d=500, 1000 edges, n=1,000, 10 graphs, Gaussian noise    data/ER-gauss-1000-{d}-{2d}              Tables 2, 4, Figure 4, Section 5
#   the same graphs and weights with exponential, Gumbel and uniform (variance 1) noise     data/ER-{exp,gumbel,uniformvar1}-1000-...  Tables 8 to 10
#   bipartite and scale-free graphs, d=400 and 500, n=1,000, 10 graphs (the first 5 used)  data/{BP,SF}-gauss-1000-...              Table 7
#   Win95pts, Andes, Link and Munin, n=10,000, 10 datasets, edge weights 0.25 to 1          data/{network}-gauss-w0.25-1-10000      Tables 3, 4, Figure 4, Section 5
#   Link with edge weights 0.5 to 2, the generator's default, n=10,000, 10 datasets         data/link-gauss-10000                  Section 5 only (as in the paper's runs)
#   ER and BP graphs with 50 variables, n=1,000                                             data/{ER,BP}-gauss-1000-50-100          tests before the runs
# Generators: scripts/lib/gen_table2_data.sh (NOTEARS generator, seeds 2025 + i) and scripts/lib/gen_bnlearn_data.py (needs data/bnlearn/*.bif).
# Datasets that are already complete are checked and left untouched, so this is safe to repeat.
# Run from the DEFT folder: bash scripts/data.sh
set -uo pipefail
if [ ! -f empirical_DEFT.py ]; then echo "run this from the DEFT folder"; exit 1; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
status=0
step() {  # title, command...
  local title=$1; shift
  echo "=== [$(date +%H:%M:%S)] $title"
  "$@" || { echo "=== [$(date +%H:%M:%S)] FAILED: $title"; status=1; }
}
# the Gaussian ER data first: the non-Gaussian data are checked against its graphs
step "ER graphs, Gaussian noise" env NS=1000 DS="400 500" TYPES=ER SEMS=gauss bash scripts/lib/gen_table2_data.sh
step "ER graphs, non-Gaussian noise" env NS=1000 DS="400 500" TYPES=ER SEMS="exp gumbel uniformvar1" bash scripts/lib/gen_table2_data.sh
step "bipartite and scale-free graphs" env NS=1000 DS="400 500" TYPES="BP SF" SEMS=gauss bash scripts/lib/gen_table2_data.sh
step "50 variables, for the tests" env NS=1000 DS=50 TYPES="ER BP" SEMS=gauss bash scripts/lib/gen_table2_data.sh
step "bnlearn networks" python scripts/lib/gen_bnlearn_data.py --kind gauss --n 10000 --weights 0.25 1 --names win95pts andes link munin
step "Link with edge weights 0.5 to 2" python scripts/lib/gen_bnlearn_data.py --kind gauss --n 10000 --names link
if [ $status = 1 ]; then echo "=== [$(date +%H:%M:%S)] finished, but something FAILED"; else echo "=== [$(date +%H:%M:%S)] all data ready"; fi
exit $status
