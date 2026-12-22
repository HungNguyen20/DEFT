#!/bin/bash
# Figure 4 of docs/TMLR_2027_DEFT.pdf: number, mean size and largest size of the subproblems of DEFT, HCD, CPA, CAPA and SADA, from the runs
# with PC of scripts/table2.sh (ER graphs) and scripts/table3.sh (bnlearn networks); nothing is run here.
# Writes RUNS/figure4/subproblem_sizes.svg and subproblem_sizes.csv (the plotted numbers). docs/figures has the paper's version.
# Run from the DEFT folder: bash scripts/figure4.sh      Options: RUNS=runs/paper
set -uo pipefail
RUNS=${RUNS:-runs/paper}
python scripts/lib/plot_subproblem_sizes.py "$RUNS/figure4" --runs "$RUNS"
