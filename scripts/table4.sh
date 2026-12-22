#!/bin/bash
# Table 4 of docs/TMLR_2027_DEFT.pdf: rounds r of DEFT's order search and number of groups K, from the runs of DEFT with PC
# of scripts/table2.sh (ER graphs) and scripts/table3.sh (bnlearn networks); nothing is run here. Saved as RUNS/table4.md.
# Run from the DEFT folder: bash scripts/table4.sh      Options: RUNS=runs/paper
set -uo pipefail
RUNS=${RUNS:-runs/paper}; mkdir -p "$RUNS"
python scripts/lib/paper_tables.py table4 --runs "$RUNS" | tee "$RUNS/table4.md"
