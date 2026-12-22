#!/bin/bash
# The numbers of "Empowering prior-aware subroutines" (Section 5 of docs/TMLR_2027_DEFT.pdf): PC inside DEFT with prior knowledge from the earlier
# subproblems (prior) and without (textbook), on the same subproblems; number of PC tests, F1 and SHD. Needs bash scripts/data.sh.
# As in the paper's runs: DEFT with the earlier order search (2 passes of walks, --insertion_rounds 0), on ER (A), Win95pts and Andes (edge
# weights 0.25 to 1) and Link with edge weights 0.5 to 2 (data/link-gauss-10000); runs stop after TIMEOUT (2 hours; one Link dataset did not finish).
#   scripts/lib/deft_v2.sh     RUNS/prior_knowledge/{data}/{prior,textbook}/{dataset}
# Then the numbers, also saved as RUNS/prior_knowledge/prior_knowledge.md: python scripts/lib/paper_tables.py prior_knowledge --runs RUNS
# Run from the DEFT folder: bash scripts/prior_knowledge.sh
# Options: RUNS=runs/paper DATASETS="0 1 2 3 4 5 6 7 8 9" JOBS=12 TIMEOUT=2h. Finished runs are skipped when the script is started again.
set -uo pipefail
if [ ! -f empirical_DEFT.py ]; then echo "run this from the DEFT folder"; exit 1; fi
RUNS=${RUNS:-runs/paper}
DATA="ER-gauss-1000-400-800 win95pts-gauss-w0.25-1-10000 andes-gauss-w0.25-1-10000 link-gauss-10000"
status=0
SMOKE=0 VARIANTS="prior textbook" DATA=$DATA DATASETS=${DATASETS:-"0 1 2 3 4 5 6 7 8 9"} OUT=$RUNS/prior_knowledge \
  bash scripts/lib/deft_v2.sh || status=1
python scripts/lib/paper_tables.py prior_knowledge --runs "$RUNS" | tee "$RUNS/prior_knowledge/prior_knowledge.md"
exit $status
