#!/bin/bash
# Datasets of Table 2 in docs/DEFT.pdf: linear Gaussian additive noise on Erdos-Renyi graphs, 1,000 samples, 10 graphs each.
#   (A) d = 400, 800 edges     data/ER-gauss-1000-400-800/{0..9}/
#   (B) d = 500, 1000 edges    data/ER-gauss-1000-500-1000/{0..9}/
# TYPES="BP SF" makes bipartite and scale-free graphs instead (Tables 9 and 10): data/{BP,SF}-gauss-1000-{d}-{2d}/. The scale-free
# generator gives every new variable two edges, which makes 2d - 3 edges in total.
# SEMS="exp gumbel uniform" replaces the Gaussian noise (non-Gaussian data, as in Table 7): data/{ER,BP,SF}-{exp,gumbel,uniform}-1000-{d}-{2d}/.
# Exponential with scale 1, Gumbel with scale 1, uniform on (-1, 1); SEMS=uniformvar1 is uniform with variance 1 as for the Gaussian noise. The seeds are the same and the graph and the weights are drawn before
# the noise, so the graphs and weights are those of the Gaussian data; the check compares the graphs.
# Same generator and seeds (2025 + i) as the NOTEARS section of utils/gendata.ipynb, through legacy/gen_synthetic.py.
# Datasets that are already complete are checked and left untouched, so this is safe to repeat.
# Run from the DEFT folder: bash scripts/lib/gen_table2_data.sh
# Options: NS="1000" (NS="1000 10000" adds 10,000-sample versions of the same graphs, which are not part of Table 2) DS="400 500"
#          TYPES="ER" SEMS="gauss" COUNT=10 (graphs per folder; fewer gives the first ones, same seeds)
set -euo pipefail
NS=${NS:-1000}; DS=${DS:-"400 500"}; TYPES=${TYPES:-ER}; SEMS=${SEMS:-gauss}; graphs=${COUNT:-10}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

check() {  # folder, samples, variables, edges
  python - "$@" "$graphs" <<'PY'
import os, sys
import networkx as nx
import numpy as np
import pandas as pd
folder, n, d, edges, graphs = sys.argv[1], *map(int, sys.argv[2:])
graph_type, noise = os.path.basename(folder).split("-")[:2]
gaussian = os.path.join(os.path.dirname(folder), os.path.basename(folder).replace(f"{graph_type}-{noise}-", f"{graph_type}-gauss-", 1))
for i in range(graphs):
    files = [os.path.join(folder, str(i), name) for name in ("data.csv", "groundtruth.csv")]
    for path in files:
        if not os.path.isfile(path):
            sys.exit(f"  missing: {path}")
    X, B = (pd.read_csv(path) for path in files)
    problems = [text for bad, text in [
        (X.shape != (n, d), f"data has shape {X.shape}"),
        (B.shape != (d, d), f"graph has shape {B.shape}"),
        (list(X.columns) != list(B.columns), "data and graph have different columns"),
        (not all(np.issubdtype(t, np.number) for t in X.dtypes) or not np.isfinite(X.to_numpy(dtype=float)).all(), "data is not finite"),
        (not np.isin(B.to_numpy(), [0, 1]).all(), "graph is not binary")] if bad]
    if not problems:
        G = nx.from_numpy_array(B.to_numpy(), create_using=nx.DiGraph)
        expected = 2 * d - 3 if os.path.basename(folder).startswith("SF-") else edges
        if G.number_of_edges() != expected or not nx.is_directed_acyclic_graph(G):
            problems = [f"graph has {G.number_of_edges()} edges, acyclic: {nx.is_directed_acyclic_graph(G)}"]
    reference = os.path.join(gaussian, str(i), "groundtruth.csv")
    if not problems and noise != "gauss" and os.path.isfile(reference) and not B.equals(pd.read_csv(reference)):
        problems = [f"graph differs from {reference}"]
    if problems:
        sys.exit(f"  {folder}/{i}: " + "; ".join(problems))
print(f"  {folder}: {graphs} graphs, {n} samples, {d} variables, {G.number_of_edges()} edges, all acyclic")
PY
}

for type in $TYPES; do for sem in $SEMS; do for n in $NS; do
  for d in $DS; do
    edges=$((2 * d)); folder=data/$type-$sem-$n-$d-$edges
    echo "[$(date +%H:%M:%S)] $folder"
    if check "$folder" "$n" "$d" "$edges"; then
      echo "  already complete, left untouched"
    elif compgen -G "$folder/*/*.csv" > /dev/null && [ "${REGENERATE:-0}" != 1 ]; then
      echo "  incomplete or different files exist. Look at them first; REGENERATE=1 overwrites graphs 0 to $((graphs - 1))"; exit 1
    else
      python -m legacy.gen_synthetic --n "$n" --d "$d" --s0 "$edges" --graph_type "$type" --sem_type "$sem" --num_datasets "$graphs"
      check "$folder" "$n" "$d" "$edges"
    fi
  done
done; done; done
echo "[$(date +%H:%M:%S)] DONE"
