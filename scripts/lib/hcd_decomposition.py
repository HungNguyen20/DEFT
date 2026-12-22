"""
The decomposition of HCD alone, with the code published by its authors (https://github.com/HITshenrj/HCD, class SAHCD in model.py):
their constructor (correlation matrix) and their method seperate_data (marginal Fisher-z tests on all pairs, pruning of unshielded paths,
clusters), without the local solver and without merging. Their files are imported as they are; nothing in their folder is changed,
and seperate_data writes no files. Same splitting as scripts/lib/hcd_authors.py, which runs their whole method.
Writes to --out_dir:
    clusters.csv  one line per cluster: its variables, separated by spaces
    result.json   runtime_seconds: constructor and seperate_data (from the data matrix in memory to the clusters; no reading, no writing);
                  statistics: n, d, groups (number of clusters), pre_gate, and subproblem_sizes, one per cluster: the columns their method
                  gives to the local solver (clusters of size 1 included)
Run from the DEFT folder; see scripts/scalability.sh:
    python scripts/lib/hcd_decomposition.py --hcd_dir HCD --data_path data/ER-gauss-5000-500-1000/0/data.csv --out_dir runs/example
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--hcd_dir", type=str, required=True, help="Clone of the authors' repository.")
parser.add_argument("--data_path", type=str, required=True)
parser.add_argument("--out_dir", type=str, required=True)
parser.add_argument("--pre_gate", type=float, default=1e-4, help="Their marginal tests: independent iff p > pre_gate. 1e-4 as in hcd_authors.sh.")
options = parser.parse_args()

sys.dont_write_bytecode = True                  # leave no files in their folder
os.environ.setdefault("CASTLE_BACKEND", "pytorch")
sys.path.insert(0, os.path.abspath(options.hcd_dir))
import model as authors

if os.path.dirname(os.path.abspath(authors.__file__)) != os.path.abspath(options.hcd_dir):
    raise RuntimeError(f"wrong model.py: {authors.__file__}")

X = pd.read_csv(options.data_path).to_numpy(dtype=float)
n, d = X.shape
settings = SimpleNamespace(method="PC", pre_gate=options.pre_gate, pc_alpha=0.3, thresh=0.3, golem_epoch=5000, lr=0.05)

start = time.perf_counter()
hcd = authors.SAHCD(X, np.zeros((d, d)), settings)
clusters = hcd.seperate_data()
elapsed = time.perf_counter() - start

sizes = [len(c) for c in clusters]
report = {"data_path": options.data_path, "runtime_seconds": elapsed,
          "statistics": {"n": n, "d": d, "groups": len(clusters), "pre_gate": options.pre_gate, "subproblem_sizes": sizes}}
os.makedirs(options.out_dir, exist_ok=True)
for name, write in (("clusters.csv", lambda f: f.writelines(" ".join(map(str, sorted(c))) + "\n" for c in clusters)),
                    ("result.json", lambda f: json.dump(report, f, indent=2))):
    temporary = os.path.join(options.out_dir, name + ".tmp")
    with open(temporary, "w") as f:
        write(f)
    os.replace(temporary, os.path.join(options.out_dir, name))
print(json.dumps({"runtime_seconds": elapsed, "groups": len(clusters), "size_mean": float(np.mean(sizes)), "size_max": max(sizes),
                  "size_1": sizes.count(1)}))
