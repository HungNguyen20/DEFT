"""
Runs the HCD code published by its authors (https://github.com/HITshenrj/HCD, class SAHCD in model.py) on csv data, with PC as the
solver. Their files are imported as they are; nothing in their folder is changed.

    --pre_gate   threshold of their marginal Fisher-z tests, independent iff p > pre_gate: 0.8 is their default, 1e-4 is the
                 threshold of empirical_DEFT.py
    --pc_alpha   threshold of PC: 0.3 as for every other framework (their default is 0.05)
    --solver     pc, or a solver of utils/framework_solvers.py with the settings of empirical_DEFT.py. The name PC in their module is then pointed to a small
                 adapter while this script runs; splitting and merging stay theirs. Their class has no Varsort, and its own ICALiNGAM
                 option (same library, same threshold 0.3) crashes on clusters with a single variable, which the adapter skips

Their class asks for the ground truth, but only uses it to print scores. It gets zeros here and its scoring step is skipped, so that
the runtime contains the learning only. An undirected edge (both directions in their result) is counted once, as for CPA, CAPA
and SADA; the last lines of the output also give the scores with both directions counted, as for practical DEFT.

DEFT/HCD is a clone of their repository. Their splitting differs from Algorithm 1 of the HCD paper; an implementation of that
algorithm was in DEFT/HCD before (git commit 2d17475). See scripts/lib/hcd_authors.sh.
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--hcd_dir", type=str, required=True, help="Clone of the authors' repository.")
parser.add_argument("--data_path", type=str, required=True)
parser.add_argument("--groundtruth_path", type=str, required=True, help="Only used for the scores.")
parser.add_argument("--output", type=str, required=True, help="csv that receives one line.")
parser.add_argument("--pre_gate", type=float, default=0.8)
parser.add_argument("--pc_alpha", type=float, default=0.3)
parser.add_argument("--solver", type=str, default="pc", choices=["pc", "varsort", "icalingam", "golem", "golem_1000", "golem_long", "grandag"])
options = parser.parse_args()

sys.dont_write_bytecode = True                  # leave no files in their folder
os.environ.setdefault("CASTLE_BACKEND", "pytorch")
sys.path.insert(0, os.path.abspath(options.hcd_dir))
import model as authors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
from utils.framework_solvers import SOLVER_NAMES, subset_solver
from utils.utils import count_accuracy

if os.path.dirname(os.path.abspath(authors.__file__)) != os.path.abspath(options.hcd_dir):
    raise RuntimeError(f"wrong model.py: {authors.__file__}")
authors.MetricsDAG = lambda *_: SimpleNamespace(metrics="scores: see the last lines")

X = pd.read_csv(options.data_path).to_numpy(dtype=float)
learn_subset = subset_solver(X, options.solver)
if learn_subset is not None:
    class Adapter:
        """Looks like gcastle's PC to their class."""

        def __init__(self, alpha=None):         # PC's threshold, not used
            self.causal_matrix = None

        def learn(self, data):
            self.causal_matrix = learn_subset(data)

    authors.PC = Adapter
settings = SimpleNamespace(method="PC", pre_gate=options.pre_gate, pc_alpha=options.pc_alpha, thresh=0.3, golem_epoch=5000, lr=0.05)

start = time.perf_counter()
hcd = authors.SAHCD(X, np.zeros((X.shape[1],) * 2), settings)
hcd.run()
elapsed = time.perf_counter() - start

directions = (np.asarray(hcd.global_graph) != 0).astype(int)
np.fill_diagonal(directions, 0)
estimate = directions.copy()
undirected = (directions == 1) & (directions.T == 1)
estimate[np.triu(undirected)] = -1              # stored once
estimate[np.tril(undirected)] = 0

truth = (pd.read_csv(options.groundtruth_path).to_numpy() != 0).astype(int)
sizes = [len(cluster) for cluster in hcd.sepsets]
together = np.zeros_like(truth, dtype=bool)
for cluster in hcd.sepsets:
    together[np.ix_(sorted(cluster), sorted(cluster))] = True
tests = X.shape[1] * (X.shape[1] - 1) // 2
scores, scores_both = count_accuracy(truth, estimate), count_accuracy(truth, directions)
with open(options.output, "w") as f:
    f.write("data_path,routine,P,R,F1,S,shd,time,CIT,K,V_mean,V_max\n")
    f.write(",".join(map(str, [options.data_path, SOLVER_NAMES[options.solver], *scores, elapsed, tests, len(sizes), np.mean(sizes), max(sizes)])) + "\n")
text = "precision {:.3f} recall {:.3f} F1 {:.3f} spurious {:.3f} SHD {}"
print(f"edges: {(estimate == 1).sum()} directed, {(estimate == -1).sum()} undirected")
print(f"{len(sizes)} clusters, mean size {np.mean(sizes):.1f}, largest {max(sizes)}, {sizes.count(1)} with a single variable; "
      f"true edges inside a cluster: {int((truth.astype(bool) & together).sum())} of {truth.sum()}")
print("both directions counted:", text.format(*scores_both))
print(text.format(*scores), f"time {elapsed:.1f}s")
