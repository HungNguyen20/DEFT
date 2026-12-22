"""
PC on the whole dataset, without DEFT: stable PC with Fisher-z tests, threshold 0.3 (Table 4).
    --implementation causallearn    the call of baseline.py, which gave the PC rows of Table 2
    --implementation gcastle        the PC that empirical_DEFT.py uses inside DEFT

baseline.py loses edges when it converts causal-learn's result: reformat_causal_graph deletes every directed edge i -> j with i < j,
because the later visit of (j, i) sets both entries to 0. "scores" uses the correct conversion. "scores_baseline_conversion" repeats
the one of baseline.py, only to compare with the paper. Undirected edges are stored once as -1, as count_accuracy expects.
runtime_seconds covers the solver only, like empirical_DEFT.py: no reading, library loading, scoring or writing.
Run from the DEFT folder; see scripts/lib/rerun_pc.sh
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))  # DEFT root
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import pandas as pd

from utils.local_discovery import GaussianLocalSolver
from utils.utils import count_accuracy


def scores(truth, graph):
    return dict(zip(["precision", "recall", "F1", "spurious", "SHD"], map(float, count_accuracy(B_true=truth, B_est=graph))))


def encode(arrow):
    """arrow[i, j]: True if i -> j or, in both directions, if i and j are connected without a direction."""
    graph = arrow.astype(int)
    both = arrow & arrow.T
    graph[both] = 0
    graph[np.triu(both)] = -1
    return graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--groundtruth_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True, help="Receives graph.csv and result.json.")
    parser.add_argument("--implementation", type=str, required=True, choices=["causallearn", "gcastle"])
    options = vars(parser.parse_args())
    print("Running:", options)
    data_df = pd.read_csv(options["data_path"])
    X = data_df.to_numpy(dtype=float)
    B = (pd.read_csv(options["groundtruth_path"]).to_numpy() != 0).astype(int)

    if options["implementation"] == "gcastle":
        solver = GaussianLocalSolver(X, "pc")
        start = time.perf_counter()
        result = solver.learn(X)
        runtime = time.perf_counter() - start
        graph = encode(np.asarray(result) != 0)
    else:
        from causallearn.search.ConstraintBased.PC import pc
        start = time.perf_counter()
        result = pc(data=X, alpha=0.3, indep_test="fisherz")
        runtime = time.perf_counter() - start
        ends = np.asarray(result.G.graph)       # i -> j: ends[j, i] = 1 and ends[i, j] = -1; undirected: both -1; <->: both 1
        graph = encode((ends != 0) & (ends.T != 0) & ~((ends == -1) & (ends.T == 1)).T)

    report = {"options": options, "runtime_seconds": runtime, "directed_edges": int((graph == 1).sum()),
              "undirected_edges": int((graph == -1).sum()), "scores": scores(B, graph)}
    if options["implementation"] == "causallearn":
        old = graph.copy()
        old[np.triu(graph == 1)] = 0
        report["scores_baseline_conversion"] = scores(B, old)
    os.makedirs(options["out_dir"], exist_ok=True)
    pd.DataFrame(graph, columns=data_df.columns).to_csv(os.path.join(options["out_dir"], "graph.csv"), index=False)
    with open(os.path.join(options["out_dir"], "result.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "options"}, indent=2))
