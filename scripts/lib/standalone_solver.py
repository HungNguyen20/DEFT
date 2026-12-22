"""
A solver on the whole dataset, without DEFT: varsort, icalingam, golem or grandag, with the calls of baseline.py on the CPU. GOLEM has the
settings of our Gaussian runs alone, 10,000 iterations and learning rate 0.001 (legacy/scripts/golem_learning_rate.sh), not those of baseline.py.
For PC alone see scripts/lib/pc_standalone.py.
runtime_seconds covers the solver only, like empirical_DEFT.py: no reading, library loading, scoring or writing.
Run from the DEFT folder; see scripts/lib/standalone_solvers.sh
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))  # DEFT root
os.environ.setdefault("CASTLE_BACKEND", "pytorch")                               # read when gcastle is imported
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import pandas as pd

from utils.utils import count_accuracy


def make_solver(name, d):
    """Returns a function data -> d x d array, [i, j] != 0 for i -> j."""
    if name == "varsort":
        from CausalDisco.baselines import var_sort_regress
        return var_sort_regress
    import castle.algorithms as algorithms
    if name == "icalingam":
        np.random.seed(0)                      # random start; GOLEM and GraN-DAG set their own seeds
        model = algorithms.ICALiNGAM(thresh=0.3)
    elif name == "golem":
        model = algorithms.GOLEM(num_iter=10000, graph_thres=0.3, device_type="cpu", learning_rate=0.001, checkpoint_iter=500)
    else:
        model = algorithms.GraNDAG(input_dim=d, iterations=1000, lr=0.005, device_type="cpu")

    def solve(data):
        model.learn(data)
        return model.causal_matrix
    return solve


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", type=str, required=True, choices=["varsort", "icalingam", "golem", "grandag"])
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--groundtruth_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True, help="Receives graph.csv and result.json.")
    options = vars(parser.parse_args())
    print("Running:", options)
    data_df = pd.read_csv(options["data_path"])
    X = data_df.to_numpy(dtype=float)
    B = (pd.read_csv(options["groundtruth_path"]).to_numpy() != 0).astype(int)
    solve = make_solver(options["solver"], X.shape[1])

    start = time.perf_counter()
    adj = np.asarray(solve(X))
    runtime = time.perf_counter() - start

    if not np.isfinite(adj).all():
        raise ValueError(f"{options['solver']} diverged: the estimated graph contains nan or inf")
    graph = (adj != 0).astype(int)
    report = {"options": options, "runtime_seconds": runtime,
              "scores": dict(zip(["precision", "recall", "F1", "spurious", "SHD"],
                                 map(float, count_accuracy(B_true=B, B_est=graph))))}
    os.makedirs(options["out_dir"], exist_ok=True)
    pd.DataFrame(graph, columns=data_df.columns).to_csv(os.path.join(options["out_dir"], "graph.csv"), index=False)
    with open(os.path.join(options["out_dir"], "result.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "options"}, indent=2))
