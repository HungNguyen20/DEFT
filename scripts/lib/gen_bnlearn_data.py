"""
Data on the bnlearn graphs (data/bnlearn/*.bif), as in utils/gendata.ipynb:
    --kind gauss       section "Semi-synthetic": the bnlearn graph with linear Gaussian data, seeds 2025 + i, one new set of weights per
                       dataset. Writes data/{name}-gauss-{n}/{i}/data.csv and groundtruth.csv, with columns X0, X1, ...
                       --weights LOW HIGH: sizes of the edge weights, either sign; 0.5 2 as in the notebook. Other values go to
                       data/{name}-gauss-w{LOW}-{HIGH}-{n}, with the same signs and noise as the default data
    --kind discrete    section "Bnlearn: Real": one sample from the network's own probability tables, seed 2025. Needs pgmpy, and is slow
                       for diabetes and munin. Writes data/{name}/data_{n}.csv and graph.csv

Differences from the notebook:
    - The .bif files are read directly. The order of the variables is the notebook's (compared with data/win95pts/graph.csv).
    - Variables without any edge are kept, as the last columns: 3 in andes and 10 in link. The notebook loses them, because it builds the
      graph from the edges only. With them the sizes are those of the paper (223 and 724). The Gaussian data of these two graphs
      therefore differ from the notebook's; those of the other graphs are the same.
Weights of 0.5 to 2 with unit noise multiply the variance by 1.75 per step of a path on average. Andes (longest path 40) and diabetes (145)
then have standard deviations up to 1e6 and 1e17, and thousands of pairs of variables that are almost copies. --weights 0.25 1 avoids that.

Datasets that are already complete are left untouched; different files in their place are an error unless --overwrite is given.

Run from the DEFT folder: python scripts/lib/gen_bnlearn_data.py
"""
import argparse
import os
import re
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

SIZES = {"win95pts": (76, 112), "andes": (223, 338), "diabetes": (413, 602), "link": (724, 1125), "munin": (1041, 1397)}


def read_graph(name):
    """Returns the variables in the notebook's order, followed by those without an edge, and the adjacency matrix ([i, j] = 1: i -> j)."""
    with open(f"data/bnlearn/{name}.bif") as f:
        text = f.read()
    variables = re.findall(r"^\s*variable\s+(\S+)\s*\{", text, re.M)
    children = {v: [] for v in variables}
    for child, parents in re.findall(r"^\s*probability\s*\(\s*([^)|\s]+)\s*(?:\|\s*([^)]+?)\s*)?\)", text, re.M):
        for parent in parents.split(",") if parents else []:
            children[parent.strip()].append(child)
    edges = [(u, v) for u in variables for v in children[u]]
    order = list(dict.fromkeys([v for edge in edges for v in edge] + variables))
    position = {v: i for i, v in enumerate(order)}
    B = np.zeros((len(order),) * 2, dtype=int)
    for u, v in edges:
        B[position[u], position[v]] = 1
    if (len(order), int(B.sum())) != SIZES[name]:
        raise ValueError(f"{name}: {len(order)} variables and {B.sum()} edges, expected {SIZES[name]}")
    return order, B


def complete(data_path, graph_path, columns, B, n, overwrite):
    """True: both files are there and fit. False: no data yet. Anything else is an error, so that no file is lost by accident."""
    if overwrite or not (data_path.exists() or graph_path.exists()):
        return False
    if graph_path.exists():
        graph = pd.read_csv(graph_path)
        if list(graph.columns) == columns and np.array_equal(graph.to_numpy(), B):
            if not data_path.exists():                     # e.g. the discrete sample of another size is there
                return False
            data = pd.read_csv(data_path)
            if list(data.columns) == columns and len(data) == n:
                return True
    raise SystemExit(f"{data_path.parent}: incomplete or different files exist. Look at them first; --overwrite replaces them")


def write(data, graph, data_path, graph_path):
    data_path.parent.mkdir(parents=True, exist_ok=True)
    for table, path in ((data, data_path), (graph, graph_path)):
        table.to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)             # a stopped run leaves no half-written csv


def gauss(name, n, datasets, overwrite, weights):
    from utils.utils import set_random_seed, simulate_linear_sem, simulate_parameter
    _, B = read_graph(name)
    d = len(B)
    columns = [f"X{j}" for j in range(d)]
    low, high = weights
    label = "" if (low, high) == (0.5, 2.0) else f"w{low:g}-{high:g}-"
    for i in range(datasets):
        folder = Path(f"data/{name}-gauss-{label}{n}/{i}")
        paths = folder / "data.csv", folder / "groundtruth.csv"
        if complete(*paths, columns, B, n, overwrite):
            print(f"{folder}: already complete, left untouched", flush=True)
            continue
        set_random_seed(2025 + i)                           # Do not change this
        W = simulate_parameter(B, ((-high, -low), (low, high)))
        X = simulate_linear_sem(W, n, "gauss")
        if not np.isfinite(X).all():
            raise FloatingPointError(f"{folder}: the data are not finite")
        write(pd.DataFrame(X, columns=columns), pd.DataFrame(B, columns=columns), *paths)
        deviations = X.std(axis=0)
        R = np.abs(np.corrcoef(X, rowvar=False)) - np.eye(d)
        print(f"{folder}: {n} samples, {d} variables, {B.sum()} edges; standard deviations {deviations.min():.2g} to {deviations.max():.2g}; "
              f"pairs with |correlation| > 0.999: {int((np.triu(R) > 0.999).sum())}", flush=True)


def discrete(name, n, overwrite):
    order, B = read_graph(name)
    paths = Path(f"data/{name}/data_{n}.csv"), Path(f"data/{name}/graph.csv")
    if complete(*paths, order, B, n, overwrite):
        print(f"{paths[0]}: already complete, left untouched", flush=True)
        return
    from pgmpy.readwrite import BIFReader
    from pgmpy.sampling import BayesianModelSampling
    model = BIFReader(f"data/bnlearn/{name}.bif").get_model()
    position = {v: i for i, v in enumerate(order)}
    if {(position[u], position[v]) for u, v in model.edges} != set(zip(*map(np.ndarray.tolist, np.nonzero(B)))):
        raise ValueError(f"{name}: pgmpy reads other edges")
    data = BayesianModelSampling(model).forward_sample(size=n, seed=2025)[order]
    write(data, pd.DataFrame(B, columns=order), *paths)
    print(f"{paths[0]}: {n} samples, {len(order)} variables, {B.sum()} edges, "
          f"{int((data.nunique() == 1).sum())} variables with a single value in the sample", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", default=list(SIZES), choices=list(SIZES))
    parser.add_argument("--kind", type=str, default="gauss", choices=["gauss", "discrete"])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--datasets", type=int, default=10, help="Number of Gaussian datasets per graph.")
    parser.add_argument("--weights", nargs=2, type=float, default=[0.5, 2.0], metavar=("LOW", "HIGH"), help="Only for gauss.")
    parser.add_argument("--overwrite", action="store_true")
    options = parser.parse_args()
    if not 0 < options.weights[0] < options.weights[1]:
        parser.error("--weights needs 0 < LOW < HIGH")
    os.chdir(ROOT)
    for name in options.names:
        if options.kind == "gauss":
            gauss(name, options.n, options.datasets, options.overwrite, options.weights)
        else:
            discrete(name, options.n, options.overwrite)
    print("finished:", options.kind, *options.names)
