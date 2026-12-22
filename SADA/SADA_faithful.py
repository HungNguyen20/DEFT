"""
SADA as described in its paper (SADA.pdf: Cai et al., "SADA: A General Framework to Support Robust Causation Discovery", ICML
2013), for continuous linear data, with PC as the causation algorithm A. Only the data are used to learn the graph: every
independence test is a Fisher-z test. The ground truth is read after learning, for the scores.

    Algorithm 1  learn        run PC on at most theta variables, otherwise find a cut (C, V1, V2), solve V1 + C and V2 + C, merge
    Algorithm 2  causal_cut   k random starting pairs; the cut with the largest min(|V1|, |V2|) is used
    Algorithm 3  merge        drop the least significant edge of every cycle, then the redundant edges
    Where no cut is found, PC runs on the whole set (Section 5 of the paper).
    PC is the one that empirical_DEFT.py uses: gcastle, stable, Fisher-z, threshold 0.3.

Differences from SADA.py (now in legacy/SADA/): no oracle. A variable that fits into both V1 and V2 goes to V2, as in Algorithm 2 (there, it went to
the cut C, which makes the subproblems larger). Where no cut is found, PC runs (there, the result was an empty graph). PC's
directions are kept (there, every edge entered the merge in both directions). Edges are ranked by PC's own tests (there, by a
marginal test). The paths of the merge are collected without listing every single path, which can take exponentially long.

Where the paper leaves something open:
    - Conditioning sets in the cut and in the merge have at most --max_condition variables (2, as in SADA.py). A starting pair
      that cannot be separated by so few variables is skipped.
    - k is 5, as in SADA.py. The paper's guarantee needs (2c + 2)^2 for at most c parents per variable.
    - Significance of an edge in PC: the largest p-value among the tests that it passed, smaller is more significant.
    - An edge is removed if an edge direction that was kept before it closes a directed cycle (text of Section 3.4; Algorithm 3
      only says "reachable").
    - Path(v1 -> v2) is the set of all variables on directed paths from v1 to v2.
    - PC also returns undirected edges, which the paper does not consider. They cannot close a cycle; they are kept unless the
      merged graph already has a direction for the pair, and they are redundant if a directed path in either direction contains
      a separating set.

--solver varsort or icalingam replaces PC by that solver of empirical_DEFT.py; --alpha_pc then has no effect. Both return directed edges
only. Significance of an edge a -> b: the test statistic of a and b given the other parents that the solver found for b (the test of a's
coefficient in the regression of b on its parents), larger is more significant.

Run from the SADA folder:
    python SADA_faithful.py --data_path ../data/ER-gauss-1000-50-100/0/data.csv \
        --groundtruth_path ../data/ER-gauss-1000-50-100/0/groundtruth.csv --output ../runs/sada_faithful.csv
"""
import argparse
import os
import sys
import time
from itertools import combinations, islice

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, ROOT)
sys.path.append(os.path.join(ROOT, "CPA"))

import networkx as nx
import numpy as np
import pandas as pd

os.environ.setdefault("CASTLE_BACKEND", "pytorch")         # read when gcastle is imported
from castle.algorithms import PC
from castle.common.independence_tests import CITest

from CPA_faithful import FisherZ
from utils.framework_solvers import SOLVER_NAMES, subset_solver
from utils.utils import count_accuracy


class SADA:
    def __init__(self, X, theta=80, tries=5, alpha_cit=1e-4, alpha_pc=0.3, max_condition=2, seed=0, learn=None):
        self.X = np.asarray(X, dtype=float)
        self.d = self.X.shape[1]
        self.tests = FisherZ(self.X, alpha_cit)
        self.theta, self.tries, self.max_condition = theta, tries, max_condition
        self.alpha_pc = alpha_pc
        self.learn_subset = learn               # None for PC, otherwise data -> matrix with [i, j] != 0 for i -> j
        self.rng = np.random.default_rng(seed)
        self.num_tests, self.pc_tests, self.subsets, self.known = 0, 0, [], {}
        # all tests with no and with one conditioning variable: marginal[a, b] and single[c, a, b] are True if independent
        S = self.tests.S
        self.marginal = S ** 2 < self.tests.limit(0)
        self.single = np.zeros((self.d,) * 3, dtype=bool)
        if max_condition >= 1:
            limit = self.tests.limit(1)
            for c in range(self.d):
                rest = 1 - S[c] ** 2
                self.single[c] = (S - np.outer(S[c], S[c])) ** 2 < limit * np.outer(rest, rest)
                self.single[c, c, :] = self.single[c, :, c] = False

    def separable(self, a, b, others, k):
        found, tests = self.tests.separable(a, b, others, k)
        self.num_tests += tests
        return found

    def separated(self, w, U, C):
        """For all u in U: is there a subset C' of C, with at most max_condition variables, such that w _||_ u | C'?"""
        U, C = np.array(U), np.array(C, dtype=int)
        self.num_tests += len(U)
        U = U[~self.marginal[w, U]]
        if self.max_condition >= 1 and len(U) and len(C):
            hits = self.single[np.ix_(C, [w], U)][:, 0, :]
            found = hits.any(axis=0)
            self.num_tests += int(np.where(found, hits.argmax(axis=0) + 1, len(C)).sum())
            U = U[~found]
        return all(any(self.separable(w, u, C, k) for k in range(2, self.max_condition + 1)) for u in U)

    def smallest_separator(self, u, v, others):
        """The first of the smallest sets that separate u and v, None if it has more than max_condition variables."""
        for k in range(self.max_condition + 1):
            found, tests = self.tests.separable(u, v, others, k)
            self.num_tests += tests
            if found:                           # the sets are tested in the order of combinations()
                return list(next(islice(combinations(others.tolist(), k), tests - 1, None)))
        return None

    def causal_cut(self, V):
        """Algorithm 2. Returns V1, V2, C or None."""
        nodes = np.array(V)
        P = np.linalg.inv(self.tests.S[np.ix_(nodes, nodes)])                   # all pairs given all other variables of V
        independent = P ** 2 < self.tests.limit(len(V) - 2) * np.outer(np.diag(P), np.diag(P))
        rows, columns = np.triu_indices(len(V), 1)
        independent = independent[rows, columns]
        best = None
        for _ in range(self.tries if independent.any() else 0):
            order = self.rng.permutation(len(rows))                             # random pairs until one is independent
            position = int(independent[order].argmax())
            self.num_tests += position + 1
            u, v = int(nodes[rows[order[position]]]), int(nodes[columns[order[position]]])
            if self.rng.random() < 0.5:
                u, v = v, u
            C = self.smallest_separator(u, v, nodes[(nodes != u) & (nodes != v)])
            if C is None:
                continue
            V1, V2 = [u], [v]
            for w in V:
                if w == u or w == v or w in C:
                    continue
                if self.separated(w, V1, C):
                    V2.append(w)
                elif self.separated(w, V2, C):
                    V1.append(w)
                else:
                    C.append(w)
            for s in list(C):
                rest = [c for c in C if c != s]
                if self.separated(s, V1, rest):
                    C = rest
                    V2.append(s)
                elif self.separated(s, V2, rest):
                    C = rest
                    V1.append(s)
            if best is None or min(len(V1), len(V2)) > min(len(best[0]), len(best[1])):
                best = (V1, V2, C)
        return best

    def base_algorithm(self, V):
        """PC or learn on V. Returns {(i, j): p} for directed edges i -> j and for undirected edges i - j, i < j; p: see the top."""
        self.subsets.append(len(V))
        if len(V) < 2:
            return {}, {}
        if self.learn_subset is not None:
            strengths = self.tests.edge_strengths(V, self.learn_subset(self.X[:, list(V)]))
            return {(V[i], V[j]): -strength for (i, j), strength in strengths.items()}, {}     # the merge takes the smallest first
        largest = {}

        def test(data, x, y, Z):                # gcastle's own test, recorded
            result = CITest.fisherz_test(data, x, y, Z)
            largest[x, y] = max(float(result[-1]), largest.get((x, y), 0.0))
            self.pc_tests += 1
            return result

        pc = PC(variant="stable", alpha=self.alpha_pc, ci_test=test)
        pc.learn(data=self.X[:, list(V)])
        print(f"PC on {len(V)} variables done", flush=True)
        graph = np.asarray(pc.causal_matrix) != 0
        edges = {1: {}, -1: {}}                 # 1: directed, -1: undirected, stored once
        for i, j in np.argwhere(graph).tolist():
            kind = -1 if graph[j, i] else 1
            pair = (V[i], V[j]) if kind == 1 else (V[min(i, j)], V[max(i, j)])
            edges[kind][pair] = largest[min(i, j), max(i, j)]
        return edges[1], edges[-1]

    def merge(self, result1, result2):
        """Algorithm 3."""
        directed, undirected = ({edge: min(part[edge] for part in parts if edge in part) for edge in parts[0].keys() | parts[1].keys()}
                                for parts in zip(result1, result2))

        def ranked(edges):
            return sorted(edges, key=lambda edge: (edges[edge], edge))          # most significant first

        G = nx.DiGraph()
        for a, b in ranked(directed):           # conflicts
            G.add_nodes_from((a, b))
            if not nx.has_path(G, b, a):
                G.add_edge(a, b)
        undirected = {(a, b): p for (a, b), p in undirected.items() if not (G.has_edge(a, b) or G.has_edge(b, a))}

        def redundant(a, b):
            if a not in G or b not in G:
                return False
            path = np.array(sorted(nx.descendants(G, a) & nx.ancestors(G, b)), dtype=int)
            return len(path) > 0 and any(self.separable(a, b, path, k) for k in range(self.max_condition + 1))

        for a, b in ranked({edge: directed[edge] for edge in G.edges}):         # redundancy
            if redundant(a, b):
                G.remove_edge(a, b)
        undirected = {(a, b): p for (a, b), p in undirected.items() if not (redundant(a, b) or redundant(b, a))}
        return {edge: directed[edge] for edge in G.edges}, undirected

    def learn(self, V=None):
        """Algorithm 1. Returns the directed and the undirected edges on V (default: all variables)."""
        V = tuple(range(self.d)) if V is None else V
        if V not in self.known:                 # the same subset can occur twice
            cut = None if len(V) <= max(self.theta, 2) else self.causal_cut(V)
            if cut is None:
                self.known[V] = self.base_algorithm(V)
            else:
                V1, V2, C = cut
                print(f"cut {len(V)} variables into {len(V1)} and {len(V2)}, {len(C)} in the cut set", flush=True)
                self.known[V] = self.merge(self.learn(tuple(sorted(V1 + C))), self.learn(tuple(sorted(V2 + C))))
        return self.known[V]

    def graph(self):
        """d x d matrix: [i, j] = 1 means i -> j, [i, j] = -1 means undirected (stored once), as count_accuracy expects."""
        G = np.zeros((self.d, self.d), dtype=int)
        for kind, edges in zip((1, -1), self.learn()):
            for i, j in edges:
                G[i, j] = kind
        return G


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Continuous data csv with a header.")
    parser.add_argument("--groundtruth_path", type=str, required=True, help="Adjacency csv with a header, only used for the scores.")
    parser.add_argument("--output", type=str, required=True, help="csv that receives one line, with the columns of SADA.py.")
    parser.add_argument("--theta", type=int, default=80, help="Subsets of at most this size are not cut; 80 as in bash_2.sh, the paper has 10.")
    parser.add_argument("--tries", type=int, default=5, help="Starting pairs per cut, k in the paper.")
    parser.add_argument("--alpha_cit", type=float, default=1e-4, help="Threshold of the tests in the cut and in the merge.")
    parser.add_argument("--alpha_pc", type=float, default=0.3, help="Threshold of PC's tests.")
    parser.add_argument("--max_condition", type=int, default=2, help="Largest conditioning set in the cut and in the merge.")
    parser.add_argument("--seed", type=int, default=0, help="For the random starting pairs.")
    parser.add_argument("--solver", type=str, default="pc", choices=list(SOLVER_NAMES), help="Algorithm for the subproblems.")
    options = parser.parse_args()
    if min(options.theta, options.tries) < 1 or options.max_condition < 0:
        raise ValueError("theta and tries must be at least 1, max_condition at least 0")
    if not (0 < options.alpha_cit < 1 and 0 < options.alpha_pc < 1):
        raise ValueError("the thresholds must be between 0 and 1")
    sys.setrecursionlimit(10000)                # a cut can remove a single variable
    X = pd.read_csv(options.data_path).to_numpy(dtype=float)
    learn = subset_solver(X, options.solver)    # loaded before the clock starts

    start = time.perf_counter()
    model = SADA(X, options.theta, options.tries, options.alpha_cit, options.alpha_pc, options.max_condition,
                 options.seed, learn)
    estimate = model.graph()
    elapsed = time.perf_counter() - start

    truth = (pd.read_csv(options.groundtruth_path).to_numpy() != 0).astype(int)
    scores = count_accuracy(truth, estimate)
    if not os.path.exists(options.output):
        with open(options.output, "w") as f:
            f.write("data_path,routine,P,R,F1,S,shd,time,CIT\n")
    with open(options.output, "a") as f:
        f.write(",".join(map(str, [options.data_path, SOLVER_NAMES[options.solver], *scores, elapsed, model.num_tests])) + "\n")
    print(f"{len(model.subsets)} subsets, sizes {sorted(model.subsets, reverse=True)}")
    print(f"edges: {(estimate == 1).sum()} directed, {(estimate == -1).sum()} undirected; "
          f"tests: {model.num_tests} for cutting and merging, {model.pc_tests} in PC")
    print("precision {:.3f} recall {:.3f} F1 {:.3f} spurious {:.3f} SHD {}".format(*scores), f"time {elapsed:.1f}s")
