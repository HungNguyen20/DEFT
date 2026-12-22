"""
CAPA as described in its paper (CAPA.pdf: Zhang et al., "Learning Causal Structures Based on Divide and Conquer", IEEE
Transactions on Cybernetics 52(5), 2022), for continuous linear data. Only the data are used to learn the graph: every
independence test is a Fisher-z test (the paper's acceleration strategy 2). The ground truth is read after learning, for the scores.

    Algorithm 1  CAPA                  split, recurse, merge; run the base algorithm where no split is found
    Algorithm 2  causal_partitioning   independence tables M of order 0, 1, ..., sigma until a split is found
    Algorithm 3  heuristic_search      A, B, C, D and the two subsets A+C+D, B+C+D
    Algorithm 4  merge                 a pair that one subset separates is not adjacent; for an edge with two directions the
                                       one with the larger significance value (sv) wins
    Base algorithm: PC (the stable PC and the tests of CPA/CPA_faithful.py); separating sets have at most 3
    variables and subsets smaller than |V| / 10 are not split further, both as in the paper's experiments.

Differences from CAPA.py and noRAM_CAPA.py (now in legacy/CAPA/): no oracle; PC's edge directions are kept (there, every edge became undirected); the
merge deletes an edge if EITHER subset separates the pair (there, it kept an edge if either subset had it); direction
conflicts are decided by the sv of the directions (there, by a marginal test, which is the same for both directions).

Where the paper leaves something open:
    - Algorithm 3 starts with A and B empty. Then every variable fits into A and nothing is ever split. Here A starts with the
      first variable in the sorted order and B with the first one that is not adjacent to it. A variable that fits into both goes
      to A, whose rule comes first.
    - sigma is the largest order of the tables, as in the text (line 5 of Algorithm 2 would allow sigma + 1).
    - sv is only defined for directions from V-structures, P(v1 _||_ v3 | S) * P(v1 not _||_ v3 | S + v2), and from ReCIT. An edge in
      several V-structures gets the largest value. Directions that PC only propagates count less than any V-structure, but more
      than an undirected edge.
    - Algorithm 4 starts from the full graph. Pairs that no subset contains were separated by the split, so they are not adjacent
      (Definition 1).
NOT included: the ReCIT step that orients more edges. It needs non-Gaussian noise (Theorem 2); on Gaussian data its test accepts
every direction. On non-Gaussian data this file therefore orients fewer edges than the paper's method.

--solver varsort or icalingam replaces PC by that solver of empirical_DEFT.py; --alpha_pc and --max_separator then have no effect. Both
return directed edges only and no V-structures, so the paper's sv does not apply. The sv of an edge a -> b is then the test
statistic of a and b given the other parents that the solver found for b. It matters only if two subsets disagree on a direction,
which cannot happen with Varsort.

Run from the CAPA folder:
    python CAPA_faithful.py --data_path ../data/ER-gauss-1000-50-100/0/data.csv \
        --groundtruth_path ../data/ER-gauss-1000-50-100/0/groundtruth.csv --output ../runs/capa_faithful.csv
"""
import argparse
import os
import sys
import time
from itertools import combinations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, ROOT)
sys.path.append(os.path.join(ROOT, "CPA"))

import numpy as np
import pandas as pd

from CPA_faithful import FisherZ, run_bounded_pc
from utils.framework_solvers import SOLVER_NAMES, subset_solver
from utils.utils import count_accuracy

UNDIRECTED, PROPAGATED = -1.0, 0.0              # in place of an sv; V-structures have values between 0 and 1


def heuristic_search(M):
    """Algorithm 3. M: boolean table, M[i, j] = True if i and j are not adjacent. Returns V1 and V2 as sorted positions."""
    everything = list(range(len(M)))
    order = np.argsort(-M.sum(axis=1), kind="stable")                           # line 3: most non-adjacent variables first
    first = order[0]
    second = next((v for v in order if M[v, first]), None)
    if second is None:                                                          # nothing can be separated
        return everything, everything
    A, B = [first], [second]
    for v in order:                                                             # lines 4 to 7
        if v == first or v == second:
            continue
        if M[v, B].all():
            A.append(v)
        elif M[v, A].all():
            B.append(v)
    C = sorted(set(everything) - set(A) - set(B))                               # line 8
    D = [v for v in A + B if not M[v, C].all()]                                 # lines 9 to 11
    return sorted(map(int, {*A, *C, *D})), sorted(map(int, {*B, *C, *D}))       # line 12


class CAPA:
    def __init__(self, X, sigma=1, alpha_cit=1e-4, alpha_pc=0.3, max_separator=3, min_fraction=0.1, learn=None):
        self.X = np.asarray(X, dtype=float)
        self.tests = FisherZ(self.X, alpha_cit)
        self.sigma, self.alpha_pc, self.max_separator = sigma, alpha_pc, max_separator
        self.learn_subset = learn               # None for PC, otherwise data -> matrix with [i, j] != 0 for i -> j
        self.smallest = min_fraction * self.X.shape[1]
        self.partition_tests, self.pc_tests, self.subsets, self.known = 0, 0, [], {}

    def causal_partitioning(self, V):
        """Algorithm 2. V: sorted tuple of variables. Returns V1 and V2; one of them equals V if there is no split."""
        nodes = np.array(V)
        M = np.zeros((len(V), len(V)), dtype=bool)
        V1 = V2 = V
        for order in range(self.sigma + 1):
            for i, j in combinations(range(len(V)), 2):
                if not M[i, j]:
                    others = np.delete(nodes, [i, j]) if order else None
                    M[i, j], tests = self.tests.separable(V[i], V[j], others, order)
                    M[j, i] = M[i, j]
                    self.partition_tests += tests
            V1, V2 = (tuple(V[i] for i in part) for part in heuristic_search(M))
            if max(len(V1), len(V2)) < len(V):
                print(f"split {len(V)} variables into {len(V1)} and {len(V2)} with tests up to order {order}", flush=True)
                break
        return V1, V2

    def base_algorithm(self, V):
        """PC or learn on V. Returns {(i, j): (direction, sv)} with i < j; direction 1 is i -> j, -1 is j -> i, 0 is undirected."""
        if self.learn_subset is not None:
            self.subsets.append(len(V))
            strengths = self.tests.edge_strengths(V, self.learn_subset(self.X[:, list(V)]))
            return {(V[min(i, j)], V[max(i, j)]): (1 if i < j else -1, sv) for (i, j), sv in strengths.items()}

        def test(_, x, y, Z):
            return (self.tests.p_value(V[x], V[y], [V[z] for z in Z]),)

        result = run_bounded_pc(self.X[:, V], k_pc=self.max_separator, alpha=self.alpha_pc, ci_test=test)
        self.pc_tests += result.diagnostics.ci_tests
        self.subsets.append(len(V))
        print(f"PC on {len(V)} variables done", flush=True)
        directed = result.graph == 1
        adjacent = (result.graph != 0) | (result.graph.T != 0)
        separator = dict(result.diagnostics.separating_sets)
        sv = np.full(directed.shape, PROPAGATED)
        for b in range(len(V)):
            for a, c in combinations(np.flatnonzero(directed[:, b]).tolist(), 2):
                if adjacent[a, c] or b in separator[a, c]:
                    continue
                S = [int(z) for z in separator[a, c]]                           # a -> b <- c is a V-structure
                value = test(None, a, c, S)[0] * (1 - test(None, a, c, S + [b])[0])
                sv[a, b], sv[c, b] = max(sv[a, b], value), max(sv[c, b], value)
        edges = {}
        for i, j in combinations(range(len(V)), 2):
            if directed[i, j]:
                edges[V[i], V[j]] = (1, sv[i, j])
            elif directed[j, i]:
                edges[V[i], V[j]] = (-1, sv[j, i])
            elif adjacent[i, j]:
                edges[V[i], V[j]] = (0, UNDIRECTED)
        return edges

    @staticmethod
    def merge(edges1, V1, edges2, V2):
        """Algorithm 4 for two partial results."""
        V1, V2, merged = set(V1), set(V2), {}
        for pair in sorted(edges1.keys() | edges2.keys()):
            found = [edges[pair] for edges in (edges1, edges2) if pair in edges]
            if len(found) == sum(V.issuperset(pair) for V in (V1, V2)):         # no subset that contains the pair separates it
                merged[pair] = max(found, key=lambda edge: edge[1])             # ties: the first subset
        return merged

    def learn(self, V=None):
        """Algorithm 1. Returns the edges of base_algorithm's form on V (default: all variables)."""
        V = tuple(range(self.X.shape[1])) if V is None else V
        if V not in self.known:                                                 # the same subset can occur twice
            V1, V2 = (V, V) if len(V) < self.smallest or len(V) < 2 else self.causal_partitioning(V)
            if max(len(V1), len(V2)) == len(V):
                self.known[V] = self.base_algorithm(V)
            else:
                self.known[V] = self.merge(self.learn(V1), V1, self.learn(V2), V2)
        return self.known[V]

    def graph(self):
        """d x d matrix: [i, j] = 1 means i -> j, [i, j] = -1 means undirected (stored once), as count_accuracy expects."""
        G = np.zeros((self.X.shape[1],) * 2, dtype=int)
        for (i, j), (direction, _) in self.learn().items():
            if direction == -1:
                G[j, i] = 1
            else:
                G[i, j] = 1 if direction else -1
        return G


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Continuous data csv with a header.")
    parser.add_argument("--groundtruth_path", type=str, required=True, help="Adjacency csv with a header, only used for the scores.")
    parser.add_argument("--output", type=str, required=True, help="csv that receives one line, with the columns of noRAM_CAPA.py.")
    parser.add_argument("--sigma", type=int, default=1, help="Largest order of the independence tables; --maxCset - 1 of noRAM_CAPA.py.")
    parser.add_argument("--alpha_cit", type=float, default=1e-4, help="Threshold of the tests that split the variables.")
    parser.add_argument("--alpha_pc", type=float, default=0.3, help="Threshold of PC's tests.")
    parser.add_argument("--max_separator", type=int, default=3, help="Largest separating set in PC.")
    parser.add_argument("--min_fraction", type=float, default=0.1, help="Subsets smaller than this share of all variables are not split.")
    parser.add_argument("--solver", type=str, default="pc", choices=list(SOLVER_NAMES), help="Algorithm for the subproblems.")
    options = parser.parse_args()
    if options.sigma < 0 or options.max_separator < 0 or not (0 < options.alpha_cit < 1 and 0 < options.alpha_pc < 1):
        raise ValueError("sigma and max_separator must be at least 0 and the thresholds between 0 and 1")
    sys.setrecursionlimit(10000)                # a split can remove a single variable
    X = pd.read_csv(options.data_path).to_numpy(dtype=float)
    learn = subset_solver(X, options.solver)    # loaded before the clock starts

    start = time.perf_counter()
    model = CAPA(X, options.sigma, options.alpha_cit, options.alpha_pc, options.max_separator, options.min_fraction,
                 learn)
    estimate = model.graph()
    elapsed = time.perf_counter() - start

    truth = (pd.read_csv(options.groundtruth_path).to_numpy() != 0).astype(int)
    scores = count_accuracy(truth, estimate)
    if not os.path.exists(options.output):
        with open(options.output, "w") as f:
            f.write("data_path,routine,P,R,F1,S,shd,time,CIT\n")
    with open(options.output, "a") as f:
        f.write(",".join(map(str, [options.data_path, SOLVER_NAMES[options.solver], *scores, elapsed, model.partition_tests])) + "\n")
    print(f"{len(model.subsets)} subsets, sizes {sorted(model.subsets, reverse=True)}")
    print(f"edges: {(estimate == 1).sum()} directed, {(estimate == -1).sum()} undirected; "
          f"tests: {model.partition_tests} for splitting, {model.pc_tests} in PC")
    print("precision {:.3f} recall {:.3f} F1 {:.3f} spurious {:.3f} SHD {}".format(*scores), f"time {elapsed:.1f}s")
