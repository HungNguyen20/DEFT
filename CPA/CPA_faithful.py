"""
CPA as described in its paper (CPA.pdf: Zhang et al., "Towards Effective Causal Partitioning by Edge Cutting of Adjoint Graph",
IEEE TPAMI 46(12), 2024), for continuous linear data, with PC as the subroutine. Only the data are used to learn the graph: every
independence test is a Fisher-z test. The ground truth is read after learning, for the scores.

    Algorithm 1  superstructure             line 3: i and j stay connected unless at most k_par variables separate them
                 partition_superstructure   lines 4 to 9: adjoint graph, eigenvector of the second smallest eigenvalue, cut, V1 and
                                            V2; every connected component is partitioned separately
    Algorithm 2  run_bounded_pc             lines 6 to 16: stable PC with separating sets of at most k_pc variables
                 merge_local_graphs         line 20: opposite directions are settled at random, 50 to 50

This file replaces the older modules of this folder (run.py, pipeline.py, decomposition.py, pc_subroutine.py, merge.py and
oracle_ci.py; archived in legacy/CPA/). The functions for the partition, PC and the merge are copied from them unchanged. With the
default options it applies the same rules as run.py under legacy/scripts/framework_fisherz.py; the tests are computed faster.
CAPA/CAPA_faithful.py imports FisherZ and run_bounded_pc from here, SADA/SADA_faithful.py imports FisherZ.

--merge: the paper does not say what happens to an edge that one subproblem has and another one separates.
    union       (default, as in run.py) the edge is kept
    separated   the edge is dropped, as Lemma 6 and condition 3 of Definition 1 suggest
--solver varsort or icalingam replaces PC by that solver of empirical_DEFT.py; --k_pc and --alpha_pc then have no effect. Both return
directed edges only. Varsort directs every edge from the smaller to the larger variance, so two subproblems never disagree on a
direction. ICALiNGAM's subproblems can disagree; the merge settles that as for PC.
The paper uses k_par = 2 in its experiments; the default here is 1, as in the DEFT paper.

Run from the CPA folder:
    python CPA_faithful.py --data_path ../data/ER-gauss-1000-50-100/0/data.csv \
        --groundtruth_path ../data/ER-gauss-1000-50-100/0/groundtruth.csv --output ../runs/cpa_faithful.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import atanh, erfc, sqrt, tanh
from statistics import NormalDist

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))         # for utils

import networkx as nx
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from utils.framework_solvers import SOLVER_NAMES, subset_solver
from utils.utils import count_accuracy

NodeTuple = tuple[int, ...]
EdgeTuple = tuple[int, int]
LineCutEdge = tuple[int, int]


# ---------------------------------------------------------------- tests

@lru_cache(maxsize=4)
def upper_triangle(m):
    return np.triu_indices(m, 1)


class FisherZ:
    """Fisher-z tests: p = 2 * (1 - Phi(sqrt(n - |Z| - 3) * |atanh(r)|)); independent iff p > alpha."""

    def __init__(self, X, alpha):
        self.n, self.d = X.shape
        if not np.isfinite(X).all() or (X.std(axis=0) == 0).any():
            raise ValueError("the data must be finite and no column may be constant")
        self.S = np.corrcoef(X, rowvar=False).reshape(self.d, self.d)
        self.s = self.S.tolist()                # plain floats: faster for single look-ups
        self.critical = NormalDist().inv_cdf(1 - alpha / 2)

    def limit(self, k):
        """p > alpha is the same as r^2 < limit(k) for a test with k conditioning variables."""
        if self.n - k - 3 <= 0:
            raise ValueError(f"too few samples ({self.n}) for a test with {k} conditioning variables")
        return tanh(self.critical / sqrt(self.n - k - 3)) ** 2

    def statistic(self, a, b, Z=()):
        """sqrt(n - |Z| - 3) * |atanh(r)|: the larger, the stronger the dependence."""
        if len(Z) == 0:
            r = self.s[a][b]
        elif len(Z) == 1:
            ac, bc = self.s[a][Z[0]], self.s[b][Z[0]]
            r = (self.s[a][b] - ac * bc) / sqrt((1 - ac * ac) * (1 - bc * bc))
        else:
            nodes = [a, b, *Z]
            P = np.linalg.inv(self.S[np.ix_(nodes, nodes)])
            r = -P[0, 1] / sqrt(P[0, 0] * P[1, 1])
        r = min(abs(r), 1 - 1e-15)
        return sqrt(self.n - len(Z) - 3) * atanh(r)

    def p_value(self, a, b, Z=()):
        return erfc(self.statistic(a, b, Z) / sqrt(2))

    def edge_strengths(self, nodes, graph):
        """
        For a graph on nodes with [i, j] != 0 for i -> j: {(i, j): statistic of i and j given the other parents of j}, with positions in
        nodes. This is the test of i's coefficient in the regression of j on its parents. CAPA and SADA rank edges with it if the
        solver is not PC.
        """
        strengths = {}
        for j in range(len(nodes)):
            parents = np.flatnonzero(graph[:, j]).tolist()
            for i in parents:
                strengths[i, j] = self.statistic(nodes[i], nodes[j], [nodes[k] for k in parents if k != i])
        return strengths

    def separable(self, a, b, others, k):
        """
        Is a _||_ b | Z for some Z with k of the variables in others? All sets are tested at once, k = 1, 2, or for all choices
        of the first k - 2 variables. Returns the answer and the number of tests a loop would make up to the first success.
        """
        if k == 0:
            return bool(self.S[a, b] ** 2 < self.limit(0)), 1
        if len(others) < k:
            return False, 0
        limit = self.limit(k)
        if k == 1:
            ac, bc = self.S[a, others], self.S[b, others]
            hit = (self.S[a, b] - ac * bc) ** 2 < limit * (1 - ac ** 2) * (1 - bc ** 2)
            return (True, int(hit.argmax()) + 1) if hit.any() else (False, len(hit))
        tests = 0
        for prefix in combinations(range(len(others)), k - 2):
            rest = others[prefix[-1] + 1:] if prefix else others
            if len(rest) < 2:
                continue
            nodes = np.concatenate(([a, b], rest))
            R = self.S[np.ix_(nodes, nodes)]
            if prefix:                          # correlations given the first k - 2 variables
                given = others[list(prefix)]
                cross = self.S[np.ix_(nodes, given)]
                R = R - cross @ np.linalg.solve(self.S[np.ix_(given, given)], cross.T)
                scale = np.sqrt(np.diag(R))
                R = R / np.outer(scale, scale)
            # partial correlation of a, b given variables c < e, all pairs; numerator and denominator multiplied by det
            c, e = upper_triangle(len(rest))
            T = R[2:, 2:][c, e]
            ac, ae, bc, be = R[0, 2:][c], R[0, 2:][e], R[1, 2:][c], R[1, 2:][e]
            det = 1 - T ** 2
            top = R[0, 1] * det - (ac * bc + ae * be - T * (ac * be + ae * bc))
            var_a = det - (ac ** 2 + ae ** 2 - 2 * T * ac * ae)
            var_b = det - (bc ** 2 + be ** 2 - 2 * T * bc * be)
            hit = top ** 2 < limit * var_a * var_b
            if hit.any():
                return True, tests + int(hit.argmax()) + 1
            tests += len(hit)
        return False, tests


# ---------------------------------------------------------------- Algorithm 1: partitioning

def superstructure(tests, k_par):
    """Line 3: i and j are connected unless some Z with at most k_par of the other variables separates them."""
    nodes, graph, made = np.arange(tests.d), nx.Graph(), 0
    graph.add_nodes_from(range(tests.d))
    for i, j in combinations(range(tests.d), 2):
        for order in range(k_par + 1):
            found, count = tests.separable(i, j, np.delete(nodes, [i, j]) if order else None, order)
            made += count
            if found:
                break
        else:
            graph.add_edge(i, j)
    return graph, made


@dataclass(frozen=True)
class SpectralCut:
    eigenvalue: float
    eigenvector: tuple[float, ...]
    side_a: tuple[int, ...]
    side_b: tuple[int, ...]
    crossing_edges: tuple[LineCutEdge, ...]
    crossing_vertices: tuple[int, ...]


@dataclass(frozen=True)
class ComponentPartition:
    component_nodes: NodeTuple
    edge_nodes: tuple[EdgeTuple, ...]
    spectral_cut: SpectralCut | None
    middle: NodeTuple
    neighbors: NodeTuple
    causal_cut: NodeTuple
    set_a: NodeTuple
    set_b: NodeTuple
    v1: NodeTuple
    v2: NodeTuple
    executable_subproblems: tuple[NodeTuple, ...]
    is_trivial: bool
    reason: str


def construct_adjoint_graph(
    graph: nx.Graph,
    component_nodes: NodeTuple | None = None,
) -> tuple[np.ndarray, tuple[EdgeTuple, ...]]:
    if component_nodes is None:
        component_nodes = tuple(sorted(graph.nodes))
    component = graph.subgraph(component_nodes)
    edge_nodes = tuple(
        sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in component.edges)
    )
    adjoint = np.zeros((len(edge_nodes), len(edge_nodes)), dtype=float)
    for i, first in enumerate(edge_nodes):
        for j in range(i + 1, len(edge_nodes)):
            second = edge_nodes[j]
            if set(first) & set(second):
                adjoint[i, j] = 1.0
                adjoint[j, i] = 1.0
    return adjoint, edge_nodes


def _canonicalize_eigenvector(vector: np.ndarray) -> np.ndarray:
    canonical = np.asarray(vector, dtype=float).copy()
    nonzero = np.flatnonzero(np.abs(canonical) > 1e-12)
    if len(nonzero) and canonical[nonzero[0]] < 0:
        canonical *= -1
    canonical[np.abs(canonical) < 1e-12] = 0.0
    return canonical


def spectral_bisection(adjoint: np.ndarray) -> tuple[float, np.ndarray]:
    """Return lambda2 and a deterministic-sign Fiedler vector."""
    size = int(adjoint.shape[0])
    if adjoint.shape != (size, size):
        raise ValueError("adjoint graph must be square")
    if size < 2:
        raise ValueError("a Fiedler split requires at least two line vertices")
    laplacian = np.diag(np.sum(adjoint, axis=1)) - adjoint

    if size <= 2:
        values, vectors = eigh(laplacian)
    else:
        try:
            values, vectors = eigsh(
                csr_matrix(laplacian),
                k=2,
                which="SM",
                v0=np.linspace(1.0, 2.0, size),
            )
        except Exception:
            values, vectors = eigh(laplacian)
    order = np.argsort(values)
    values = np.asarray(values)[order]
    vectors = np.asarray(vectors)[:, order]
    return float(values[1]), _canonicalize_eigenvector(vectors[:, 1])


def spectral_cut_from_vector(
    adjoint: np.ndarray,
    vector: np.ndarray,
    eigenvalue: float = 0.0,
) -> SpectralCut:
    if len(vector) != adjoint.shape[0]:
        raise ValueError("eigenvector length and adjoint graph disagree")
    signed = np.asarray(vector, dtype=float).copy()
    signed[np.abs(signed) < 1e-12] = 0.0
    side_a = tuple(int(i) for i in np.flatnonzero(signed >= 0))
    side_b = tuple(int(i) for i in np.flatnonzero(signed < 0))
    crossing: list[LineCutEdge] = []
    for i in side_a:
        for j in side_b:
            if adjoint[i, j] == 1:
                crossing.append((min(i, j), max(i, j)))
    crossing = sorted(set(crossing))
    crossing_vertices = tuple(sorted({node for edge in crossing for node in edge}))
    return SpectralCut(
        eigenvalue=float(eigenvalue),
        eigenvector=tuple(float(value) for value in signed),
        side_a=side_a,
        side_b=side_b,
        crossing_edges=tuple(crossing),
        crossing_vertices=crossing_vertices,
    )


def map_spectral_cut(
    graph: nx.Graph,
    component_nodes: NodeTuple,
    edge_nodes: tuple[EdgeTuple, ...],
    spectral_cut: SpectralCut,
) -> ComponentPartition:
    """Map an adjoint edge cut to the original causal cut (Lemma 2)."""
    if not spectral_cut.side_a or not spectral_cut.side_b:
        return _trivial_component(
            component_nodes,
            edge_nodes,
            "empty_spectral_side",
            spectral_cut,
        )
    if not spectral_cut.crossing_edges:
        return _trivial_component(
            component_nodes,
            edge_nodes,
            "empty_adjoint_cut",
            spectral_cut,
        )

    middle: set[int] = set()
    for i, j in spectral_cut.crossing_edges:
        shared = set(edge_nodes[i]) & set(edge_nodes[j])
        if len(shared) != 1:
            raise RuntimeError("crossing line vertices must share one endpoint")
        middle.update(shared)

    causal_cut = {
        endpoint
        for index in spectral_cut.crossing_vertices
        for endpoint in edge_nodes[index]
    }
    neighbors = {
        int(neighbor)
        for node in middle
        for neighbor in graph.neighbors(node)
        if neighbor not in middle
    }
    if causal_cut != middle | neighbors:
        raise RuntimeError("CA-induced cut does not equal M plus one-hop neighbors")

    side_a_nodes = {
        endpoint for index in spectral_cut.side_a for endpoint in edge_nodes[index]
    }
    side_b_nodes = {
        endpoint for index in spectral_cut.side_b for endpoint in edge_nodes[index]
    }
    set_a = side_a_nodes - causal_cut
    set_b = set(component_nodes) - set_a - causal_cut
    expected_b = side_b_nodes - causal_cut
    if set_b != expected_b:
        raise RuntimeError("spectral side B and complement mapping disagree")

    v1 = set_a | causal_cut
    v2 = set_b | causal_cut
    if v1 | v2 != set(component_nodes):
        raise RuntimeError("CPA partitions do not cover the component")
    if v1 & v2 != causal_cut:
        raise RuntimeError("CPA partition overlap must equal the causal cut")
    if any(graph.has_edge(u, v) for u in set_a for v in set_b):
        raise RuntimeError("exclusive CPA sides remain adjacent")

    is_trivial = (
        len(v1) == len(component_nodes)
        or len(v2) == len(component_nodes)
        or causal_cut == set(component_nodes)
    )
    if is_trivial:
        reason = "causal_cut_covers_component"
        executable = (component_nodes,)
    else:
        reason = "nontrivial_spectral_cut"
        executable = (tuple(sorted(v1)), tuple(sorted(v2)))
    return ComponentPartition(
        component_nodes=component_nodes,
        edge_nodes=edge_nodes,
        spectral_cut=spectral_cut,
        middle=tuple(sorted(middle)),
        neighbors=tuple(sorted(neighbors)),
        causal_cut=tuple(sorted(causal_cut)),
        set_a=tuple(sorted(set_a)),
        set_b=tuple(sorted(set_b)),
        v1=tuple(sorted(v1)),
        v2=tuple(sorted(v2)),
        executable_subproblems=executable,
        is_trivial=is_trivial,
        reason=reason,
    )


def _trivial_component(
    component_nodes: NodeTuple,
    edge_nodes: tuple[EdgeTuple, ...],
    reason: str,
    spectral_cut: SpectralCut | None = None,
) -> ComponentPartition:
    return ComponentPartition(
        component_nodes=component_nodes,
        edge_nodes=edge_nodes,
        spectral_cut=spectral_cut,
        middle=(),
        neighbors=(),
        causal_cut=(),
        set_a=component_nodes,
        set_b=(),
        v1=component_nodes,
        v2=(),
        executable_subproblems=(component_nodes,),
        is_trivial=True,
        reason=reason,
    )


def partition_component(graph: nx.Graph, nodes: NodeTuple) -> ComponentPartition:
    adjoint, edge_nodes = construct_adjoint_graph(graph, nodes)
    if len(nodes) == 1:
        return _trivial_component(nodes, edge_nodes, "single_node")
    if len(edge_nodes) == 0:
        return _trivial_component(nodes, edge_nodes, "isolated_component")
    if len(edge_nodes) == 1:
        return _trivial_component(nodes, edge_nodes, "single_edge")

    eigenvalue, vector = spectral_bisection(adjoint)
    cut = spectral_cut_from_vector(adjoint, vector, eigenvalue)
    return map_spectral_cut(graph, nodes, edge_nodes, cut)


def partition_superstructure(graph: nx.Graph) -> tuple[ComponentPartition, ...]:
    components = sorted(
        (tuple(sorted(int(node) for node in nodes)) for nodes in nx.connected_components(graph)),
        key=lambda nodes: nodes[0],
    )
    return tuple(partition_component(graph, nodes) for nodes in components)


# ---------------------------------------------------------------- Algorithm 2: PC

@dataclass(frozen=True)
class PCDiagnostics:
    max_order: int
    effective_max_order: int
    ci_tests: int
    removed_edges: int
    separating_sets: tuple[tuple[tuple[int, int], tuple[int, ...]], ...]


@dataclass(frozen=True)
class PCLocalResult:
    graph: np.ndarray
    diagnostics: PCDiagnostics


def normalize_cpdag(cpdag) -> np.ndarray:
    """Encode directed i->j as 1 and one undirected endpoint as -1."""
    raw = np.asarray(cpdag)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise ValueError("CPDAG must be square")
    d = raw.shape[0]
    normalized = np.zeros((d, d), dtype=np.int64)
    for i, j in combinations(range(d), 2):
        forward = raw[i, j] != 0
        reverse = raw[j, i] != 0
        if forward and reverse:
            normalized[i, j] = -1
        elif forward:
            normalized[i, j] = 1
        elif reverse:
            normalized[j, i] = 1
    return normalized


def _is_adjacent(graph: np.ndarray, x: int, y: int) -> bool:
    return bool(graph[x, y] or graph[y, x])


def _is_undirected(graph: np.ndarray, x: int, y: int) -> bool:
    return bool(graph[x, y] and graph[y, x])


def _is_directed(graph: np.ndarray, x: int, y: int) -> bool:
    return bool(graph[x, y] and not graph[y, x])


def _orient_edge(graph: np.ndarray, source: int, target: int) -> bool:
    if not _is_undirected(graph, source, target):
        return False
    graph[target, source] = 0
    return True


def orient_v_structures_r1_r3(
    skeleton: np.ndarray,
    separating_sets: dict[tuple[int, int], list[int]],
) -> np.ndarray:
    """Orient unshielded colliders and apply Algorithm 2 rules R1--R3."""
    graph = np.asarray(skeleton, dtype=np.int64).copy()
    d = graph.shape[0]

    for x, y in combinations(range(d), 2):
        if _is_adjacent(graph, x, y):
            continue
        separator = set(separating_sets.get((x, y), ()))
        for middle in range(d):
            if (
                middle not in separator
                and _is_adjacent(graph, x, middle)
                and _is_adjacent(graph, y, middle)
            ):
                _orient_edge(graph, x, middle)
                _orient_edge(graph, y, middle)

    changed = True
    while changed:
        changed = False

        # R1: x -> y - z and x, z nonadjacent implies y -> z.
        for x in range(d):
            for y in range(d):
                if not _is_directed(graph, x, y):
                    continue
                for z in range(d):
                    if (
                        z not in (x, y)
                        and _is_undirected(graph, y, z)
                        and not _is_adjacent(graph, x, z)
                    ):
                        changed |= _orient_edge(graph, y, z)

        # R2: x - y and x -> z -> y implies x -> y.
        for x, y in combinations(range(d), 2):
            if not _is_undirected(graph, x, y):
                continue
            for source, target in ((x, y), (y, x)):
                if any(
                    z not in (source, target)
                    and _is_directed(graph, source, z)
                    and _is_directed(graph, z, target)
                    for z in range(d)
                ):
                    changed |= _orient_edge(graph, source, target)
                    break

        # R3: x-y, x-z, x-w, z->y, w->y and z,w nonadjacent.
        for x, y in combinations(range(d), 2):
            if not _is_undirected(graph, x, y):
                continue
            for source, target in ((x, y), (y, x)):
                parents = [
                    z
                    for z in range(d)
                    if z not in (source, target)
                    and _is_undirected(graph, source, z)
                    and _is_directed(graph, z, target)
                ]
                if any(
                    not _is_adjacent(graph, z, w)
                    for z, w in combinations(parents, 2)
                ):
                    changed |= _orient_edge(graph, source, target)
                    break
    return graph


def run_bounded_pc(
    data,
    k_pc: int,
    alpha: float = 0.05,
    *,
    ci_test,
) -> PCLocalResult:
    """
    Run stable-PC skeleton search through order ``k_pc`` and orient it. ci_test(data, x, y, Z) returns a tuple that ends with
    the p-value; x, y and Z are columns of data.
    """
    values = np.asarray(data)
    if values.ndim != 2:
        raise ValueError("data must be a two-dimensional array")
    if values.shape[1] < 1:
        raise ValueError("data must contain at least one variable")
    if k_pc < 0:
        raise ValueError("k_pc must be non-negative")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")

    d = values.shape[1]
    effective = min(k_pc, max(d - 2, 0))
    skeleton = np.ones((d, d), dtype=np.int64) - np.eye(d, dtype=np.int64)
    separating_sets: dict[tuple[int, int], list[int]] = {}
    test = ci_test
    ci_tests = 0
    removed_edges = 0

    for order in range(effective + 1):
        snapshot = skeleton.copy()
        removals: dict[tuple[int, int], tuple[int, ...]] = {}
        for x, y in combinations(range(d), 2):
            if snapshot[x, y] == 0:
                continue
            neighbors_x = set(np.flatnonzero(snapshot[x])) - {y}
            neighbors_y = set(np.flatnonzero(snapshot[y])) - {x}
            candidate_sets: list[tuple[int, ...]] = []
            seen: set[tuple[int, ...]] = set()
            for neighbors in (neighbors_x, neighbors_y):
                if len(neighbors) < order:
                    continue
                for z in combinations(sorted(neighbors), order):
                    if z not in seen:
                        candidate_sets.append(z)
                        seen.add(z)

            for z in candidate_sets:
                result = test(values, x, y, list(z))
                p_value = float(result[-1])
                ci_tests += 1
                if p_value >= alpha:
                    removals[(x, y)] = z
                    break

        for (x, y), z in removals.items():
            if skeleton[x, y] != 0:
                skeleton[x, y] = skeleton[y, x] = 0
                separating_sets[(x, y)] = list(z)
                removed_edges += 1

    raw_cpdag = orient_v_structures_r1_r3(skeleton, separating_sets)
    diagnostics = PCDiagnostics(
        max_order=k_pc,
        effective_max_order=effective,
        ci_tests=ci_tests,
        removed_edges=removed_edges,
        separating_sets=tuple(
            (pair, tuple(separator))
            for pair, separator in sorted(separating_sets.items())
        ),
    )
    return PCLocalResult(
        graph=normalize_cpdag(raw_cpdag),
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------- Algorithm 2: merge

@dataclass(frozen=True)
class MergeConflict:
    pair: tuple[int, int]
    candidates: tuple[str, ...]
    selected: str


@dataclass(frozen=True)
class MergeDiagnostics:
    seed: int
    local_graphs: int
    overlap_pairs_inspected: int
    conflicts: tuple[MergeConflict, ...]

    @property
    def conflict_count(self) -> int:
        return len(self.conflicts)


def _pair_state(graph: np.ndarray, i: int, j: int) -> str | None:
    forward = graph[i, j]
    reverse = graph[j, i]
    if forward == 0 and reverse == 0:
        return None
    if forward == -1 or reverse == -1 or (forward != 0 and reverse != 0):
        return "undirected"
    if forward != 0:
        return "forward"
    return "reverse"


def _write_state(graph: np.ndarray, i: int, j: int, state: str) -> None:
    graph[i, j] = graph[j, i] = 0
    if state == "undirected":
        graph[i, j] = -1
    elif state == "forward":
        graph[i, j] = 1
    elif state == "reverse":
        graph[j, i] = 1
    else:
        raise ValueError(f"unknown pair state: {state}")


def merge_local_graphs(
    num_nodes: int,
    subproblems: tuple[tuple[int, ...], ...],
    local_graphs: tuple[np.ndarray, ...],
    seed: int = 0,
) -> tuple[np.ndarray, MergeDiagnostics]:
    """Merge local graphs; randomize only contradictory directions."""
    if len(subproblems) != len(local_graphs):
        raise ValueError("each subproblem must have exactly one local graph")
    if num_nodes < 1:
        raise ValueError("num_nodes must be positive")

    candidates: dict[tuple[int, int], set[str]] = {}
    pair_occurrences: dict[tuple[int, int], int] = {}
    for nodes, local in zip(subproblems, local_graphs, strict=True):
        matrix = np.asarray(local)
        if matrix.shape != (len(nodes), len(nodes)):
            raise ValueError("local graph dimension does not match its subproblem")
        if not np.isin(matrix, (-1, 0, 1)).all():
            raise ValueError("local graph values must use normalized CPDAG encoding")
        if np.any(np.diag(matrix) != 0):
            raise ValueError("local graph diagonal must be zero")
        reciprocal = (matrix != 0) & (matrix.T != 0)
        if np.any(reciprocal):
            raise ValueError("a normalized local edge must appear only once")
        for global_i, global_j in combinations(sorted(nodes), 2):
            pair_occurrences[(global_i, global_j)] = (
                pair_occurrences.get((global_i, global_j), 0) + 1
            )
        for local_i, local_j in combinations(range(len(nodes)), 2):
            state = _pair_state(matrix, local_i, local_j)
            if state is None:
                continue
            global_i, global_j = nodes[local_i], nodes[local_j]
            if global_j < global_i:
                global_i, global_j = global_j, global_i
                if state == "forward":
                    state = "reverse"
                elif state == "reverse":
                    state = "forward"
            candidates.setdefault((global_i, global_j), set()).add(state)

    merged = np.zeros((num_nodes, num_nodes), dtype=np.int64)
    rng = np.random.default_rng(seed)
    conflicts: list[MergeConflict] = []
    priority = {"undirected": 0, "forward": 1, "reverse": 2}
    for pair, states in sorted(candidates.items()):
        ordered = tuple(sorted(states, key=priority.__getitem__))
        if "forward" in states and "reverse" in states:
            selected = ("forward", "reverse")[int(rng.integers(0, 2))]
            conflicts.append(MergeConflict(pair, ordered, selected))
        elif "forward" in states:
            selected = "forward"
        elif "reverse" in states:
            selected = "reverse"
        else:
            selected = "undirected"
        _write_state(merged, pair[0], pair[1], selected)

    if np.any(np.diag(merged) != 0):
        raise RuntimeError("merged graph diagonal must be zero")
    if np.any((merged != 0) & (merged.T != 0)):
        raise RuntimeError("merged graph contains a reciprocal edge")
    return merged, MergeDiagnostics(
        seed=seed,
        local_graphs=len(local_graphs),
        overlap_pairs_inspected=sum(
            count > 1 for count in pair_occurrences.values()
        ),
        conflicts=tuple(conflicts),
    )


def drop_separated(subproblems, graphs):
    """Removes an edge from a local graph if another subproblem contains both variables and they are not adjacent there."""
    position = [{v: p for p, v in enumerate(nodes)} for nodes in subproblems]
    adjacent = [(g != 0) | (g.T != 0) for g in graphs]
    cleaned = []
    for nodes, graph in zip(subproblems, graphs):
        graph = graph.copy()
        for a, b in np.argwhere(graph != 0).tolist():
            u, v = nodes[a], nodes[b]
            if any(u in where and v in where and not edges[where[u], where[v]] for where, edges in zip(position, adjacent)):
                graph[a, b] = 0
        cleaned.append(graph)
    return cleaned


# ---------------------------------------------------------------- CPA with PC or another solver

def cpa(X, k_par=1, k_pc=3, alpha_cit=1e-4, alpha_pc=0.3, merge="union", seed=0, learn=None):
    """
    Returns the graph ([i, j] = 1 means i -> j, [i, j] = -1 means undirected, stored once) and a dict of statistics.
    learn: None for PC, otherwise a function from the data of a subproblem to a matrix with [i, j] != 0 for i -> j.
    """
    tests = FisherZ(X, alpha_cit)
    structure, partition_tests = superstructure(tests, k_par)
    subproblems = tuple(nodes for part in partition_superstructure(structure) for nodes in part.executable_subproblems)
    sizes = sorted(map(len, subproblems), reverse=True)
    print(f"superstructure with {structure.number_of_edges()} edges; {len(subproblems)} subproblems, sizes {sizes}", flush=True)

    graphs, pc_tests = [], 0
    for nodes in subproblems:
        if learn is not None:
            graphs.append((np.asarray(learn(X[:, list(nodes)])) != 0).astype(np.int64))
            continue
        result = run_bounded_pc(X[:, nodes], k_pc=k_pc, alpha=alpha_pc, ci_test=lambda _, x, y, Z, nodes=nodes: (
            tests.p_value(nodes[x], nodes[y], [nodes[z] for z in Z]),))
        graphs.append(result.graph)
        pc_tests += result.diagnostics.ci_tests
        if len(nodes) > 10:
            print(f"PC on {len(nodes)} variables done", flush=True)
    if merge == "separated":
        before = sum(int((g != 0).sum()) for g in graphs)
        graphs = drop_separated(subproblems, graphs)
        print(f"{before - sum(int((g != 0).sum()) for g in graphs)} local edges dropped, separated in another subproblem")
    graph, diagnostics = merge_local_graphs(X.shape[1], subproblems, tuple(graphs), seed=seed)
    return graph, {"partition_tests": partition_tests, "pc_tests": pc_tests, "conflicts": diagnostics.conflict_count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Continuous data csv with a header.")
    parser.add_argument("--groundtruth_path", type=str, required=True, help="Adjacency csv with a header, only used for the scores.")
    parser.add_argument("--output", type=str, required=True, help="csv that receives one line, with the columns of SADA.py and CAPA.py.")
    parser.add_argument("--k_par", type=int, default=1, help="Largest conditioning set for the superstructure.")
    parser.add_argument("--k_pc", type=int, default=3, help="Largest separating set in PC.")
    parser.add_argument("--alpha_cit", type=float, default=1e-4, help="Threshold of the tests for the superstructure.")
    parser.add_argument("--alpha_pc", type=float, default=0.3, help="Threshold of PC's tests.")
    parser.add_argument("--merge", type=str, default="union", choices=["union", "separated"], help="See the top of this file.")
    parser.add_argument("--seed", type=int, default=0, help="For opposite directions in the merge.")
    parser.add_argument("--solver", type=str, default="pc", choices=list(SOLVER_NAMES), help="Algorithm for the subproblems.")
    options = parser.parse_args()
    if min(options.k_par, options.k_pc) < 0 or not (0 < options.alpha_cit < 1 and 0 < options.alpha_pc < 1):
        raise ValueError("k_par and k_pc must be at least 0 and the thresholds between 0 and 1")
    X = pd.read_csv(options.data_path).to_numpy(dtype=float)
    learn = subset_solver(X, options.solver)    # loaded before the clock starts

    start = time.perf_counter()
    estimate, made = cpa(X, options.k_par, options.k_pc, options.alpha_cit, options.alpha_pc, options.merge, options.seed,
                         learn)
    elapsed = time.perf_counter() - start

    truth = (pd.read_csv(options.groundtruth_path).to_numpy() != 0).astype(int)
    scores = count_accuracy(truth, estimate)
    if not os.path.exists(options.output):
        with open(options.output, "w") as f:
            f.write("data_path,routine,P,R,F1,S,shd,time,CIT\n")
    with open(options.output, "a") as f:
        f.write(",".join(map(str, [options.data_path, SOLVER_NAMES[options.solver], *scores, elapsed, made["partition_tests"]])) + "\n")
    print(f"edges: {(estimate == 1).sum()} directed, {(estimate == -1).sum()} undirected; {made['conflicts']} opposite directions; "
          f"tests: {made['partition_tests']} for the superstructure, {made['pc_tests']} in PC")
    print("precision {:.3f} recall {:.3f} F1 {:.3f} spurious {:.3f} SHD {}".format(*scores), f"time {elapsed:.1f}s")
