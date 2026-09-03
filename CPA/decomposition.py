"""Paper-faithful CPA Algorithm 1 using oracle conditional independence."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from time import perf_counter
from types import MappingProxyType
from typing import Mapping

import networkx as nx
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from oracle_ci import CachedOracleCI


NodeTuple = tuple[int, ...]
EdgeTuple = tuple[int, int]
LineCutEdge = tuple[int, int]


@dataclass(frozen=True)
class CIStats:
    requested_max_order: int
    effective_max_order: int
    total_queries: int
    queries_by_order: tuple[tuple[int, int], ...]
    logical_requests: int
    cache_hits: int
    tested_pairs: int
    separated_pairs: int
    query_upper_bound: int

    def by_order(self) -> dict[int, int]:
        return dict(self.queries_by_order)


@dataclass(frozen=True)
class CITable:
    num_nodes: int
    max_order: int
    separating_sets: Mapping[EdgeTuple, NodeTuple]

    def has_separator(self, x: int, y: int) -> bool:
        pair = (min(int(x), int(y)), max(int(x), int(y)))
        return pair in self.separating_sets

    def get_separator(self, x: int, y: int) -> NodeTuple | None:
        pair = (min(int(x), int(y)), max(int(x), int(y)))
        return self.separating_sets.get(pair)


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

    def artifact(self) -> dict[str, object]:
        spectral = None
        if self.spectral_cut is not None:
            spectral = {
                "eigenvalue": self.spectral_cut.eigenvalue,
                "eigenvector": list(self.spectral_cut.eigenvector),
                "AA": list(self.spectral_cut.side_a),
                "BA": list(self.spectral_cut.side_b),
                "CA": [list(edge) for edge in self.spectral_cut.crossing_edges],
                "V_CA": list(self.spectral_cut.crossing_vertices),
            }
        return {
            "component_nodes": list(self.component_nodes),
            "edge_nodes": [list(edge) for edge in self.edge_nodes],
            "spectral": spectral,
            "M": list(self.middle),
            "N": list(self.neighbors),
            "C": list(self.causal_cut),
            "A": list(self.set_a),
            "B": list(self.set_b),
            "V1": list(self.v1),
            "V2": list(self.v2),
            "executable_subproblems": [
                list(nodes) for nodes in self.executable_subproblems
            ],
            "is_trivial": self.is_trivial,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CPADecompositionResult:
    d: int
    k_par: int
    effective_k_par: int
    ci_stats: CIStats
    superstructure_edges: tuple[EdgeTuple, ...]
    components: tuple[ComponentPartition, ...]
    subproblems: tuple[NodeTuple, ...]
    oracle_setup_time: float
    ci_table_time: float
    partition_time: float
    decomposition_time: float

    @property
    def CIT(self) -> int:
        return self.ci_stats.total_queries

    @property
    def connected_components(self) -> int:
        return len(self.components)

    @property
    def K(self) -> int:
        return len(self.subproblems)

    @property
    def subproblem_sizes(self) -> tuple[int, ...]:
        return tuple(len(nodes) for nodes in self.subproblems)

    @property
    def V_min(self) -> int:
        return min(self.subproblem_sizes)

    @property
    def V_max(self) -> int:
        return max(self.subproblem_sizes)

    @property
    def V_mean(self) -> float:
        return float(np.mean(self.subproblem_sizes))

    @property
    def V_var(self) -> float:
        return float(np.var(self.subproblem_sizes))

    @property
    def V_sum(self) -> int:
        return sum(self.subproblem_sizes)

    @property
    def overlap_node_occurrences(self) -> int:
        return self.V_sum - self.d

    @property
    def trivial_components(self) -> int:
        return sum(component.is_trivial for component in self.components)

    def structural_signature(self) -> tuple[object, ...]:
        """Timing-independent signature used to compare execution modes."""
        component_signatures = tuple(
            (
                component.component_nodes,
                component.edge_nodes,
                (
                    component.spectral_cut.side_a,
                    component.spectral_cut.side_b,
                    component.spectral_cut.crossing_edges,
                    component.spectral_cut.crossing_vertices,
                )
                if component.spectral_cut is not None
                else None,
                component.middle,
                component.neighbors,
                component.causal_cut,
                component.set_a,
                component.set_b,
                component.v1,
                component.v2,
                component.executable_subproblems,
                component.is_trivial,
                component.reason,
            )
            for component in self.components
        )
        return (
            self.d,
            self.k_par,
            self.effective_k_par,
            self.CIT,
            self.superstructure_edges,
            component_signatures,
            self.subproblems,
        )

    def artifact(self) -> dict[str, object]:
        return {
            "status": "success",
            "d": self.d,
            "k_par": self.k_par,
            "effective_k_par": self.effective_k_par,
            "oracle_setup_time": self.oracle_setup_time,
            "ci_table_time": self.ci_table_time,
            "partition_time": self.partition_time,
            "decomposition_time": self.decomposition_time,
            "CIT": self.CIT,
            "CIT_by_order": {
                str(order): count for order, count in self.ci_stats.queries_by_order
            },
            "CI_requests": self.ci_stats.logical_requests,
            "CI_cache_hits": self.ci_stats.cache_hits,
            "CIT_upper_bound": self.ci_stats.query_upper_bound,
            "CIT_upper_ratio": (
                self.CIT / self.ci_stats.query_upper_bound
                if self.ci_stats.query_upper_bound
                else 0.0
            ),
            "tested_pairs": self.ci_stats.tested_pairs,
            "separated_pairs": self.ci_stats.separated_pairs,
            "superstructure_edges": [
                list(edge) for edge in self.superstructure_edges
            ],
            "superstructure_edge_count": len(self.superstructure_edges),
            "connected_components": self.connected_components,
            "components": [component.artifact() for component in self.components],
            "subproblems": [list(nodes) for nodes in self.subproblems],
            "subproblem_sizes": list(self.subproblem_sizes),
            "K": self.K,
            "overlap_node_occurrences": self.overlap_node_occurrences,
            "V_min": self.V_min,
            "V_max": self.V_max,
            "V_mean": self.V_mean,
            "V_var": self.V_var,
            "V_sum": self.V_sum,
            "trivial_components": self.trivial_components,
        }


def query_upper_bound(num_nodes: int, max_order: int) -> int:
    if num_nodes < 2:
        return 0
    effective = min(max_order, num_nodes - 2)
    return comb(num_nodes, 2) * sum(
        comb(num_nodes - 2, order) for order in range(effective + 1)
    )


def build_oracle_ci_table(
    oracle_ci: CachedOracleCI,
    num_nodes: int,
    k_par: int = 2,
) -> tuple[CITable, CIStats]:
    """Enumerate all global low-order conditioning sets from Algorithm 1."""
    if k_par < 0:
        raise ValueError("k_par must be non-negative")
    if num_nodes != oracle_ci.num_nodes:
        raise ValueError("oracle dimension and num_nodes disagree")

    effective = min(k_par, max(num_nodes - 2, 0))
    nodes = tuple(range(num_nodes))
    separating_sets: dict[EdgeTuple, NodeTuple] = {}
    start_misses = oracle_ci.num_cache_misses
    start_requests = oracle_ci.num_requests
    start_hits = oracle_ci.num_cache_hits
    start_by_order = dict(oracle_ci.cache_misses_by_order)

    for x, y in combinations(nodes, 2):
        remaining = tuple(node for node in nodes if node not in (x, y))
        found = False
        for order in range(effective + 1):
            for conditioning_set in combinations(remaining, order):
                if oracle_ci.query(x, y, conditioning_set):
                    separating_sets[(x, y)] = conditioning_set
                    found = True
                    break
            if found:
                break

    oracle_ci.assert_counter_invariants()
    by_order = tuple(
        (
            order,
            oracle_ci.cache_misses_by_order.get(order, 0)
            - start_by_order.get(order, 0),
        )
        for order in range(effective + 1)
    )
    total_queries = oracle_ci.num_cache_misses - start_misses
    stats = CIStats(
        requested_max_order=k_par,
        effective_max_order=effective,
        total_queries=total_queries,
        queries_by_order=by_order,
        logical_requests=oracle_ci.num_requests - start_requests,
        cache_hits=oracle_ci.num_cache_hits - start_hits,
        tested_pairs=comb(num_nodes, 2),
        separated_pairs=len(separating_sets),
        query_upper_bound=query_upper_bound(num_nodes, effective),
    )
    if total_queries != sum(stats.by_order().values()):
        raise RuntimeError("total CIT and per-order CIT disagree")
    if total_queries > stats.query_upper_bound:
        raise RuntimeError("actual CIT exceeds the combinatorial upper bound")
    return (
        CITable(
            num_nodes=num_nodes,
            max_order=effective,
            separating_sets=MappingProxyType(separating_sets.copy()),
        ),
        stats,
    )


def build_superstructure(ci_table: CITable) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(ci_table.num_nodes))
    for x, y in combinations(range(ci_table.num_nodes), 2):
        if not ci_table.has_separator(x, y):
            graph.add_edge(x, y)
    return graph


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


def run_oracle_decomposition(
    truth,
    k_par: int = 2,
) -> CPADecompositionResult:
    """Run paper CPA Algorithm 1 and return auditable decomposition state."""
    total_start = perf_counter()
    setup_start = perf_counter()
    oracle_ci = CachedOracleCI(truth)
    oracle_setup_time = perf_counter() - setup_start

    ci_start = perf_counter()
    ci_table, ci_stats = build_oracle_ci_table(
        oracle_ci,
        num_nodes=oracle_ci.num_nodes,
        k_par=k_par,
    )
    superstructure = build_superstructure(ci_table)
    ci_table_time = perf_counter() - ci_start

    partition_start = perf_counter()
    components = partition_superstructure(superstructure)
    partition_time = perf_counter() - partition_start
    subproblems = tuple(
        nodes
        for component in components
        for nodes in component.executable_subproblems
    )
    if not subproblems:
        raise RuntimeError("decomposition must return at least one subproblem")
    if set().union(*(set(nodes) for nodes in subproblems)) != set(range(oracle_ci.num_nodes)):
        raise RuntimeError("decomposition subproblems do not cover all variables")
    oracle_ci.assert_counter_invariants()
    if ci_stats.total_queries != oracle_ci.num_query:
        raise RuntimeError("decomposition CIT does not match the oracle counter")

    edges = tuple(
        sorted(
            (min(int(u), int(v)), max(int(u), int(v)))
            for u, v in superstructure.edges
        )
    )
    return CPADecompositionResult(
        d=oracle_ci.num_nodes,
        k_par=k_par,
        effective_k_par=ci_stats.effective_max_order,
        ci_stats=ci_stats,
        superstructure_edges=edges,
        components=components,
        subproblems=subproblems,
        oracle_setup_time=float(oracle_setup_time),
        ci_table_time=float(ci_table_time),
        partition_time=float(partition_time),
        decomposition_time=float(perf_counter() - total_start),
    )
