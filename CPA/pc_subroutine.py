"""Depth-bounded stable PC used after the CPA decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from castle.common.independence_tests import CITest


@dataclass(frozen=True)
class PCDiagnostics:
    max_order: int
    effective_max_order: int
    ci_tests: int
    removed_edges: int
    separating_sets: tuple[tuple[tuple[int, int], tuple[int, ...]], ...]

    def artifact(self) -> dict[str, object]:
        return {
            "k_pc": self.max_order,
            "effective_k_pc": self.effective_max_order,
            "pc_ci_tests": self.ci_tests,
            "removed_edges": self.removed_edges,
            "separating_sets": [
                {"pair": list(pair), "set": list(separator)}
                for pair, separator in self.separating_sets
            ],
        }


@dataclass(frozen=True)
class PCLocalResult:
    graph: np.ndarray
    diagnostics: PCDiagnostics


def _ci_function(ci_test: str | object):
    if ci_test == "fisherz":
        return CITest.fisherz_test
    if ci_test == "g2":
        return CITest.g2_test
    if ci_test == "chi2":
        return CITest.chi2_test
    if callable(ci_test):
        return ci_test
    raise ValueError("ci_test must be one of fisherz/g2/chi2 or callable")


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
    ci_test: str | object = "fisherz",
) -> PCLocalResult:
    """Run stable-PC skeleton search through order ``k_pc`` and orient it."""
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
    test = _ci_function(ci_test)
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
