"""Strict Algorithm-2 union and an empirical seeded-random DAG resolver."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np


class GraphMergeError(ValueError):
    """Raised when local results cannot form the strict paper-mode DAG."""

    def __init__(
        self,
        message: str,
        *,
        adjacency: np.ndarray | None = None,
        reciprocal_edges: Sequence[tuple[int, int]] = (),
    ):
        super().__init__(message)
        self.adjacency = (
            None if adjacency is None else np.asarray(adjacency).copy()
        )
        self.reciprocal_edges = tuple(reciprocal_edges)


@dataclass(frozen=True)
class RandomMergeDiagnostics:
    """JSON-safe audit information for the random merge extension."""

    seed: int
    initial_directed_edges: int
    reciprocal_pairs: tuple[tuple[int, int], ...]
    reciprocal_kept_edges: tuple[tuple[int, int], ...]
    reciprocal_dropped_edges: tuple[tuple[int, int], ...]
    post_reciprocal_edges: int
    cycle_rejected_edges: tuple[tuple[int, int], ...]
    final_directed_edges: int

    def artifact(self) -> dict[str, object]:
        """Return a serializable representation for experiment logging."""
        return {
            "policy": "seeded_random_dag",
            "seed": self.seed,
            "initial_directed_edges": self.initial_directed_edges,
            "reciprocal_pair_count": len(self.reciprocal_pairs),
            "reciprocal_pairs": [
                list(edge) for edge in self.reciprocal_pairs
            ],
            "reciprocal_kept_edges": [
                list(edge) for edge in self.reciprocal_kept_edges
            ],
            "reciprocal_dropped_edges": [
                list(edge) for edge in self.reciprocal_dropped_edges
            ],
            "post_reciprocal_edges": self.post_reciprocal_edges,
            "cycle_rejected_edge_count": len(self.cycle_rejected_edges),
            "cycle_rejected_edges": [
                list(edge) for edge in self.cycle_rejected_edges
            ],
            "final_directed_edges": self.final_directed_edges,
        }


def is_dag(adjacency: np.ndarray) -> bool:
    """Return whether a square adjacency matrix represents a DAG."""
    matrix = np.asarray(adjacency)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False
    graph = matrix != 0
    np.fill_diagonal(graph, False)
    indegree = graph.sum(axis=0).astype(int)
    queue = deque(int(node) for node in np.flatnonzero(indegree == 0))
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for child in np.flatnonzero(graph[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(int(child))
    return visited == matrix.shape[0]


def _collect_local_union(
    d: int,
    local_results: Sequence[tuple[Sequence[int], np.ndarray]],
) -> np.ndarray:
    """Validate local outputs and collect their exact boolean edge union."""
    if not isinstance(d, (int, np.integer)) or isinstance(d, bool) or d < 1:
        raise ValueError("d must be a positive integer")

    global_adjacency = np.zeros((int(d), int(d)), dtype=np.int64)
    for node_ids, local_adjacency in local_results:
        mapping = tuple(int(node) for node in node_ids)
        if not mapping:
            raise GraphMergeError("local node mapping must be nonempty")
        if len(mapping) != len(set(mapping)):
            raise GraphMergeError("local node mapping contains duplicates")
        if any(node < 0 or node >= d for node in mapping):
            raise GraphMergeError("local node mapping is outside 0..d-1")

        local = np.asarray(local_adjacency)
        expected_shape = (len(mapping), len(mapping))
        if local.shape != expected_shape:
            raise GraphMergeError(
                f"local adjacency shape {local.shape} does not match "
                f"mapping length {len(mapping)}"
            )
        if not np.issubdtype(local.dtype, np.number):
            raise GraphMergeError("local adjacency must be numeric")
        if not np.all(np.isfinite(local)):
            raise GraphMergeError("local adjacency contains non-finite values")

        local_edges = local != 0
        np.fill_diagonal(local_edges, False)
        for local_source, local_target in np.argwhere(local_edges):
            source = mapping[int(local_source)]
            target = mapping[int(local_target)]
            global_adjacency[source, target] = 1

    np.fill_diagonal(global_adjacency, 0)
    return global_adjacency


def _reciprocal_pairs(adjacency: np.ndarray) -> tuple[tuple[int, int], ...]:
    d = adjacency.shape[0]
    return tuple(
        (source, target)
        for source in range(d)
        for target in range(source + 1, d)
        if adjacency[source, target] and adjacency[target, source]
    )


def union_local_graphs(
    d: int,
    local_results: Sequence[tuple[Sequence[int], np.ndarray]],
    *,
    validate_dag: bool = True,
) -> np.ndarray:
    """Map local adjacencies to global ids and take their boolean edge union."""
    global_adjacency = _collect_local_union(d, local_results)
    if validate_dag and not is_dag(global_adjacency):
        reciprocal_edges = _reciprocal_pairs(global_adjacency)
        edge_count = int(global_adjacency.sum())
        raise GraphMergeError(
            "Algorithm 2 edge union is cyclic or contains conflicting "
            "orientations; paper mode has no weighted conflict-resolution "
            f"rule (directed_edges={edge_count}, "
            f"reciprocal_pairs={len(reciprocal_edges)})",
            adjacency=global_adjacency,
            reciprocal_edges=reciprocal_edges,
        )
    return global_adjacency


def _would_create_cycle(
    adjacency: np.ndarray,
    source: int,
    target: int,
) -> bool:
    """Return whether inserting source→target would close a directed cycle."""
    if source == target:
        return True
    stack = [target]
    visited: set[int] = set()
    while stack:
        node = stack.pop()
        if node == source:
            return True
        if node in visited:
            continue
        visited.add(node)
        stack.extend(int(child) for child in np.flatnonzero(adjacency[node]))
    return False


def union_local_graphs_random(
    d: int,
    local_results: Sequence[tuple[Sequence[int], np.ndarray]],
    *,
    seed: int = 0,
) -> tuple[np.ndarray, RandomMergeDiagnostics]:
    """Resolve union conflicts randomly and return a reproducible DAG.

    This is an empirical extension, not paper-exact Algorithm 2. It uses only
    the local edge union and a seeded RNG: no ground truth, observed samples,
    learner confidence, or domain knowledge participates in a decision.
    """
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, bool)
        or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer")

    exact_union = _collect_local_union(d, local_results)
    candidate_union = exact_union.copy()
    reciprocal_pairs = _reciprocal_pairs(candidate_union)
    rng = np.random.default_rng(int(seed))
    kept: list[tuple[int, int]] = []
    dropped: list[tuple[int, int]] = []

    for first, second in reciprocal_pairs:
        if int(rng.integers(0, 2)) == 0:
            keep_edge = (first, second)
            drop_edge = (second, first)
        else:
            keep_edge = (second, first)
            drop_edge = (first, second)
        candidate_union[drop_edge] = 0
        kept.append(keep_edge)
        dropped.append(drop_edge)

    candidate_edges = [
        (int(source), int(target))
        for source, target in np.argwhere(candidate_union != 0)
    ]
    if candidate_edges:
        edge_order = rng.permutation(len(candidate_edges))
        candidate_edges = [candidate_edges[int(index)] for index in edge_order]

    final_adjacency = np.zeros_like(candidate_union)
    rejected: list[tuple[int, int]] = []
    for source, target in candidate_edges:
        if _would_create_cycle(final_adjacency, source, target):
            rejected.append((source, target))
        else:
            final_adjacency[source, target] = 1

    if not is_dag(final_adjacency):
        raise RuntimeError("random merge invariant failed: output is not a DAG")
    if np.any((final_adjacency != 0) & (exact_union == 0)):
        raise RuntimeError(
            "random merge invariant failed: output is not an exact-union "
            "subgraph"
        )

    diagnostics = RandomMergeDiagnostics(
        seed=int(seed),
        initial_directed_edges=int(exact_union.sum()),
        reciprocal_pairs=reciprocal_pairs,
        reciprocal_kept_edges=tuple(kept),
        reciprocal_dropped_edges=tuple(dropped),
        post_reciprocal_edges=int(candidate_union.sum()),
        cycle_rejected_edges=tuple(rejected),
        final_directed_edges=int(final_adjacency.sum()),
    )
    return final_adjacency, diagnostics
