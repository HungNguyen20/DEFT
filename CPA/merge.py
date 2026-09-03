"""Paper merge rule for overlapping local CPDAGs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class MergeConflict:
    pair: tuple[int, int]
    candidates: tuple[str, ...]
    selected: str

    def artifact(self) -> dict[str, object]:
        return {
            "pair": list(self.pair),
            "candidates": list(self.candidates),
            "selected": self.selected,
        }


@dataclass(frozen=True)
class MergeDiagnostics:
    seed: int
    local_graphs: int
    overlap_pairs_inspected: int
    conflicts: tuple[MergeConflict, ...]

    @property
    def conflict_count(self) -> int:
        return len(self.conflicts)

    def artifact(self) -> dict[str, object]:
        return {
            "merge_seed": self.seed,
            "local_graphs": self.local_graphs,
            "overlap_pairs_inspected": self.overlap_pairs_inspected,
            "merge_conflicts": self.conflict_count,
            "conflict_decisions": [
                conflict.artifact() for conflict in self.conflicts
            ],
        }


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
