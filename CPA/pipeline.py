"""End-to-end fixed CPA pipeline: decomposition, local PC, and merge."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np

from decomposition import (
    CPADecompositionResult,
    run_oracle_decomposition,
)
from merge import MergeDiagnostics, merge_local_graphs
from pc_subroutine import (
    PCDiagnostics,
    PCLocalResult,
    run_bounded_pc,
)


LocalLearner = Callable[[np.ndarray, tuple[int, ...]], PCLocalResult | np.ndarray]


@dataclass(frozen=True)
class CPAPipelineResult:
    graph: np.ndarray
    decomposition: CPADecompositionResult
    local_diagnostics: tuple[PCDiagnostics | None, ...]
    merge_diagnostics: MergeDiagnostics
    local_learning_time: float
    merge_time: float
    total_time: float

    @property
    def CIT(self) -> int:
        return self.decomposition.CIT

    def artifact(self) -> dict[str, object]:
        value = self.decomposition.artifact()
        value.update(
            {
                "local_learning_time": self.local_learning_time,
                "merge_time": self.merge_time,
                "total_time": self.total_time,
                "local_learning": [
                    diagnostic.artifact() if diagnostic is not None else None
                    for diagnostic in self.local_diagnostics
                ],
                "merge": self.merge_diagnostics.artifact(),
                "graph": self.graph.tolist(),
            }
        )
        return value


def run_cpa_pipeline(
    data,
    truth,
    *,
    k_par: int = 2,
    k_pc: int = 3,
    alpha: float = 0.05,
    ci_test: str | object = "fisherz",
    merge_seed: int = 0,
    learner: LocalLearner | None = None,
) -> CPAPipelineResult:
    values = np.asarray(data)
    if values.ndim != 2:
        raise ValueError("data must be a two-dimensional array")

    total_start = perf_counter()
    decomposition = run_oracle_decomposition(truth, k_par=k_par)
    if values.shape[1] != decomposition.d:
        raise ValueError("data and ground-truth dimensions disagree")

    local_start = perf_counter()
    local_graphs: list[np.ndarray] = []
    diagnostics: list[PCDiagnostics | None] = []
    for nodes in decomposition.subproblems:
        local_data = values[:, nodes]
        if learner is None:
            learned = run_bounded_pc(
                local_data,
                k_pc=k_pc,
                alpha=alpha,
                ci_test=ci_test,
            )
        else:
            learned = learner(local_data, nodes)
        if isinstance(learned, PCLocalResult):
            local_graph = learned.graph
            diagnostics.append(learned.diagnostics)
        else:
            local_graph = np.asarray(learned, dtype=np.int64)
            diagnostics.append(None)
        if local_graph.shape != (len(nodes), len(nodes)):
            raise ValueError("learner returned a graph with the wrong dimension")
        local_graphs.append(local_graph)
    local_learning_time = perf_counter() - local_start

    merge_start = perf_counter()
    full_nodes = tuple(range(decomposition.d))
    if decomposition.subproblems == (full_nodes,):
        graph = local_graphs[0].copy()
        merge_diagnostics = MergeDiagnostics(
            seed=merge_seed,
            local_graphs=1,
            overlap_pairs_inspected=0,
            conflicts=(),
        )
    else:
        graph, merge_diagnostics = merge_local_graphs(
            decomposition.d,
            decomposition.subproblems,
            tuple(local_graphs),
            seed=merge_seed,
        )
    merge_time = perf_counter() - merge_start
    return CPAPipelineResult(
        graph=graph,
        decomposition=decomposition,
        local_diagnostics=tuple(diagnostics),
        merge_diagnostics=merge_diagnostics,
        local_learning_time=local_learning_time,
        merge_time=merge_time,
        total_time=perf_counter() - total_start,
    )
