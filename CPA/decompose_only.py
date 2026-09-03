"""Public decomposition-only API with no data-CI or causal learner imports."""

from __future__ import annotations

from decomposition import (
    CPADecompositionResult,
    run_oracle_decomposition,
)


def run_decomposition_only(
    truth, *, k_par: int = 2
) -> CPADecompositionResult:
    result = run_oracle_decomposition(truth, k_par=k_par)
    if result.CIT != sum(result.ci_stats.by_order().values()):
        raise RuntimeError("decomposition CIT total disagrees with order counts")
    if set().union(*(set(nodes) for nodes in result.subproblems)) != set(
        range(result.d)
    ):
        raise RuntimeError("decomposition subproblems do not cover all nodes")
    return result


decompose_only = run_decomposition_only
