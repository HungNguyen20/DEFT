"""Oracle-only execution of paper Algorithm 1.

This module intentionally does not import SAHCD, PaperHCD, gCastle learners,
performance metrics, or Algorithm 2. It exists for decomposition-complexity
experiments independent of low-level causal discovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from decomposition import CachedCI, causal_cluster_cut
from merge import is_dag
from oraclecit import CitOracle


@dataclass(frozen=True)
class DecompositionOnlyResult:
    """Complete summary and structured output of one Algorithm-1 run."""

    oracle_setup_time: float
    decomposition_time: float
    total_time: float
    CIT: int
    CIT_marginal: int
    CIT_singleton: int
    CI_requests: int
    CI_cache_hits: int
    CI_marginal_requests: int
    CI_singleton_requests: int
    CIT_upper_bound: int
    CIT_upper_ratio: float
    K: int
    d: int
    C_size: int
    V_min: int
    V_max: int
    V_mean: float
    V_var: float
    V_sum: int
    causal_cut_set: tuple[int, ...]
    base_components: tuple[tuple[int, ...], ...]
    clusters: tuple[tuple[int, ...], ...]
    base_component_sizes: tuple[int, ...]
    subproblem_sizes: tuple[int, ...]

    def artifact(self) -> dict[str, object]:
        """Return a JSON-serializable audit record."""
        return {
            "status": "success",
            "oracle_setup_time": self.oracle_setup_time,
            "decomposition_time": self.decomposition_time,
            "total_time": self.total_time,
            "CIT": self.CIT,
            "CIT_marginal": self.CIT_marginal,
            "CIT_singleton": self.CIT_singleton,
            "CI_requests": self.CI_requests,
            "CI_cache_hits": self.CI_cache_hits,
            "CI_marginal_requests": self.CI_marginal_requests,
            "CI_singleton_requests": self.CI_singleton_requests,
            "CIT_upper_bound": self.CIT_upper_bound,
            "CIT_upper_ratio": self.CIT_upper_ratio,
            "K": self.K,
            "d": self.d,
            "C_size": self.C_size,
            "V_min": self.V_min,
            "V_max": self.V_max,
            "V_mean": self.V_mean,
            "V_var": self.V_var,
            "V_sum": self.V_sum,
            "causal_cut_set": list(self.causal_cut_set),
            "base_components": [
                list(component) for component in self.base_components
            ],
            "clusters": [list(cluster) for cluster in self.clusters],
            "base_component_sizes": list(self.base_component_sizes),
            "subproblem_sizes": list(self.subproblem_sizes),
        }


def _validate_truth_adjacency(truth) -> np.ndarray:
    adjacency = np.asarray(truth)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("ground-truth adjacency must be square")
    if adjacency.shape[0] < 1:
        raise ValueError("ground-truth adjacency must contain at least one node")
    if not np.issubdtype(adjacency.dtype, np.number):
        raise ValueError("ground-truth adjacency must be numeric")
    if not np.all(np.isfinite(adjacency)):
        raise ValueError("ground-truth adjacency contains non-finite values")
    if np.any(np.diag(adjacency) != 0):
        raise ValueError("ground-truth DAG must have a zero diagonal")
    if not is_dag(adjacency):
        raise ValueError("ground-truth adjacency must be acyclic")
    return np.asarray(adjacency != 0, dtype=np.int64)


def run_oracle_decomposition(truth) -> DecompositionOnlyResult:
    """Run only oracle Algorithm 1 and collect complexity statistics."""
    adjacency = _validate_truth_adjacency(truth)
    d = int(adjacency.shape[0])

    setup_start = perf_counter()
    oracle = CitOracle(adjacency)
    oracle_setup_time = perf_counter() - setup_start

    cached_ci = CachedCI(oracle.query)
    decomposition_start = perf_counter()
    cut_result = causal_cluster_cut(range(d), cached_ci)
    decomposition_time = perf_counter() - decomposition_start

    if cached_ci.num_cache_misses != oracle.num_query:
        raise RuntimeError("oracle calls and CachedCI misses disagree")
    if (
        cached_ci.num_marginal_cache_misses
        + cached_ci.num_singleton_cache_misses
        != cached_ci.num_cache_misses
    ):
        raise RuntimeError("marginal/singleton CIT breakdown is inconsistent")
    if (
        cached_ci.num_marginal_requests
        + cached_ci.num_singleton_requests
        != cached_ci.num_requests
    ):
        raise RuntimeError("marginal/singleton request breakdown is inconsistent")

    causal_cut_set = tuple(sorted(cut_result.cut_set))
    base_components = tuple(
        tuple(sorted(component)) for component in cut_result.base_components
    )
    clusters = tuple(
        tuple(sorted(cluster)) for cluster in cut_result.clusters
    )
    base_component_sizes = tuple(len(component) for component in base_components)
    subproblem_sizes = tuple(len(cluster) for cluster in clusters)
    sizes = np.asarray(subproblem_sizes, dtype=float)

    upper_bound = d * (d - 1) ** 2 // 2
    upper_ratio = (
        float(cached_ci.num_cache_misses / upper_bound)
        if upper_bound
        else 0.0
    )
    return DecompositionOnlyResult(
        oracle_setup_time=float(oracle_setup_time),
        decomposition_time=float(decomposition_time),
        total_time=float(oracle_setup_time + decomposition_time),
        CIT=int(cached_ci.num_cache_misses),
        CIT_marginal=int(cached_ci.num_marginal_cache_misses),
        CIT_singleton=int(cached_ci.num_singleton_cache_misses),
        CI_requests=int(cached_ci.num_requests),
        CI_cache_hits=int(cached_ci.num_cache_hits),
        CI_marginal_requests=int(cached_ci.num_marginal_requests),
        CI_singleton_requests=int(cached_ci.num_singleton_requests),
        CIT_upper_bound=int(upper_bound),
        CIT_upper_ratio=upper_ratio,
        K=len(clusters),
        d=d,
        C_size=len(causal_cut_set),
        V_min=int(np.min(sizes)),
        V_max=int(np.max(sizes)),
        V_mean=float(np.mean(sizes)),
        V_var=float(np.var(sizes)),
        V_sum=int(np.sum(sizes)),
        causal_cut_set=causal_cut_set,
        base_components=base_components,
        clusters=clusters,
        base_component_sizes=base_component_sizes,
        subproblem_sizes=subproblem_sizes,
    )
