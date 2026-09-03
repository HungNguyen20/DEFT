"""Paper decomposition with an empirical merge, subclassing legacy SAHCD."""

from __future__ import annotations

import numpy as np

from decomposition import CachedCI, causal_cluster_cut
from merge import is_dag, union_local_graphs_random
from SAHCD import SAHCD
from oraclecit import CitOracle


class PaperHCD(SAHCD):
    """HCD implementing Algorithm 1 and an empirical Algorithm-2 extension.

    Correctness has the same assumptions as the paper: the ground truth is a
    faithful DAG without latent variables, the high-level oracle is reliable,
    and the selected low-level learner is reliable. When local edge unions
    conflict, a seeded random policy returns a DAG; that policy is outside the
    paper's correctness theorem.
    """

    def __init__(self, data, True_data, args):
        data_array = np.asarray(data)
        truth_array = np.asarray(True_data)
        self._validate_inputs(data_array, truth_array)
        super().__init__(data_array, truth_array, args)
        self.causal_cut_set: set[int] = set()
        self.base_components: list[set[int]] = []
        self.local_results: list[tuple[tuple[int, ...], np.ndarray]] = []
        self.cluster_artifact: dict[str, object] = {}
        self.merge_seed = getattr(args, "merge_seed", 0)
        self.merge_diagnostics = None

    @staticmethod
    def _validate_inputs(data: np.ndarray, truth: np.ndarray) -> None:
        if data.ndim != 2 or data.shape[1] < 1:
            raise ValueError("observed data must have shape (n, d) with d>=1")
        if truth.ndim != 2 or truth.shape[0] != truth.shape[1]:
            raise ValueError("ground-truth adjacency must be square")
        if truth.shape[0] != data.shape[1]:
            raise ValueError(
                "ground-truth dimension must match observed data columns"
            )
        if not np.issubdtype(truth.dtype, np.number):
            raise ValueError("ground-truth adjacency must be numeric")
        if not np.all(np.isfinite(truth)):
            raise ValueError("ground-truth adjacency contains non-finite values")
        if np.any(np.diag(truth) != 0):
            raise ValueError("ground-truth DAG must have a zero diagonal")
        if not is_dag(truth):
            raise ValueError("ground-truth adjacency must be acyclic")

    def _reset_run_state(self) -> None:
        self.cit = CitOracle(self.True_data)
        self.global_graph = np.zeros((self.dim, self.dim), dtype=np.int64)
        self.IPset = []
        self.Sepset = []
        self.sepsets = []
        self.causal_cut_set = set()
        self.colider_set = set()
        self.base_components = []
        self.local_results = []
        self.cluster_artifact = {}
        self.merge_diagnostics = None
        self.avg_time = 0.0
        self.max_time = 0.0
        self.CIT = 0
        self.K = 0
        self.d = self.dim
        self.V_mean = 0.0
        self.V_var = 0.0

    def run(self):
        """Run Algorithm 1, inherited local learners, then random DAG merge."""
        self._reset_run_state()
        oracle_start = self.cit.num_query
        cached_ci = CachedCI(self.cit.query)
        cut_result = causal_cluster_cut(range(self.dim), cached_ci)

        self.causal_cut_set = set(cut_result.cut_set)
        # Compatibility alias only. Unlike legacy SAHCD, this is the explicit
        # Algorithm-1 causal cut set, not an intersection heuristic.
        self.colider_set = set(cut_result.cut_set)
        self.base_components = [
            set(component) for component in cut_result.base_components
        ]
        self.sepsets = [set(cluster) for cluster in cut_result.clusters]

        cluster_sizes = np.asarray(
            [len(cluster) for cluster in self.sepsets],
            dtype=float,
        )
        self.K = len(self.sepsets)
        self.d = self.dim
        self.V_mean = float(np.mean(cluster_sizes))
        self.V_var = float(np.var(cluster_sizes))

        oracle_delta = self.cit.num_query - oracle_start
        if oracle_delta != cached_ci.num_cache_misses:
            raise RuntimeError(
                "oracle query delta and CachedCI cache misses disagree"
            )
        self.CIT = int(oracle_delta)
        self.cluster_artifact = {
            "CIT": self.CIT,
            "K": self.K,
            "d": self.d,
            "V_mean": self.V_mean,
            "V_var": self.V_var,
            "causal_cut_set": sorted(self.causal_cut_set),
            "base_components": [
                sorted(component) for component in self.base_components
            ],
            "clusters": [sorted(cluster) for cluster in self.sepsets],
            "cit_requests": cached_ci.num_requests,
            "cit_cache_hits": cached_ci.num_cache_hits,
            "cit_cache_misses": cached_ci.num_cache_misses,
        }

        for cluster in self.sepsets:
            node_ids = tuple(sorted(cluster))
            if len(node_ids) == 1:
                local_adjacency = np.zeros((1, 1), dtype=np.int64)
            else:
                local_data = self.data[:, node_ids]
                local_adjacency, _ = self._learn_subgraph(local_data)
            self.local_results.append((node_ids, local_adjacency))

        self.global_graph, self.merge_diagnostics = union_local_graphs_random(
            self.dim,
            self.local_results,
            seed=self.merge_seed,
        )
        self.cluster_artifact["merge"] = self.merge_diagnostics.artifact()
        self.avg_time = self.avg_time / self.K
        return self.global_graph
