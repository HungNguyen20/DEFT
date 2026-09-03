"""Validated, cached oracle CI interface for paper-faithful CPA."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

import networkx as nx
import numpy as np

from oraclecit import CitOracle


def validate_truth_adjacency(truth) -> np.ndarray:
    """Return a binary DAG adjacency after validating the oracle input."""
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

    binary = np.asarray(adjacency != 0, dtype=np.int64)
    graph = nx.from_numpy_array(binary, create_using=nx.DiGraph)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("ground-truth adjacency must be acyclic")
    return binary


class CachedOracleCI:
    """Canonicalize/cache CI requests while counting physical oracle calls."""

    def __init__(self, truth) -> None:
        self.adjacency = validate_truth_adjacency(truth)
        self.num_nodes = int(self.adjacency.shape[0])
        self.oracle = CitOracle(self.adjacency)
        self.cache: dict[tuple[int, int, tuple[int, ...]], bool] = {}
        self.num_requests = 0
        self.num_cache_hits = 0
        self.num_cache_misses = 0
        self.cache_misses_by_order: Counter[int] = Counter()

    def canonical_key(
        self,
        x: int,
        y: int,
        conditioning_set: Iterable[int] = (),
    ) -> tuple[int, int, tuple[int, ...]]:
        x = int(x)
        y = int(y)
        if x == y:
            raise ValueError("CI endpoints must be distinct")
        if not (0 <= x < self.num_nodes and 0 <= y < self.num_nodes):
            raise ValueError("CI endpoint is outside the variable range")

        z = tuple(sorted({int(node) for node in conditioning_set}))
        if any(node < 0 or node >= self.num_nodes for node in z):
            raise ValueError("conditioning node is outside the variable range")
        if x in z or y in z:
            raise ValueError("conditioning set cannot contain a CI endpoint")
        if y < x:
            x, y = y, x
        return x, y, z

    def query(
        self,
        x: int,
        y: int,
        conditioning_set: Iterable[int] = (),
    ) -> bool:
        key = self.canonical_key(x, y, conditioning_set)
        self.num_requests += 1
        if key in self.cache:
            self.num_cache_hits += 1
            return self.cache[key]

        before = self.oracle.num_query
        result = bool(self.oracle.query(key[0], key[1], key[2]))
        if self.oracle.num_query != before + 1:
            raise RuntimeError("one cache miss must issue exactly one oracle query")
        self.cache[key] = result
        self.num_cache_misses += 1
        self.cache_misses_by_order[len(key[2])] += 1
        return result

    @property
    def num_query(self) -> int:
        """Physical CIT count, compatible with the legacy oracle interface."""
        return self.num_cache_misses

    def assert_counter_invariants(self) -> None:
        if self.num_cache_misses != self.oracle.num_query:
            raise RuntimeError("oracle calls and cache misses disagree")
        if self.num_requests != self.num_cache_hits + self.num_cache_misses:
            raise RuntimeError("CI request/cache counters disagree")
        if sum(self.cache_misses_by_order.values()) != self.num_cache_misses:
            raise RuntimeError("per-order CIT counters disagree")
