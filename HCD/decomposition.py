"""Algorithm 1: oracle-CI causal cluster cut.

The operational interpretation follows the paper's stated O(d^3) high-level
complexity: only marginal and singleton-conditioned CI facts are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from operator import index
from typing import Callable, Iterable, Sequence


CIKey = tuple[int, int, tuple[int, ...]]


def _node_id(value: object) -> int:
    try:
        node = index(value)
    except TypeError as exc:
        raise TypeError(f"node id must be an integer, got {value!r}") from exc
    if node < 0:
        raise ValueError(f"node id must be non-negative, got {node}")
    return node


def canonical_ci_key(
    x: int,
    y: int,
    z: Iterable[int] = (),
) -> CIKey:
    """Canonicalize one symmetric CI query.

    Algorithm 1 permits an empty conditioning set or one singleton only.
    """
    x = _node_id(x)
    y = _node_id(y)
    if x == y:
        raise ValueError("CI endpoints must be different")

    normalized_z = tuple(sorted(_node_id(node) for node in z))
    if len(normalized_z) != len(set(normalized_z)):
        raise ValueError("conditioning set contains duplicate nodes")
    if len(normalized_z) > 1:
        raise ValueError(
            "paper Algorithm 1 only permits empty or singleton conditioning"
        )
    if x in normalized_z or y in normalized_z:
        raise ValueError("conditioning nodes must differ from both endpoints")

    first, second = sorted((x, y))
    return first, second, normalized_z


class CachedCI:
    """Canonical, per-run cache over an injected oracle CI callable.

    The wrapped callable and this class both use ``True`` to mean independent.
    ``num_cache_misses`` is therefore the number of physical oracle calls.
    """

    def __init__(self, query: Callable[[int, int, tuple[int, ...]], bool]):
        if not callable(query):
            raise TypeError("query must be callable")
        self._query = query
        self._cache: dict[CIKey, bool] = {}
        self.num_requests = 0
        self.num_cache_hits = 0
        self.num_cache_misses = 0
        self.num_marginal_requests = 0
        self.num_singleton_requests = 0
        self.num_marginal_cache_misses = 0
        self.num_singleton_cache_misses = 0

    def query(self, x: int, y: int, z: Iterable[int] = ()) -> bool:
        key = canonical_ci_key(x, y, z)
        self.num_requests += 1
        if key[2]:
            self.num_singleton_requests += 1
        else:
            self.num_marginal_requests += 1
        if key in self._cache:
            self.num_cache_hits += 1
            return self._cache[key]

        result = bool(self._query(key[0], key[1], key[2]))
        self._cache[key] = result
        self.num_cache_misses += 1
        if key[2]:
            self.num_singleton_cache_misses += 1
        else:
            self.num_marginal_cache_misses += 1
        return result

    @property
    def cache(self) -> dict[CIKey, bool]:
        """Return a copy so callers cannot corrupt the per-run fact table."""
        return dict(self._cache)


class _DisjointSet:
    def __init__(self, nodes: Sequence[int]):
        self._parent = {node: node for node in nodes}

    def find(self, node: int) -> int:
        parent = self._parent[node]
        while parent != self._parent[parent]:
            parent = self._parent[parent]
        while node != parent:
            next_node = self._parent[node]
            self._parent[node] = parent
            node = next_node
        return parent

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        # Always choose the smaller root for deterministic serialization.
        new_root, old_root = sorted((left_root, right_root))
        self._parent[old_root] = new_root

    def components(self) -> tuple[frozenset[int], ...]:
        groups: dict[int, set[int]] = {}
        for node in sorted(self._parent):
            groups.setdefault(self.find(node), set()).add(node)
        ordered = sorted(groups.values(), key=lambda group: min(group))
        return tuple(frozenset(group) for group in ordered)


@dataclass(frozen=True)
class CausalClusterCutResult:
    """Typed output of paper Algorithm 1."""

    cut_set: frozenset[int]
    base_components: tuple[frozenset[int], ...]
    clusters: tuple[frozenset[int], ...]
    ci_num_requests: int
    ci_num_cache_hits: int
    ci_num_cache_misses: int
    ci_num_marginal_requests: int
    ci_num_singleton_requests: int
    ci_num_marginal_cache_misses: int
    ci_num_singleton_cache_misses: int


def _normalize_nodes(nodes: Iterable[int]) -> tuple[int, ...]:
    normalized = tuple(sorted(_node_id(node) for node in nodes))
    if not normalized:
        raise ValueError("Algorithm 1 requires at least one node")
    if len(normalized) != len(set(normalized)):
        raise ValueError("node ids must be unique")
    if normalized != tuple(range(len(normalized))):
        raise ValueError(
            "current PaperHCD pipeline requires contiguous node ids 0..d-1"
        )
    return normalized


def _validate_cut_result(
    nodes: tuple[int, ...],
    cut_set: frozenset[int],
    base_components: tuple[frozenset[int], ...],
    clusters: tuple[frozenset[int], ...],
) -> None:
    node_set = set(nodes)
    remaining = node_set - set(cut_set)
    if not remaining:
        raise ValueError(
            "Algorithm 1 marked every node as cut; paper assumptions are "
            "violated or the CI provider is inconsistent"
        )
    if not base_components or any(not component for component in base_components):
        raise ValueError("base components must be nonempty")

    base_union: set[int] = set()
    for component in base_components:
        if base_union.intersection(component):
            raise ValueError("base components must be pairwise disjoint")
        base_union.update(component)
    if base_union != remaining:
        raise ValueError("base components must partition V-C")

    expected_clusters = tuple(
        frozenset(set(component).union(cut_set))
        for component in base_components
    )
    if clusters != expected_clusters:
        raise ValueError("each final cluster must be exactly S_i union C")
    if set().union(*clusters) != node_set:
        raise ValueError("final clusters must cover V")
    if len(clusters) >= 2:
        intersection = set(clusters[0])
        for cluster in clusters[1:]:
            intersection.intersection_update(cluster)
        if intersection != set(cut_set):
            raise ValueError("intersection of multiple clusters must equal C")


def causal_cluster_cut(
    nodes: Iterable[int],
    ci: CachedCI,
) -> CausalClusterCutResult:
    """Run the two deterministic stages of paper Algorithm 1.

    Stage A identifies ``C`` using two marginal-dependence predicates and one
    singleton-conditioned independence predicate. Stage B merges nodes in
    ``V-C`` only when they remain dependent marginally and after conditioning
    on every other singleton.
    """
    ordered_nodes = _normalize_nodes(nodes)
    if not isinstance(ci, CachedCI):
        raise TypeError("ci must be a CachedCI instance")

    cut_set: set[int] = set()
    for k in ordered_nodes:
        other_nodes = tuple(node for node in ordered_nodes if node != k)
        for i, j in combinations(other_nodes, 2):
            if ci.query(i, k, ()):
                continue
            if ci.query(j, k, ()):
                continue
            if ci.query(i, j, (k,)):
                cut_set.add(k)
                break

    base_nodes = tuple(node for node in ordered_nodes if node not in cut_set)
    if not base_nodes:
        raise ValueError(
            "Algorithm 1 marked every node as cut; cannot form base clusters"
        )

    disjoint_set = _DisjointSet(base_nodes)
    for i, j in combinations(base_nodes, 2):
        if ci.query(i, j, ()):
            continue
        merge_pair = True
        for k in ordered_nodes:
            if k == i or k == j:
                continue
            if ci.query(i, j, (k,)):
                merge_pair = False
                break
        if merge_pair:
            disjoint_set.union(i, j)

    frozen_cut = frozenset(cut_set)
    base_components = disjoint_set.components()
    clusters = tuple(
        frozenset(set(component).union(frozen_cut))
        for component in base_components
    )
    _validate_cut_result(
        ordered_nodes,
        frozen_cut,
        base_components,
        clusters,
    )
    return CausalClusterCutResult(
        cut_set=frozen_cut,
        base_components=base_components,
        clusters=clusters,
        ci_num_requests=ci.num_requests,
        ci_num_cache_hits=ci.num_cache_hits,
        ci_num_cache_misses=ci.num_cache_misses,
        ci_num_marginal_requests=ci.num_marginal_requests,
        ci_num_singleton_requests=ci.num_singleton_requests,
        ci_num_marginal_cache_misses=ci.num_marginal_cache_misses,
        ci_num_singleton_cache_misses=ci.num_singleton_cache_misses,
    )


def precompute_algorithm1_facts(
    nodes: Iterable[int],
    ci: CachedCI,
) -> int:
    """Materialize the exhaustive marginal/singleton fact table for tests."""
    ordered_nodes = _normalize_nodes(nodes)
    for i, j in combinations(ordered_nodes, 2):
        ci.query(i, j, ())
        for k in ordered_nodes:
            if k != i and k != j:
                ci.query(i, j, (k,))
    return ci.num_cache_misses
