"""
Steps 5 and 6 of empirical_DEFT.py --solver pc: one subproblem per group (the group and its parent groups), solved by PC in the order of the groups,
each starting from what the earlier ones found.

Parent groups come earlier in the order, so when a group is reached every pair of two parent variables is already settled: an earlier
subproblem contained it, or group discovery found no link between the two groups. Only pairs with a variable of the group are tested.

PC variants, all "stable" and with Fisher-z tests:
    prior      settled pairs are not tested but stay in the graph as neighbours, and edges between a parent and a variable of the group
               point to the latter. A pair is tested given neighbours of either of its variables, as in the original PC algorithm
    textbook   the same PC without prior knowledge: every subproblem starts from the complete graph
    gcastle    gcastle's PC (utils/local_discovery.py): no prior knowledge, conditions only on neighbours of the variable with the lower column
               number. Gives the graphs of utils/local_discovery.py with PC
prior is not offered with gcastle's one-sided rule: with p and x settled as not adjacent, p -> v could then never be tested given x, the
real parent of v, if p has the lower number.

Every test is computed from one correlation matrix; gcastle goes through all samples again for each test.
"""
import os
from itertools import combinations, islice

import numpy as np
from scipy.stats import norm

os.environ.setdefault("CASTLE_BACKEND", "pytorch")         # read when gcastle is imported
from castle.algorithms.pc.pc import orient

from utils.local_discovery import merge_adj_mtx

VARIANTS = ["prior", "textbook", "gcastle"]


class PCTests:
    """Fisher-z tests on a correlation matrix: independent iff p >= alpha, the same as |partial correlation| <= limit."""

    def __init__(self, n, alpha):
        self.n, self.critical, self.made, self.largest = n, norm.ppf(1 - alpha / 2), 0, 0

    def separator(self, S, i, j, candidates, k):
        """The first set of k candidates, in the order of combinations(), that separates i and j; None if there is none."""
        limit = np.tanh(self.critical / np.sqrt(self.n - k - 3))
        self.largest = max(self.largest, k)
        if k == 0:
            self.made += 1
            return [] if abs(S[i, j]) <= limit else None
        sets, size = combinations(candidates, k), 32
        while block := list(islice(sets, size)):
            nodes = np.empty((len(block), k + 2), dtype=int)
            nodes[:, 0], nodes[:, 1], nodes[:, 2:] = i, j, block
            R = S[nodes[:, :, None], nodes[:, None, :]]
            try:
                P = np.linalg.inv(R)
            except np.linalg.LinAlgError:
                P = np.linalg.pinv(R)
            hit = np.abs(P[:, 0, 1]) <= limit * np.sqrt(np.abs(P[:, 0, 0] * P[:, 1, 1]))
            if hit.any():
                first = int(hit.argmax())
                self.made += first + 1
                return list(block[first])
            self.made += len(block)
            size = min(4 * size, 4096)
        return None


def find_skeleton(S, tests, known, both_sides):
    """known[i, j]: 1 adjacent, 0 not adjacent, -1 to be tested. Returns the symmetric 0/1 graph and {(i, j): separating set}, i < j."""
    graph = np.where(known < 0, 1, known)
    np.fill_diagonal(graph, 0)
    pairs = [(i, j) for i, j in combinations(range(len(S)), 2) if known[i, j] < 0]
    separators, k, tested = {}, 0, True
    while tested:
        tested = False
        neighbours = [set(np.flatnonzero(row).tolist()) for row in graph]       # fixed during one round: the stable variant
        for i, j in pairs:
            if graph[i, j] == 0:
                continue
            sides = [neighbours[i] - {j}]
            if both_sides and k > 0 and neighbours[j] - {i} != sides[0]:
                sides.append(neighbours[j] - {i})
            for candidates in sides:
                if len(candidates) < k:
                    continue
                tested = True
                found = tests.separator(S, i, j, candidates, k)
                if found is not None:
                    graph[i, j] = graph[j, i] = 0
                    separators[i, j] = found
                    break
        k += 1
    return graph, separators


def local_discovery_in_order(groups, order, links, S, n, alpha, variant):
    """
    groups: {name: members}; order: list of names; links: {name: names of parent groups}; S: correlation matrix of all variables.
    Returns the graph, the groups and parents renumbered by position, the subproblem sizes and a dict with counts.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    position = {g: i for i, g in enumerate(order)}
    ordered = {i: list(groups[g]) for i, g in enumerate(order)}
    parents = {position[k]: sorted(position[p] for p in ps) for k, ps in links.items()}
    assert all(p < k for k, ps in parents.items() for p in ps)

    final, tests, sizes, settled_pairs, all_pairs = np.zeros((len(S),) * 2), PCTests(n, alpha), [], 0, 0
    for g, members in ordered.items():
        cols = sorted(members + [v for p in parents[g] for v in ordered[p]])
        sizes.append(len(cols))
        if len(cols) == 1:
            continue
        block = np.ix_(cols, cols)
        parent = ~np.isin(cols, members)
        settled = np.outer(parent, parent) & (variant == "prior")
        so_far = (final[block] != 0).astype(int)
        known = np.where(settled, so_far | so_far.T, -1)
        graph, separators = find_skeleton(S[block], tests, known, both_sides=variant != "gcastle")
        if variant == "prior":
            graph[settled] = so_far[settled]                                    # with the directions found before
            graph[np.outer(~parent, parent)] = 0                                # no edge from the group to a parent
        final = merge_adj_mtx(final, orient(graph, separators), members, cols)
        all_pairs += len(cols) * (len(cols) - 1) // 2
        settled_pairs += (int(settled.sum()) - int(np.diag(settled).sum())) // 2
    return final, ordered, parents, np.array(sizes), {"pc_tests": tests.made, "pc_largest_condition": tests.largest, "pairs": all_pairs,
                                                      "pairs_settled_before": settled_pairs}
