"""
The order search of empirical_DEFT.py (step 3), the default since 2026-12-21; --insertion_rounds 0 turns it off.

The walks of utils/group_discovery.py move a group past the first group it is linked to and stop there. When no such move reduces the number
of group links, the search is stuck. Here a group may move to any position, also past several linked groups, when the total improves.

ONE ROUND. For every group and every position, the exact change of the score is a sum of changes of adjacent swaps:
    back[m, j]    order[j] moves before order[m], with order[:m] in front of both
    ahead[j, m]   order[j] moves behind order[m], with order[:m] without order[j] in front of both
so all K (K - 1) moves follow from two K x K tables. Each group proposes its best position. Moves over disjoint stretches of the order do not
affect each other (no other group gets a different set of predecessors), so the best ones are made together.

SEARCH (walks)
    every   walks until they are stuck, one round, walks again, and so on
    start   a fixed number of walk passes, then rounds only. A walk's move is also a move of a round, so at the end the walks are stuck too
Both stop when a round finds no improving move. The score falls in every round.

TABLES, d variables in K groups of bounded size. L(T | Q) is the number of links into T when its predecessors are Q.
    slow    one OrderScorer.pair_change per entry. An entry of ahead takes order[j] out of the prefix, O(d^2); a round costs O(d^4)
    fast    with Q = order[:m] and x = order[m], the entries of step m need only
                L(g | Q) for g outside Q and L(g | Q - g) for g in Q, before and after x joins Q     marginal_counts
                L(x | Q + g) for g outside Q and L(x | Q - g) for g in Q                             conditional_counts
            Adding or removing one variable is a rank-one change, so every count costs O(d) and a round O(d^3). Groups of one variable are
            done together with matrix operations, larger ones in a loop. Same tests as slow, up to rounding; only for the score "edges".
            Compared with slow by legacy/scripts/check_insertion_tables.py.
    reuse   utils/order_search_fast.py, only for walks = "start": also groups with several variables without a loop, table rows that a
            round cannot change are kept, and faster walks. Same moves as fast; compared with it by legacy/scripts/check_order_search.py.
The default is reuse for walks = "start" and fast for walks = "every".
"""
import time

import numpy as np

from utils.group_discovery import TOLERANCE, refine_order

WALKS = ["every", "start"]


# ---------------------------------------------------------------- tables, slow

def slow_tables(scorer, order):
    K = len(order)
    back, ahead = np.zeros((K, K)), np.zeros((K, K))
    scorer.reset()
    for m, group in enumerate(order):                             # the prefix is order[:m]
        for j in range(m + 1, K):
            back[m, j] = scorer.pair_change(group, order[j])
        for j in range(m):
            state = scorer.save()
            scorer.remove(order[j])
            ahead[j, m] = scorer.pair_change(order[j], group)
            scorer.restore(state)
        scorer.add(group)
    return back, ahead


# ---------------------------------------------------------------- tables, fast

def links_without(scorer, T, g):
    """Number of links into T when its predecessors are Q without g. g is in Q; T is outside Q, or T = g."""
    A, own = scorer.A, scorer.columns[g]
    inverse = np.linalg.inv(A[own, own])
    C = A[:, own] @ inverse                                       # taking g out of Q turns A into A - C A[g, :]
    if T == g:
        beta, rss = -C, -np.diagonal(inverse)
    else:
        target = scorer.columns[T]
        beta = A[:, target] - C @ A[own, target]
        rss = np.diagonal(A[target, target]) - np.sum(C[target] * A[target, own], axis=1)
    cut = scorer.cut(scorer.size[T], scorer.q - scorer.size[g])
    inside = scorer.inside.copy()
    inside[g] = False

    use = inside[scorer.single]
    v = scorer.single_var[use]
    w = np.sum(C[v] * A[v, own], axis=1) - A[v, v]
    count = int(np.sum(np.max(beta[v] ** 2 / rss, axis=1) / w >= cut[scorer.single[use]])) if len(v) else 0
    for ids, variables in scorer.blocks:
        use = inside[ids]
        if use.any():
            v = variables[use]
            W = C[v] @ A[v, own].transpose(0, 2, 1) - A[v[:, :, None], v[:, None, :]]
            b = beta[v]
            count += int(np.sum(np.max(np.sum(b * np.linalg.solve(W, b), axis=1) / rss, axis=1) >= cut[ids[use]]))
    return count


class Prefix:
    """What all counts for one prefix Q share: the rows of Q and the columns of all groups with one variable, g."""

    def __init__(self, scorer):
        A, g = scorer.A, scorer.single_var
        self.scorer = scorer
        self.inside = scorer.inside[scorer.single]
        self.place = np.flatnonzero(self.inside)                  # column of every single row
        self.rows = g[self.place]
        self.a = A[g, g]                                          # > 0 outside Q: residual variance; < 0 in Q: -inverse(S_QQ)[g, g]
        self.w = -self.a[self.place]
        self.U = A[np.ix_(self.rows, g)]
        self.U2 = self.U ** 2
        self.W = self.w[:, None] + self.U2 / self.a               # w of every row after g has joined or left Q
        self.blocks = []
        for ids, variables in scorer.blocks:
            use = scorer.inside[ids]
            if use.any():
                v = variables[use]
                inverse = np.linalg.inv(-A[v[:, :, None], v[:, None, :]])
                U = A[v[:, :, None], g[None, None, :]]
                self.blocks.append((ids[0], v, inverse, U, np.sum(U * (inverse @ U), axis=1)))

    def cuts(self, group, inside, outside):
        """Per column the cut for predecessor groups as large as group; inside, outside: number of predecessors for g in / not in Q."""
        value = np.zeros(len(self.a))
        if self.inside.any():
            value[self.inside] = self.scorer.cut(1, inside)[group]
        if not self.inside.all():
            value[~self.inside] = self.scorer.cut(1, outside)[group]
        return value


def marginal_counts(scorer, prefix):
    """Per group g: L(g | Q) if g is outside Q, L(g | Q - g) if it is in Q."""
    count = np.zeros(scorer.K)
    if len(scorer.single):
        p, q, first = prefix, scorer.q, scorer.single[0]
        cut = p.cuts(first, q - 1, q)
        accepted = np.where(p.inside, p.U2 >= -cut * p.a * p.W, p.U2 >= cut * p.a * p.w[:, None])
        accepted[np.arange(len(p.place)), p.place] = False        # g is not its own predecessor
        found = accepted.sum(axis=0)
        for group, _, _, _, u in p.blocks:
            found = found + (u / np.where(p.inside, -(p.a + u), p.a) >= p.cuts(group, q - 1, q)).sum(axis=0)
        count[scorer.single] = found
    for ids, _ in scorer.blocks:
        for g in ids:
            count[g] = links_without(scorer, g, g) if scorer.inside[g] else scorer.links(g).sum()
    return count


def conditional_counts(scorer, prefix, x):
    """Per group g other than x, which is outside Q: L(x | Q + g) if g is outside Q, L(x | Q - g) if it is in Q."""
    count = np.zeros(scorer.K)

    def one(g):
        return links_without(scorer, x, g) if scorer.inside[g] else scorer.links(x, extra=g).sum()

    if scorer.size[x] > 1:
        for g in range(scorer.K):
            if g != x:
                count[g] = one(g)
        return count
    p, q, A, first = prefix, scorer.q, scorer.A, scorer.single[0]
    column = A[:, scorer.columns[x].start]
    c = column[scorer.single_var]
    slope = c / p.a
    rss = column[scorer.columns[x].start] - c * slope             # of x, after g has joined or left Q
    mine = scorer.single == x
    rss[mine] = 1.0                                               # the column of x itself is not used
    cut = p.cuts(first, q - 1, q + 1)
    accepted = (column[p.rows][:, None] - p.U * slope) ** 2 >= cut * rss * p.W
    accepted[np.arange(len(p.place)), p.place] = False
    found = accepted.sum(axis=0) + (~p.inside & (c * slope >= cut * rss))     # the second term: g itself, when it joins
    for group, v, inverse, U, u in p.blocks:
        b = column[v]
        y = np.einsum("kij,kj->ki", inverse, b)
        bb, bu = np.sum(b * y, axis=1)[:, None], np.einsum("ki,kij->kj", y, U)
        explained = bb - 2 * slope * bu + slope ** 2 * u - (bu - slope * u) ** 2 / (p.a + u)
        found = found + (explained >= p.cuts(group, q - 1, q + 1) * rss).sum(axis=0)
    count[scorer.single] = found
    count[x] = 0
    for ids, _ in scorer.blocks:
        for g in ids:
            count[g] = one(g)
    return count


def fast_tables(scorer, order):
    assert scorer.objective == "edges" and scorer.allowed is None and not scorer.population
    K, names = len(order), np.array(order)
    back, ahead = np.zeros((K, K)), np.zeros((K, K))
    scorer.reset()
    prefix = Prefix(scorer)
    now = marginal_counts(scorer, prefix)
    for m, x in enumerate(order):                                 # the prefix is order[:m]
        given = conditional_counts(scorer, prefix, x)
        scorer.add(x)
        prefix = Prefix(scorer)
        then = marginal_counts(scorer, prefix)
        after, before = names[m + 1:], names[:m]
        back[m, m + 1:] = now[after] + given[after] - now[x] - then[after]
        ahead[:m, m] = given[before] + then[before] - now[before] - now[x]
        now = then
    return back, ahead


TABLES = {"fast": fast_tables, "slow": slow_tables}
TABLE_CHOICES = [*TABLES, "reuse"]


# ---------------------------------------------------------------- search

def insertion_round(scorer, order, tables="fast"):
    """Returns the new order, the number of moves, the number of adjacent swaps they stand for and the change of score."""
    return best_moves(order, *TABLES[tables](scorer, order))


def best_moves(order, back, ahead):
    """The moves of one round, given its tables; returns what insertion_round returns."""
    K, proposals = len(order), []
    for j in range(K):
        best = (-TOLERANCE, 0, j)                                 # change, distance, new position; the nearest of equally good positions
        if j > 0:
            change = np.cumsum(back[:j, j][::-1])                 # past order[j - 1], order[j - 2], ...
            t = int(change.argmin())
            best = min(best, (float(change[t]), t + 1, j - 1 - t))
        if j < K - 1:
            change = np.cumsum(ahead[j, j + 1:])                  # past order[j + 1], order[j + 2], ...
            t = int(change.argmin())
            best = min(best, (float(change[t]), t + 1, j + 1 + t))
        if best[1] > 0:
            proposals.append((*best, j))

    order, taken = list(order), np.zeros(K, dtype=bool)
    moves, swaps, gain = 0, 0, 0.0
    for change, distance, target, j in sorted(proposals):
        stretch = slice(min(j, target), max(j, target) + 1)
        if taken[stretch].any():
            continue
        taken[stretch] = True
        order.insert(target, order.pop(j))                        # changes positions inside the stretch only
        moves, swaps, gain = moves + 1, swaps + distance, gain + change
    return order, moves, swaps, gain


def refine_with_insertions(scorer, order, max_rounds, walks="start", start_passes=2, tables=None, max_passes=100):
    """
    walks, tables: see the top of this file (tables None: its default); start_passes: passes of the walks when walks is "start".
    Returns the dict of refine_order for the final order (passes, moves and swaps of the walks) and "search": what the rounds did.
    history lists [step, score after it, seconds it took].
    """
    total = {"passes": 0, "moves": 0, "swaps": 0}
    history, rounds, insertions, insertion_swaps, drift, converged = [], 0, 0, 0, 0.0, False
    begin = time.time()

    def note(step, score, start):
        history.append([step, float(score), round(time.time() - start, 2)])
        print(f"order search: {step}, score {score:g}, {history[-1][2]} s", flush=True)

    def walk(order, passes):
        start = time.time()
        state = refine_order(scorer, order, [passes])[passes]
        for name in total:
            total[name] += state[name]
        score = scorer.evaluate(state["order"])[1]
        note(f"walks, {state['passes']} passes", score, start)
        return state["order"], score

    if tables is None:
        tables = "reuse" if walks == "start" else "fast"
    if walks not in WALKS or tables not in TABLE_CHOICES or (tables == "reuse" and walks != "start"):
        raise ValueError(f"walks must be one of {WALKS} and tables one of {TABLE_CHOICES}; reuse needs walks = start")
    if tables == "reuse":
        from utils.order_search_fast import search
        return search(scorer, order, max_rounds, start_passes)
    order, score = walk(order, max_passes if walks == "every" else start_passes)
    while rounds < max_rounds:
        start = time.time()
        candidate, moves, swaps, gain = insertion_round(scorer, order, tables)
        rounds += 1
        if moves == 0:
            converged = True
            note("round without an improving move", score, start)
            break
        fresh = scorer.evaluate(candidate)[1]                     # check: the sum of the swap changes is the total change
        drift = max(drift, abs(fresh - (score + gain)))
        if fresh >= score - TOLERANCE:                            # only possible through rounding in tests at the threshold
            note("round rejected", score, start)
            break
        order, score, insertions, insertion_swaps = candidate, fresh, insertions + moves, insertion_swaps + swaps
        note(f"round {rounds}, {moves} moves", score, start)
        if walks == "every":
            order, score = walk(order, max_passes)
    return {"order": order, **total, "seconds": time.time() - begin, "converged": converged,
            "search": {"walks": walks, "tables": tables, "rounds": rounds, "insertions": insertions,
                       "insertion_swaps": insertion_swaps, "converged": converged, "score_drift": float(drift), "history": history}}
