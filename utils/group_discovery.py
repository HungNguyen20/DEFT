"""
Steps 3 and 4 of empirical_DEFT.py: which groups are parents of which.
    OrderScorer         block-wise F-tests of the group links, given an order of the groups (step 4)
    refine_order        order refinement by walks that reduce the number of group links (step 3, version "walk")
    precision_pvalues   screening of group links with the precision matrix (version "screening")
Version "walk" continues with the rounds of utils/order_insertion.py (default since 2026-12-21).
Evidence for both versions, without the rounds: docs/extensions_report.md. empirical_DEFT.py uses refine(..., max_walk=None) and the score "edges";
max_walk=1, "bic" and population=True are only used by the experiments in legacy/.

================ ORDER REFINEMENT

For an order of the groups, group i is linked to a later group k iff the joint F-test of legacy/predecessor_discovery.py
rejects R_i _||_ R_k given the other predecessors of k. An order is scored by
    edges   the number of accepted group links
    bic     n * sum_k logdet Cov(R_k | its accepted parents) + penalty * log(n) * (number of parent coefficients)
Both are minimized. Members of one group are left unrestricted among themselves (a constant number of parameters).

ONE SWAP. If groups a, b are adjacent after the prefix Q, swapping them changes only the predecessor sets of a and b:
(a | Q, b | Q+a) becomes (b | Q, a | Q+b). Every other group keeps its predecessor set, hence its tests and its score.

SHARED WORK. The correlation matrix S is kept swept on the variables of Q:
    A[Q, Q] = -inverse(S_QQ),   A[Q, T] = coefficients of T on Q,   A[T, T] = residual covariance of T given Q.
So a | Q and b | Q are read off A, and conditioning on one more group is a low-rank correction. Moving one variable into
or out of Q costs O(d^2), one pass over all adjacent pairs O(d^3).

MOVES (max_walk)
    1      adjacent swaps only: swap iff the score improves.
    None   walks. Swapping two groups that are independent given Q changes nothing, so adjacent swaps alone cannot bring
           a misordered pair together when unrelated groups stand between them. A walk carries a group past unlinked
           groups up to the first linked one, and commits iff the score of the whole move improves. It is a sequence of
           adjacent swaps in which only the total must improve.
Equal scores never change the order. Passes alternate between left-to-right and right-to-left.

LIMIT. Without further assumptions, both scores identify the order only up to Markov equivalence: reversing some links
costs nothing, and those links keep the direction that the initial order gives them.

population=True: S is the correlation matrix implied by the SEM and a link is any nonzero partial dependence (up to a numerical
tolerance). This stands for oracle CI tests in the search; the experiment re-evaluates the resulting orders with
d-separation.

================ SCREENING

Two groups stay candidates iff they are dependent given ALL remaining variables. With exact tests this is the moral graph
(adjacent, or parents of a common child) lifted to groups, so no true link is lost. The screen does not use the order,
so it can remove links that a wrong order creates, except those between parents of a common child.

Finite samples: for groups i, k the smaller one is the target. Each target variable is regressed on all variables outside
its own group, the block of the other group is tested with the exact joint F-test, and the target-wise p-values are
combined by Bonferroni. Everything is read off inverse(S). Requires n > d; there is no correction across pairs.
A true edge can have a small partial correlation here, because the direct effect and the effect of common children can
cancel: coverage of true edges has to be measured, not assumed.
"""
import time

import numpy as np
from scipy.linalg.blas import dger
from scipy.stats import f as f_distribution

TOLERANCE = 1e-6           # smallest change of the score that counts as an improvement
POPULATION_CUT = 1e-14     # on explained / residual variance, i.e. |partial correlation| > 1e-7


class OrderScorer:
    def __init__(self, S, n, groups, alpha, objective="edges", penalty=1.0, allowed=None, population=False):
        """
        S: correlation matrix; groups: {g: members}, g = 0..K-1 are fixed names here, an order is a list of them
        allowed: optional symmetric K x K boolean matrix (screening); links outside it are never accepted
        """
        assert objective in ("edges", "bic") and not (population and objective == "bic")
        self.K, self.n, self.alpha = len(groups), n, alpha
        self.objective, self.penalty, self.allowed, self.population = objective, penalty, allowed, population
        perm = [v for g in range(self.K) for v in groups[g]]
        self.S = np.asfortranarray(S[np.ix_(perm, perm)])
        self.size = np.array([len(groups[g]) for g in range(self.K)])
        bounds = np.concatenate([[0], np.cumsum(self.size)])
        self.columns = [slice(bounds[g], bounds[g + 1]) for g in range(self.K)]
        self.single = np.flatnonzero(self.size == 1)
        self.single_var = bounds[self.single]
        self.blocks = []                                          # (groups of one size, their variables)
        for s in np.unique(self.size[self.size > 1]):
            ids = np.flatnonzero(self.size == s)
            self.blocks.append((ids, bounds[ids][:, None] + np.arange(s)))
        self.unique_size, self.size_index = np.unique(self.size, return_inverse=True)
        self.cuts, self.bic_cache = {}, {}
        self.reset()

    # ------------------------------------------------ the prefix Q

    def reset(self):
        self.A = self.S.copy(order="F")
        self.inside = np.zeros(self.K, dtype=bool)
        self.q = 0

    def save(self):
        return self.A.copy(order="F"), self.inside.copy(), self.q

    def restore(self, state):
        self.A, self.inside, self.q = state                       # a saved state is restored at most once

    def _sweep(self, v, sign):
        pivot, column = self.A[v, v], self.A[:, v].copy()
        self.A = dger(-1.0 / pivot, column, column, a=self.A, overwrite_a=1)
        column *= sign / pivot
        self.A[:, v] = column
        self.A[v, :] = column
        self.A[v, v] = -1.0 / pivot

    def add(self, g):
        assert not self.inside[g]
        for v in range(self.columns[g].start, self.columns[g].stop):
            self._sweep(v, 1.0)
        self.inside[g] = True
        self.q += self.size[g]

    def remove(self, g):
        assert self.inside[g]
        for v in range(self.columns[g].start, self.columns[g].stop):
            self._sweep(v, -1.0)
        self.inside[g] = False
        self.q -= self.size[g]

    # ------------------------------------------------ tests

    def cut(self, targets, predecessors):
        """Per group: smallest (explained / residual) sum of squares that rejects, Bonferroni over the targets."""
        if self.population:
            predecessors = targets = 0
        key = (int(targets), int(predecessors))
        if key not in self.cuts:
            if self.population:
                value = np.full(len(self.unique_size), POPULATION_CUT)
            else:
                dof = self.n - 1 - predecessors
                if dof < 1:
                    raise ValueError(f"needs more samples than predecessors: n = {self.n}, predecessors = {predecessors}")
                value = f_distribution.isf(self.alpha / targets, self.unique_size, dof) * self.unique_size / dof
            self.cuts[key] = value[self.size_index]
        return self.cuts[key]

    def _pair_statistic(self, e, T):
        """Group e as the last predecessor of T, after Q: coefficients of T on e, residual covariance of T, statistic of e."""
        A, e, T = self.A, self.columns[e], self.columns[T]
        G = np.linalg.solve(A[e, e], A[e, T]) if e.stop - e.start > 1 else A[e, T] / A[e.start, e.start]
        explained = A[e, T].T @ G
        residual = A[T, T] - explained
        return G, residual, np.max(np.diagonal(explained) / np.diagonal(residual))

    def linked(self, a, b):
        """Are a and b linked when they are adjacent after Q, in either order?"""
        if self.allowed is not None and not self.allowed[a, b]:
            return False
        return any(self._pair_statistic(e, T)[2] >= self.cut(self.size[T], self.q + self.size[e])[e]
                   for e, T in ((a, b), (b, a)))

    def links(self, T, extra=None):
        """Boolean vector over groups: the accepted parents of T when its predecessors are Q, or Q and the group extra."""
        A, columns = self.A, self.columns[T]
        statistic = np.zeros(self.K)
        beta, predecessors, U = A[:, columns], self.q, None
        if extra is None:
            rss = np.diagonal(A[columns, columns])
        else:
            e = self.columns[extra]
            G, residual, statistic[extra] = self._pair_statistic(extra, T)
            rss, beta = np.diagonal(residual), beta - A[:, e] @ G
            # inverse(S) on Q grows by U U'
            if self.size[extra] == 1:
                U = A[:, e] / np.sqrt(A[e.start, e.start])
            else:
                U = np.linalg.solve(np.linalg.cholesky(A[e, e]), A[:, e].T).T
            predecessors += self.size[extra]

        use = self.inside[self.single]
        v = self.single_var[use]
        if len(v):
            w = -A[v, v]
            if U is not None:
                w = w + np.sum(U[v] ** 2, axis=1)
            statistic[self.single[use]] = np.max(beta[v] ** 2 / rss, axis=1) / w
        for ids, variables in self.blocks:
            use = self.inside[ids]
            if use.any():
                v = variables[use]
                W = -A[v[:, :, None], v[:, None, :]]
                if U is not None:
                    W = W + U[v] @ U[v].transpose(0, 2, 1)
                b = beta[v]
                statistic[ids[use]] = np.max(np.sum(b * np.linalg.solve(W, b), axis=1) / rss, axis=1)
        accepted = statistic >= self.cut(self.size[T], predecessors)
        return accepted if self.allowed is None else accepted & self.allowed[:, T]

    # ------------------------------------------------ scores

    def bic(self, T, accepted):
        key = (T, accepted.tobytes())
        if key not in self.bic_cache:
            parents, columns = np.flatnonzero(np.repeat(accepted, self.size)), self.columns[T]
            R = self.S[columns, columns]
            if len(parents):
                cross = self.S[parents, columns]
                R = R - cross.T @ np.linalg.solve(self.S[np.ix_(parents, parents)], cross)
            self.bic_cache[key] = float(self.n * np.linalg.slogdet(R)[1]
                                        + self.penalty * np.log(self.n) * self.size[T] * len(parents))
        return self.bic_cache[key]

    def score(self, T, accepted):
        return int(accepted.sum()) if self.objective == "edges" else self.bic(T, accepted)

    def pair_change(self, a, b):
        """Change of the total score when a, b (adjacent after Q, a first) are swapped."""
        before = self.score(a, self.links(a)) + self.score(b, self.links(b, extra=a))
        after = self.score(b, self.links(b)) + self.score(a, self.links(a, extra=b))
        return after - before

    def evaluate(self, order):
        """{group: accepted parent groups} and the total score of an order, computed from scratch."""
        self.reset()
        parents, total = {}, 0.0
        for g in order:
            accepted = self.links(g)
            parents[g] = np.flatnonzero(accepted).tolist()
            total += self.score(g, accepted)
            self.add(g)
        return parents, total


def _try_move(scorer, group, others, forward):
    """
    Move group past others[0], others[1], ... (the groups it meets, nearest first). Returns (groups passed, change of score).
    On entry Q holds everything before the group; the caller restores Q.
    """
    def step(m):  # make group and others[m] adjacent after Q
        if forward:
            if m > 0:
                scorer.add(others[m - 1])
        else:
            scorer.remove(others[m])

    def change(m):
        return scorer.pair_change(group, others[m]) if forward else scorer.pair_change(others[m], group)

    if len(others) == 1:
        step(0)
        delta = change(0)
        return (1, delta) if delta < -TOLERANCE else (0, 0.0)

    start = scorer.save()
    for m in range(len(others)):
        step(m)
        if scorer.linked(group, others[m]):
            break
    else:
        return 0, 0.0
    last = change(m)
    if last >= -TOLERANCE:
        return 0, 0.0
    if m == 0:
        return 1, last
    scorer.restore(start)                                         # promising: add up the exact change of the whole move
    total = 0.0
    for m_ in range(m + 1):
        step(m_)
        total += change(m_)
    return (m + 1, total) if total < -TOLERANCE else (0, 0.0)


def refinement_pass(scorer, order, forward, max_walk):
    """One pass over all positions. Returns the new order, the number of moves, of adjacent swaps, and the change of score."""
    order, K = list(order), len(order)
    moves = swaps = 0
    gain = 0.0
    scorer.reset()
    if not forward:
        for g in order[:-1]:
            scorer.add(g)
    j = 0 if forward else K - 1
    while (j < K - 1) if forward else (j > 0):
        group = order[j]
        others = order[j + 1:] if forward else order[:j][::-1]
        others = others[:max_walk]
        state = scorer.save() if (len(others) > 1 or not forward) else None
        m, change = _try_move(scorer, group, others, forward)
        if state is not None:
            scorer.restore(state)
        if m:
            del order[j]
            order.insert(j + m if forward else j - m, group)
            moves, swaps, gain = moves + 1, swaps + m, gain + change
            if not forward:                                       # Q must again hold everything before position j
                scorer.add(group)
                scorer.remove(order[j])
        elif forward:
            scorer.add(group)
            j += 1
        else:
            scorer.remove(order[j - 1])
            j -= 1
    return order, moves, swaps, gain


def refine(scorer, order, max_walk, max_passes):
    """Yields one dict per pass; pass 0 is the initial order. Stops after a pass in each direction without a move."""
    _, score = scorer.evaluate(order)
    yield {"pass": 0, "order": list(order), "moves": 0, "swaps": 0, "score": score, "score_drift": 0.0, "seconds": 0.0}
    idle = 0
    for number in range(1, max_passes + 1):
        start = time.time()
        order, moves, swaps, gain = refinement_pass(scorer, order, number % 2 == 1, max_walk)
        seconds = time.time() - start
        _, fresh = scorer.evaluate(order)                         # check: the sum of the pairwise changes is the total change
        yield {"pass": number, "order": list(order), "moves": moves, "swaps": swaps, "score": fresh,
               "score_drift": abs(fresh - (score + gain)), "seconds": seconds}
        score = fresh
        idle = idle + 1 if moves == 0 else 0
        if idle == 2:
            return


def refine_order(scorer, order, budgets):
    """
    Steps of one refinement run at several budgets: {budget: {"order", "passes", "moves", "swaps", "seconds", "converged"}}.
    Passes are deterministic, so stopping a long run early gives exactly the result of a smaller budget.
    """
    found, passes, moves, swaps, seconds = {}, 0, 0, 0, 0.0
    for step in refine(scorer, order, None, max(budgets)):
        order, passes = step["order"], step["pass"]
        moves, swaps, seconds = moves + step["moves"], swaps + step["swaps"], seconds + step["seconds"]
        state = {"order": order, "passes": passes, "moves": moves, "swaps": swaps, "seconds": seconds, "converged": False}
        if passes in budgets:
            found[passes] = state
    for budget in budgets:                                        # stopped early: no pass can improve the order any more
        if budget not in found:
            found[budget] = {**state, "converged": True}
    return found


# ---------------------------------------------------------------- screening

def precision_pvalues(S, n, groups):
    """Symmetric K x K matrix of p-values; diagonal 0."""
    d, K = len(S), len(groups)
    if n <= d:
        raise ValueError(f"precision screening needs n > d: n = {n}, d = {d}")
    P = np.linalg.inv(S)
    P = (P + P.T) / 2
    size = np.array([len(groups[g]) for g in range(K)])
    single, multi = np.flatnonzero(size == 1), np.flatnonzero(size > 1)
    v = np.array([groups[g][0] for g in single], dtype=int)
    p = np.ones((K, K))

    def pvalue(explained_share, s, dof):                          # explained_share: R^2 of the block, partial on the rest
        x = np.clip(explained_share, 0.0, 1.0 - 1e-15)
        return f_distribution.sf(x / (1.0 - x) * dof / s, s, dof)

    diagonal = np.diagonal(P)[v]
    if len(single):
        p[np.ix_(single, single)] = pvalue(P[np.ix_(v, v)] ** 2 / np.outer(diagonal, diagonal), 1, n - d)
    for i in multi:
        a = groups[i]
        Pa = P[np.ix_(a, a)]
        if len(single):                                           # single target, block i
            cross = P[np.ix_(a, v)]
            p[i, single] = p[single, i] = pvalue(
                np.sum(cross * np.linalg.solve(Pa, cross), axis=0) / diagonal, len(a), n - d)
        for k in multi[multi > i]:
            t, b = (k, i) if size[k] <= size[i] else (i, k)       # target, block
            T, R = groups[t], groups[b]
            C = np.linalg.inv(P[np.ix_(T, T)])                    # residual covariance of T given everything else
            cross = P[np.ix_(R, T)]
            beta = -cross @ C
            W = P[np.ix_(R, R)] - cross @ C @ cross.T             # inverse of S without T, block of R
            dof = n - 1 - (d - len(T))
            F = np.sum(beta * np.linalg.solve(W, beta), axis=0) / np.diagonal(C) / len(R) * dof
            p[i, k] = p[k, i] = min(1.0, len(T) * f_distribution.sf(F, len(R), dof).min())
    np.fill_diagonal(p, 0.0)
    return p
