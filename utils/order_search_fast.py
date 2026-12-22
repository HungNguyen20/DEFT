"""
A faster implementation of the order search of utils/order_insertion.py with walks="start". Same moves, hence the same order and graph.
Used with --insertion_tables reuse. Compared with the earlier implementation by legacy/scripts/check_order_search.py (every table entry, every walk)
and legacy/scripts/speed_order_search.sh (final graphs).

What is faster
    1  TABLES. Groups with several variables are computed together with matrix operations; they went one by one through a Python loop.
       Large matrices are processed in pieces that fit the processor's cache.
    2  REUSE. Row m of the tables depends only on the set of groups in front of position m and, for one part, on the group at m. After a
       round this changes only inside the stretches that were rearranged. All other rows are kept.
    3  WALKS. How far a group can walk is found with a left-looking Cholesky recursion on the residual covariances of the groups it
       passes, instead of updating the full d x d matrix after every step. The matrix is only updated when the walk may improve the score.

NOTATION for one prefix Q (A is the swept matrix of OrderScorer: residual covariances outside Q, -inverse(S_QQ) inside, coefficients between)
    sigma = +1 for a group g outside Q, -1 inside;  sigma A[g, g] = M M'  (Cholesky)
    V = whitened A[h, g] for a group h in Q:  inverse(M_h) A[h, g] inverse(M_g)'
    N = V'V,  z = inverse(M_g) A[g, t],  b = inverse(M_h) A[h, t],  p = V'b
Let g join Q (sigma = 1) or leave it (sigma = -1). For the target variable t and the predecessor group h then
    explained = b'b + sigma (z'z - (p + z)' inverse(I + sigma N) (p + z)),   residual = A[t, t] - sigma z'z
and for the variable t of a group g in Q, given Q without g, with m = column t of inverse(M_g)
    explained / residual = m' inverse(I - N) m / m'm - 1.
Checked against direct regressions; h links to a target group iff explained / residual reaches the cut for one of its variables.
"""
import time

import numpy as np
from scipy.linalg.blas import dgemm

from utils.group_discovery import TOLERANCE, OrderScorer

PIECE = 64          # rows of a large matrix handled at a time (at most 255, the counts of a piece are 8-bit)
BLOCK = 64          # groups that join or leave Q in one matrix update


def sweep_groups(scorer, groups, sign):
    """Adds (sign 1) or removes (sign -1) several groups. Same state as scorer.add or scorer.remove for each, up to rounding."""
    for start in range(0, len(groups), BLOCK):
        part = groups[start:start + BLOCK]
        if len(part) == 1:
            (scorer.add if sign > 0 else scorer.remove)(part[0])
            continue
        v = np.concatenate([np.arange(scorer.columns[g].start, scorer.columns[g].stop) for g in part])
        A = scorer.A
        C = np.asfortranarray(A[:, v])
        inverse = np.linalg.inv(C[v])
        update = np.asfortranarray(C @ inverse)
        A = dgemm(-1.0, update, C, beta=1.0, c=A, trans_b=1, overwrite_c=1)
        update *= sign
        A[:, v] = update
        A[v, :] = update.T
        A[np.ix_(v, v)] = -inverse
        scorer.A = A
        scorer.inside[part] = sign > 0
        scorer.q += sign * int(scorer.size[part].sum())


# ---------------------------------------------------------------- walks

class Walker:
    """refine_order of utils/group_discovery.py for a fixed number of passes, with the same moves."""

    def __init__(self, scorer):
        self.scorer = scorer
        self.factor = np.empty(scorer.S.shape, order="F")

    def _linked(self, E, X, G, group, other, predecessors):
        """scorer.linked(group, other) from their residual covariances: E of other, G of group, X between them (other x group)."""
        s = self.scorer
        if len(E) == 1 and len(G) == 1:
            square = X[0, 0] ** 2
            return square / (E[0, 0] * G[0, 0] - square) >= s.cut(1, predecessors + 1)[other]

        def statistic(P, C, T):                                   # predecessor P, target T
            explained = C.T @ np.linalg.solve(P, C)
            return np.max(np.diagonal(explained) / np.diagonal(T - explained))

        return (statistic(E, X, G) >= s.cut(len(G), predecessors + len(E))[other]
                or statistic(G, X.T, E) >= s.cut(len(E), predecessors + len(G))[group])

    def first_linked(self, group, others, forward):
        """Index of the first group in others that group is linked to when it gets there, or None. Leaves the scorer unchanged."""
        s, F, sign = self.scorer, self.factor, 1.0 if forward else -1.0
        A, own = s.A, s.columns[group]
        rows = np.concatenate([np.arange(s.columns[o].start, s.columns[o].stop) for o in others] + [np.arange(own.start, own.stop)])
        G, q, i, k, width = A[own, own].copy(), s.q, 0, 0, own.stop - own.start
        for m, other in enumerate(others):
            at = s.columns[other]
            n = at.stop - at.start
            # columns of other after the groups before it have joined (forward) or left Q; rows from other on, group last
            C = A[:, at][rows[i:]]
            if k:
                C -= sign * (F[i:len(rows), :k] @ F[i:i + n, :k].T)
            E, X = C[:n], C[-width:]
            if n == 1:
                inverse = np.array([[1.0 / E[0, 0]]])
                root = np.array([[1.0 / np.sqrt(abs(E[0, 0]))]])
            else:
                inverse = np.linalg.inv(E)
                root = np.linalg.inv(np.linalg.cholesky(sign * E)).T
            after = G - X @ inverse @ X.T
            if forward:
                found = self._linked(E, X.T, G, group, other, q)
                q += n
            else:
                q -= n
                found = self._linked(-inverse, -inverse @ X.T, after, group, other, q)
            if found:
                return m
            F[i:len(rows), k:k + n] = C @ root
            G, i, k = after, i + n, k + n
        return None

    def try_move(self, group, others, forward):
        """_try_move of utils/group_discovery.py. Leaves the scorer unchanged."""
        s = self.scorer

        def place(first, last):                                   # steps first to last - 1 of the walk
            sweep_groups(s, others[max(first - 1, 0):last - 1] if forward else others[first:last], 1 if forward else -1)

        def change(m):
            return s.pair_change(group, others[m]) if forward else s.pair_change(others[m], group)

        m = 0
        if len(others) > 1:
            m = self.first_linked(group, others, forward)
            if m is None:
                return 0, 0.0
        if forward and m == 0:                                    # already adjacent
            total = change(0)
            return (1, total) if total < -TOLERANCE else (0, 0.0)
        state = s.save()
        place(0, m + 1)
        total = change(m)
        s.restore(state)
        if m > 0 and total < -TOLERANCE:                          # promising: add up the exact change of the whole move
            state, total = s.save(), 0.0
            for step in range(m + 1):
                place(step, step + 1)
                total += change(step)
            s.restore(state)
        return (m + 1, total) if total < -TOLERANCE else (0, 0.0)

    def one_pass(self, order, forward):
        """refinement_pass of utils/group_discovery.py."""
        s, order, K = self.scorer, list(order), len(order)
        moves = swaps = 0
        s.reset()
        if not forward:
            sweep_groups(s, order[:-1], 1)
        j = 0 if forward else K - 1
        while (j < K - 1) if forward else (j > 0):
            group = order[j]
            m, _ = self.try_move(group, order[j + 1:] if forward else order[:j][::-1], forward)
            if m:
                del order[j]
                order.insert(j + m if forward else j - m, group)
                moves, swaps = moves + 1, swaps + m
                if not forward:                                   # Q must again hold everything before position j
                    s.add(group)
                    s.remove(order[j])
            elif forward:
                s.add(group)
                j += 1
            else:
                s.remove(order[j - 1])
                j -= 1
        return order, moves, swaps

    def run(self, order, passes):
        """Returns the order and the number of passes, moves and swaps. Stops after a pass in each direction without a move."""
        done = moves = swaps = idle = 0
        while done < passes and idle < 2:
            order, new_moves, new_swaps = self.one_pass(order, done % 2 == 0)
            done, moves, swaps = done + 1, moves + new_moves, swaps + new_swaps
            idle = idle + 1 if new_moves == 0 else 0
        return list(order), done, moves, swaps


# ---------------------------------------------------------------- tables

def quadratic(F, right):
    """y' inverse(F) y for every y in right. F: lower triangle of symmetric s x s matrices, entries are arrays over many pairs."""
    size, right, total = len(F), [list(y) for y in right], [0.0] * len(right)
    for k in range(size):
        pivot = F[k][k]
        for i, y in enumerate(right):
            total[i] = total[i] + y[k] * y[k] / pivot
        for r in range(k + 1, size):
            factor = F[r][k] / pivot
            for y in right:
                y[r] = y[r] - factor * y[k]
            for c in range(k + 1, r + 1):
                F[r][c] = F[r][c] - factor * F[c][k]
    return total


class Tables:
    """
    For every position m of an order, with Q = order[:m] and x = order[m], and every group g (columns: names of the groups):
        marginal[m, g]       L(g | Q) if g is outside Q, L(g | Q - g) if it is in Q                      m = 0..K
        conditional[m, g]    L(x | Q + g) if g is outside Q, L(x | Q - g) if it is in Q; 0 for g = x     m = 0..K-1
    The scorer's groups must be sorted by size.
    """

    def __init__(self, scorer):
        assert np.all(np.diff(scorer.size) >= 0)
        self.scorer, K, d = scorer, scorer.K, len(scorer.S)
        self.classes = []                                         # (first group, number of groups, size, first column)
        for size in np.unique(scorer.size):
            ids = np.flatnonzero(scorer.size == size)
            self.classes.append((int(ids[0]), len(ids), int(size), scorer.columns[ids[0]].start))
        self.singles = len(scorer.single)
        self.marginal, self.conditional = np.zeros((K + 1, K), dtype=np.int64), np.zeros((K, K), dtype=np.int64)
        self.order = None
        self.rows = np.empty((PIECE, d))
        self.work = [np.empty((PIECE, self.singles)) for _ in range(3)]
        self.hits = [np.empty((PIECE, self.singles), dtype=bool) for _ in range(2)]

    # ------------------------------------------------ one prefix

    def counts(self, want_marginal, x):
        """The rows marginal and conditional for the scorer's Q; None where not wanted (x is None: no conditional)."""
        s, n1 = self.scorer, self.singles
        A = s.A.T                                                 # symmetric; this view has contiguous rows
        marginal = np.zeros(s.K, dtype=np.int64) if want_marginal else None
        conditional = np.zeros(s.K, dtype=np.int64) if x is not None else None
        targets = [] if x is None else list(range(s.columns[x].start, s.columns[x].stop))
        columns = [A[t].copy() for t in targets]
        width = len(targets)

        # what every group g needs, by size
        classes = []
        for first, number, size, start in self.classes:
            c = {"ids": slice(first, first + number), "first": first, "size": size, "columns": slice(start, start + number * size)}
            c["inside"] = s.inside[c["ids"]]
            c["sigma"] = np.where(c["inside"], -1.0, 1.0)
            if size == 1:
                c["diagonal"] = np.diagonal(A)[c["columns"]].copy()[:, None]
                c["root"] = (1.0 / np.sqrt(np.abs(c["diagonal"])))[:, :, None]
            else:
                v = start + np.arange(number * size).reshape(number, size)
                own = A[v[:, :, None], v[:, None, :]]
                c["diagonal"] = np.diagonal(own, axis1=1, axis2=2)
                c["root"] = np.linalg.inv(np.linalg.cholesky(c["sigma"][:, None, None] * own))
            root = c["root"]
            c["mm"] = np.sum(root ** 2, axis=1)                   # m'm for every variable of g
            c["cut_out"], c["cut_in"] = s.cut(size, s.q), s.cut(size, max(s.q - size, 0))
            if targets:
                c["given_out"], c["given_in"] = s.cut(width, s.q + size), s.cut(width, max(s.q - size, 0))
            c["z"], c["zz"], c["rss"] = [], [], []
            for t, column in zip(targets, columns):
                part = column[c["columns"]].reshape(number, size)
                z = [sum(root[:, r, k] * part[:, k] for k in range(r + 1)) for r in range(size)]
                zz = sum(value * value for value in z)
                c["z"].append(z)
                c["zz"].append(zz)
                c["rss"].append(column[t] - c["sigma"] * zz)
            if targets:                                           # g itself, when it joins
                itself = np.zeros(number, dtype=bool)
                for zz, rss in zip(c["zz"], c["rss"]):
                    itself |= zz >= c["given_out"][first] * rss
                conditional[c["ids"]] += itself & ~c["inside"]
            classes.append(c)

        # predecessors h with one variable
        inside = np.flatnonzero(s.inside[:n1])
        if len(inside):
            one = classes[0]
            scale = one["root"][:, 0, 0]
            self._singles_on_singles(A, inside, one, scale, columns, marginal, conditional)
            for c in classes[1:]:
                self._singles_on_blocks(A, inside, c, scale, columns, marginal, conditional)

        # predecessors h with several variables
        if s.inside[n1:].any():
            self._blocks_on_all(A, classes, targets, marginal, conditional)
        if x is not None:
            conditional[x] = 0
        return marginal, conditional

    def _singles_on_singles(self, A, inside, c, scale, columns, marginal, conditional):
        n1, sigma = self.singles, c["sigma"]
        cut_out, cut_in = c["cut_out"][0], c["cut_in"][0]
        least = np.where(c["inside"], cut_in / (1.0 + cut_in), cut_out)      # N / (1 - N) >= cut inside Q, N >= cut outside
        given = []
        if columns:
            cut = np.where(c["inside"], c["given_in"][0], c["given_out"][0])
            for column, z, rss in zip(columns, c["z"], c["rss"]):
                bound = cut * rss
                given.append((column[inside] * scale[inside], sigma * z[0], bound, sigma * bound))
        for start in range(0, len(inside), PIECE):
            rows = inside[start:start + PIECE]
            k = len(rows)
            at = np.arange(k)
            R = np.take(A, rows, axis=0, out=self.rows[:k], mode="clip")[:, :n1]
            N, T, W = (work[:k] for work in self.work)
            hit, any_hit = (hits[:k] for hits in self.hits)
            np.multiply(R, scale, out=R)
            np.multiply(R, scale[rows][:, None], out=R)
            np.multiply(R, R, out=N)
            if marginal is not None:
                np.greater_equal(N, least, out=hit)
                hit[at, rows] = False                             # g is not its own predecessor
                marginal[:n1] += np.add.reduce(hit.view(np.uint8), axis=0, dtype=np.uint8)
            for i, (b, step, bound, slope) in enumerate(given):   # (b - step R)^2 >= bound (1 + sigma N)
                np.multiply(R, step, out=T)
                np.subtract(b[start:start + PIECE, None], T, out=T)
                np.multiply(T, T, out=T)
                np.multiply(N, slope, out=W)
                np.subtract(T, W, out=T)
                np.greater_equal(T, bound, out=hit)
                if i == 0:
                    any_hit[...] = hit
                else:
                    np.logical_or(any_hit, hit, out=any_hit)
            if given:
                any_hit[at, rows] = False
                conditional[:n1] += np.add.reduce(any_hit.view(np.uint8), axis=0, dtype=np.uint8)

    @staticmethod
    def _whiten(U, root):
        """U: rows x groups x size. List over r of the rows x groups arrays V[:, :, r]."""
        size = U.shape[2]
        return [sum(U[:, :, k] * root[:, r, k] for k in range(r + 1)) for r in range(size)]

    def _singles_on_blocks(self, A, inside, c, scale, columns, marginal, conditional):
        size, sigma, root = c["size"], c["sigma"], c["root"]
        U = (A[:, c["columns"]][inside] * scale[inside][:, None]).reshape(len(inside), -1, size)
        V = self._whiten(U, root)
        D = 1.0 + sigma * sum(value * value for value in V)
        if marginal is not None:
            joined = np.any(U * U >= c["cut_out"][0] * c["diagonal"], axis=2)
            left = np.zeros(joined.shape, dtype=bool)
            for t in range(size):
                y = sum(V[r] * root[:, r, t] for r in range(t, size))
                left |= y * y >= c["cut_in"][0] * c["mm"][:, t] * D
            marginal[c["ids"]] += np.where(c["inside"], left, joined).sum(axis=0)
        if columns:
            cut = np.where(c["inside"], c["given_in"][0], c["given_out"][0])
            hit = np.zeros(D.shape, dtype=bool)
            for column, z, rss in zip(columns, c["z"], c["rss"]):
                T = (column[inside] * scale[inside])[:, None] - sum(V[r] * (sigma * z[r]) for r in range(size))
                hit |= T * T >= cut * rss * D
            conditional[c["ids"]] += hit.sum(axis=0)

    def _blocks_on_all(self, A, classes, targets, marginal, conditional):
        # rows of all these groups, whitened within each group
        parts, groups, starts, count, own = [], [], [], 0, []
        for c in classes:
            if c["size"] == 1:
                own.append(None)
                continue
            local = np.flatnonzero(c["inside"])
            n, size = len(local), c["size"]
            own.append((np.arange(len(starts), len(starts) + n), local))
            if n == 0:
                continue
            v = c["columns"].start + local[:, None] * size + np.arange(size)
            rows = np.matmul(c["root"][local], A[v])              # n x size x d
            rows[np.arange(n)[:, None, None], np.arange(size)[None, :, None], v[:, None, :]] = 0.0        # g is not its own predecessor
            parts.append(rows.reshape(n * size, -1))
            groups.extend((c["first"] + local).tolist())
            starts.extend((count + size * np.arange(n)).tolist())
            count += n * size
        R = np.concatenate(parts)
        groups, starts = np.array(groups), np.array(starts)
        b = [R[:, t] for t in targets]
        bb = [np.add.reduceat(value * value, starts)[:, None] for value in b]

        for c, mine in zip(classes, own):
            size, sigma, root, inside = c["size"], c["sigma"], c["root"], c["inside"]
            U = R[:, c["columns"]].reshape(count, -1, size)
            V = self._whiten(U, root)
            F = [[sigma * np.add.reduceat(V[r] * V[k], starts, axis=0) + float(r == k) for k in range(r + 1)] for r in range(size)]
            right = []
            if marginal is not None:
                right += [[root[:, r, t] for r in range(size)] for t in range(size)]
            for value, z in zip(b, c["z"]):
                right.append([np.add.reduceat(V[r] * value[:, None], starts, axis=0) + z[r] for r in range(size)])
            total = quadratic(F, right)
            if marginal is not None:
                joined = np.zeros((len(starts), len(inside)), dtype=bool)
                left = np.zeros_like(joined)
                cut_out, cut_in = c["cut_out"][groups][:, None], c["cut_in"][groups][:, None]
                for t in range(size):
                    joined |= np.add.reduceat(U[:, :, t] ** 2, starts, axis=0) >= cut_out * c["diagonal"][:, t]
                    left |= total[t] >= (1.0 + cut_in) * c["mm"][:, t]
                hit = np.where(inside, left, joined)
                if mine is not None:
                    hit[mine] = False
                marginal[c["ids"]] += hit.sum(axis=0)
            if targets:
                cut = np.where(inside, c["given_in"][groups][:, None], c["given_out"][groups][:, None])
                hit = np.zeros(cut.shape, dtype=bool)
                for square, zz, rss, value in zip(bb, c["zz"], c["rss"], total[-len(targets):]):
                    hit |= square + sigma * (zz - value) >= cut * rss
                if mine is not None:
                    hit[mine] = False
                conditional[c["ids"]] += hit.sum(axis=0)

    # ------------------------------------------------ all prefixes

    def update(self, order):
        """Brings the tables to this order, reusing the rows that are still valid. Returns the score of the order."""
        s, K, new = self.scorer, self.scorer.K, np.array(order)
        need_marginal, need_conditional = np.ones(K + 1, dtype=bool), np.ones(K, dtype=bool)
        if self.order is not None:
            place = np.empty(K, dtype=int)
            place[self.order] = np.arange(K)
            same = np.ones(K + 1, dtype=bool)                     # same set of groups in front of position m as before
            same[1:] = np.maximum.accumulate(place[new]) == np.arange(K)
            need_marginal, need_conditional = ~same, ~(same[:-1] & (new == self.order))
        needed = need_marginal | np.append(need_conditional, False)
        s.reset()
        waiting = []
        for m in range(np.flatnonzero(needed).max(initial=-1) + 1):
            if needed[m]:
                sweep_groups(s, waiting, 1)
                waiting = []
                x = order[m] if m < K and need_conditional[m] else None
                marginal, conditional = self.counts(bool(need_marginal[m]), x)
                if marginal is not None:
                    self.marginal[m] = marginal
                if conditional is not None:
                    self.conditional[m] = conditional
            if m < K:
                waiting.append(order[m])
        self.order = new
        return float(self.marginal[np.arange(K), new].sum())

    def swaps(self):
        """The tables back and ahead of utils/order_insertion.py for the current order."""
        K = len(self.order)
        M, C = self.marginal[:, self.order], self.conditional[:, self.order]
        own = M[np.arange(K), np.arange(K)][:, None]
        step = M[1:] - M[:-1]
        return np.triu(C - own - step, 1).astype(float), np.tril(C - own + step, -1).T.astype(float)


# ---------------------------------------------------------------- search

def sorted_scorer(scorer):
    """The same tests with the groups renamed by size. Returns the scorer and names: new group i is the old group names[i]."""
    assert scorer.objective == "edges" and scorer.allowed is None and not scorer.population
    names = np.argsort(scorer.size, kind="stable")
    groups = {i: list(range(scorer.columns[g].start, scorer.columns[g].stop)) for i, g in enumerate(names)}
    return OrderScorer(scorer.S, scorer.n, groups, scorer.alpha), names


def search(scorer, order, max_rounds, start_passes=2):
    """refine_with_insertions(scorer, order, max_rounds, "start", start_passes): same result dict, plus the seconds of the walks."""
    from utils.order_insertion import best_moves

    begin = start = time.time()
    inner, names = sorted_scorer(scorer)
    renamed = np.empty(len(names), dtype=int)
    renamed[names] = np.arange(len(names))
    order, passes, walk_moves, walk_swaps = Walker(inner).run([int(renamed[g]) for g in order], start_passes)
    history, rounds, insertions, insertion_swaps, drift, converged = [], 0, 0, 0, 0.0, False
    walk_seconds = time.time() - start

    def note(step, score):
        nonlocal start
        history.append([step, float(score), round(time.time() - start, 2)])
        print(f"order search: {step}, score {score:g}, {history[-1][2]} s", flush=True)
        start = time.time()

    tables = Tables(inner)
    score = tables.update(order)
    note(f"walks, {passes} passes, and first tables", score)
    while rounds < max_rounds:
        candidate, moves, swaps, gain = best_moves(order, *tables.swaps())
        rounds += 1
        if moves == 0:
            converged = True
            note("round without an improving move", score)
            break
        fresh = tables.update(candidate)                          # the score of the new order comes with its tables
        drift = max(drift, abs(fresh - (score + gain)))
        if fresh >= score - TOLERANCE:                            # only possible through rounding in tests at the threshold
            note("round rejected", score)
            break
        order, score, insertions, insertion_swaps = candidate, fresh, insertions + moves, insertion_swaps + swaps
        note(f"round {rounds}, {moves} moves", score)
    return {"order": [int(names[g]) for g in order], "passes": passes, "moves": walk_moves, "swaps": walk_swaps,
            "seconds": time.time() - begin, "converged": converged,
            "search": {"walks": "start", "tables": "reuse", "rounds": rounds, "insertions": insertions, "insertion_swaps": insertion_swaps,
                       "converged": converged, "score_drift": float(drift), "seconds_walks": round(walk_seconds, 2), "history": history}}
