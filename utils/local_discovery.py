"""
Steps 5 and 6 of empirical_DEFT.py: learn a graph on each group plus its parent groups, then merge the graphs.
    LocalSolver            runs a solver on a set of columns, caches the result and handles timeouts and crashes;
                           varsort and pc, configured as in proposal.py
    GaussianLocalSolver    adds r2sort
    BaselineLocalSolver    score, icalingam, grandag, golem, configured as in proposal.py; golem_1000, GOLEM with other settings
    merge_adj_mtx          DEFT's merge rule, copied unchanged from proposal.py
"""
import contextlib
import io
import os
import signal
import sys
import time
import traceback

import numpy as np

os.environ.setdefault("CASTLE_BACKEND", "pytorch")         # read when gcastle is imported

GAUSSIAN_SOLVERS = ["varsort", "r2sort", "pc"]
BASELINE_SOLVERS = ["score", "icalingam", "grandag", "golem", "golem_1000"]
GOLEM_SETTINGS = {"golem": {"num_iter": 500, "checkpoint_iter": 499, "learning_rate": 0.1},            # as in proposal.py
                  "golem_1000": {"num_iter": 1000, "checkpoint_iter": 1000, "learning_rate": 0.005}}
SOLVERS = GAUSSIAN_SOLVERS + BASELINE_SOLVERS


# ---------------------------------------------------------------- solvers

class SolverTimeout(BaseException):  # not an Exception, so the solver cannot swallow it
    pass


class LocalSolver:
    """The local solver exactly as configured in proposal.py, cached by the set of columns."""

    def __init__(self, X, name, timeout):
        self.X, self.timeout, self.cache = X, timeout, {}
        if name == "varsort":
            from CausalDisco.baselines import var_sort_regress
            self.learn = var_sort_regress
        else:
            from castle.algorithms import PC

            def pc(data):
                model = PC(variant='stable', alpha=0.3, ci_test='fisherz')
                model.learn(data=data)
                return model.causal_matrix
            self.learn = pc

    def solve(self, cols):
        if cols not in self.cache:
            def on_alarm(signum, frame):
                raise SolverTimeout()
            start, failed = time.time(), False
            signal.signal(signal.SIGALRM, on_alarm)
            signal.alarm(self.timeout)
            try:
                adj = (np.asarray(self.learn(self.X[:, list(cols)])) != 0).astype(int)
            except SolverTimeout:
                print(f"    local solver: timeout after {self.timeout}s on {len(cols)} columns (counted as empty)")
                adj, failed = np.zeros((len(cols), len(cols)), dtype=int), True
            except Exception:
                print(f"    local solver: failed on {len(cols)} columns (counted as empty)")
                traceback.print_exc(file=sys.stdout)
                adj, failed = np.zeros((len(cols), len(cols)), dtype=int), True
            finally:
                signal.alarm(0)
            self.cache[cols] = (adj, time.time() - start, failed)
        return self.cache[cols]


class GaussianLocalSolver(LocalSolver):
    """DEFT's Varsort and PC, plus R2-sort (same regression, but ordered by R^2, which does not depend on the scale)."""

    def __init__(self, X, name, timeout=0):
        assert name in GAUSSIAN_SOLVERS
        super().__init__(X, "pc" if name == "pc" else "varsort", timeout)
        if name == "r2sort":
            from CausalDisco.baselines import r2_sort_regress
            self.learn = r2_sort_regress


class BaselineLocalSolver(LocalSolver):
    """The other algorithms of baseline.py as local solvers, configured as in proposal.py. Libraries are loaded here."""

    def __init__(self, X, name, timeout=0):
        self.X, self.timeout, self.cache, self.device = X, timeout, {}, "cpu"
        os.environ.setdefault("TQDM_DISABLE", "1")             # no progress bar per subproblem
        self.golem_settings = GOLEM_SETTINGS.get(name)
        self.learn = self.golem if self.golem_settings else getattr(self, name)
        if name == "score":
            from SCORE.src.modules.algorithms.cd import SCORE
            self.algorithm = SCORE
        else:
            import castle.algorithms
            self.algorithm = getattr(castle.algorithms, {"icalingam": "ICALiNGAM", "grandag": "GraNDAG"}.get(name, "GOLEM"))
        if name == "icalingam":
            np.random.seed(0)                                  # random start; GraNDAG and GOLEM fix their own seeds
        if name == "grandag" or self.golem_settings:
            import torch
            self.device = "gpu" if torch.cuda.is_available() else "cpu"

    def score(self, data):
        with contextlib.redirect_stdout(io.StringIO()):        # SCORE prints a time for every subproblem
            adj = self.algorithm(data, kwargs={"d": data.shape[1], "eta_G": 0.01, "eta_H": 0.01, "cam_cutoff": 0.01,
                                               "pruning": "DAS", "threshold": 0.01, "pns": 10}).inference()
        return adj > 0

    def fit(self, model, data):
        model.learn(data)
        return model.causal_matrix

    def icalingam(self, data):
        return self.fit(self.algorithm(thresh=0.3), data)

    def grandag(self, data):
        return self.fit(self.algorithm(input_dim=data.shape[1], iterations=1000, lr=0.01, device_type=self.device), data)

    def golem(self, data):
        return self.fit(self.algorithm(graph_thres=0.3, device_type=self.device, **self.golem_settings), data)


# ---------------------------------------------------------------- local learning and merging

def merge_adj_mtx(final_graph, partial_adj, child_nodes, group_markov_blanket):
    copy_final_graph = final_graph.copy()
            
    for i, src in enumerate(group_markov_blanket):
        for j, tgt in enumerate(group_markov_blanket):
            if src in child_nodes and tgt in child_nodes:
                copy_final_graph[src, tgt] = partial_adj[i, j]
            elif src not in child_nodes and tgt in child_nodes:
                if partial_adj[i, j]!=0 or partial_adj[j, i]!= 0 :
                    copy_final_graph[src, tgt] = 1 
                    copy_final_graph[tgt, src] = 0 
    return copy_final_graph


def learn_and_merge(groups, parents, solver, d):
    """One subproblem per group, merged with DEFT's merge_adj_mtx (parent group -> group enforced)."""
    final = np.zeros((d, d))
    sizes, seconds, failures, undirected_pairs = [], 0.0, 0, {}
    for g, members in groups.items():
        cols = tuple(sorted(members + [v for p in parents[g] for v in groups[p]]))
        sizes.append(len(cols))
        if len(cols) == 1:
            continue
        adj, sec, failed = solver.solve(cols)
        seconds, failures = seconds + sec, failures + failed

        # parent groups that are also children of g (mode truth only): no direction to enforce
        free = {v for p in parents[g] if g in parents[p] for v in groups[p]}
        keep = [i for i, v in enumerate(cols) if v not in free]
        final = merge_adj_mtx(final, adj[np.ix_(keep, keep)], members, [cols[i] for i in keep])
        pos = {v: i for i, v in enumerate(cols)}
        for u in free:
            for v in members:
                a, b = min(u, v), max(u, v)
                undirected_pairs.setdefault((a, b), []).append((adj[pos[a], pos[b]] != 0, adj[pos[b], pos[a]] != 0))

    for (a, b), found in undirected_pairs.items():
        if all(f or r for f, r in found):  # both subproblems keep the adjacency
            fwd, bwd = all(f for f, _ in found), all(r for _, r in found)
            if not fwd and not bwd:  # they disagree on the direction
                fwd = bwd = True
            final[a, b], final[b, a] = int(fwd), int(bwd)
    return final, np.array(sizes), seconds, failures


def local_discovery(groups, order, links, solver, d):
    """
    Steps 4 and 5. groups: {name: members}; order: list of names; links: {name: names of parent groups}.
    Returns the graph, the groups and parents renumbered by position, the subproblem sizes, seconds and solver failures.
    """
    position = {g: i for i, g in enumerate(order)}
    ordered = {i: list(groups[g]) for i, g in enumerate(order)}
    parents = {position[k]: sorted(position[p] for p in ps) for k, ps in links.items()}
    assert all(p < k for k, ps in parents.items() for p in ps)
    graph, sizes, seconds, failures = learn_and_merge(ordered, parents, solver, d)
    return graph, ordered, parents, sizes, seconds, failures
