"""
Steps 1 and 2 of empirical_DEFT.py: marginal Fisher-z tests for all pairs at once, then signature groups in tau order.

Same statistic and rule as DEFT's pairwise loop (find_groundtruth_connectivity with a Fisher-z test):
    p = 2 * (1 - Phi(sqrt(n - 3) * |atanh(r)|)),  dependent iff p <= alpha.
Decisions can differ only where p equals alpha up to rounding; every check gave the same decisions, groups and order
(docs/extensions_report.md). The correlation matrix S is computed once and is also the only input of utils/group_discovery.py.
"""
import numpy as np
from scipy.stats import norm


def correlation(X):
    Y = X - X.mean(axis=0)
    Y = Y / np.sqrt((Y ** 2).sum(axis=0))
    S = Y.T @ Y
    S = (S + S.T) / 2
    np.fill_diagonal(S, 1.0)
    return S


def marginal_pvalues(S, n):
    """d x d matrix of Fisher-z p-values; the diagonal is 0, because every variable is in its own Phi."""
    limit = 1.0 - np.finfo(float).eps
    p = 2.0 * norm.sf(np.sqrt(n - 3) * np.abs(np.arctanh(np.clip(S, -limit, limit))))
    np.fill_diagonal(p, 0.0)
    return p


def signature_groups(dep):
    """Groups of identical rows of the dependence matrix, in DEFT's order: by tau, then by first appearance."""
    members = {}
    for v in range(len(dep)):
        members.setdefault(dep[v].tobytes(), []).append(v)
    members = sorted(members.values(), key=lambda vs: int(dep[vs[0]].sum()))  # stable
    groups = dict(enumerate(members))
    return groups, {g: int(dep[vs[0]].sum()) for g, vs in groups.items()}
