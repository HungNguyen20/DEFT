"""
Varsort, ICALiNGAM, GOLEM and GraN-DAG for the subproblems of HCD, CPA, CAPA and SADA (--solver in their files): the solvers of empirical_DEFT.py
with the same settings, from utils/local_discovery.py.

GraN-DAG runs 1,000 iterations at learning rate 0.01, as inside DEFT in the paper. GOLEM has three settings:
    golem_1000    1,000 iterations, learning rate 0.005: the one to use inside every framework, practical DEFT included
    golem         500 iterations, learning rate 0.1: inside DEFT in Table 4 of the DEFT paper. Diverges on many subproblems of 200 or
                  more variables, which CPA and CAPA leave
    golem_long    10,000 iterations, learning rate 0.005: GOLEM alone in Table 4
"""
import numpy as np

from utils.local_discovery import BASELINE_SOLVERS, GOLEM_SETTINGS, BaselineLocalSolver, GaussianLocalSolver

SOLVER_NAMES = {"pc": "PC", "varsort": "Varsort", "icalingam": "ICALiNGAM", "golem": "GOLEM", "golem_1000": "GOLEM-1000",
                "golem_long": "GOLEM-long", "grandag": "GraNDAG"}
GOLEM_SETTINGS = {**GOLEM_SETTINGS,
                  "golem_long": {"num_iter": 10000, "checkpoint_iter": 5000, "learning_rate": 0.005}}


def golem_solver(algorithm, settings):
    """gcastle's GOLEM on the CPU. It sets its own seed. A diverged run is an error; gcastle would return a meaningless graph."""
    def solve(data):
        model = algorithm(graph_thres=0.3, device_type="cpu", **settings)
        model.learn(data)
        if not np.isfinite(np.asarray(model.weight_causal_matrix, dtype=float)).all():
            raise FloatingPointError(f"GOLEM diverged on {data.shape[1]} variables")
        return model.causal_matrix
    return solve


def subset_solver(X, name):
    """
    None for pc, which every framework has in its own file. Otherwise a function from the data of a subproblem to a matrix with
    [i, j] != 0 for i -> j. ICALiNGAM starts at random: every call of subset_solver sets numpy's seed to 0, as empirical_DEFT.py does.
    """
    if name == "pc":
        return None
    if name in GOLEM_SETTINGS:
        solve = golem_solver(BaselineLocalSolver(X, "golem").algorithm, GOLEM_SETTINGS[name])
    else:
        solve = (BaselineLocalSolver if name in BASELINE_SOLVERS else GaussianLocalSolver)(X, name).learn

    def learn(data):
        if data.shape[1] < 2:                   # nothing to learn; gcastle's ICALiNGAM crashes on a single variable
            return np.zeros((data.shape[1],) * 2, dtype=int)
        return (np.asarray(solve(data)) != 0).astype(int)
    return learn
