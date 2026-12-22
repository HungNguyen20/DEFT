"""
STATUS: FINAL EMPIRICAL DEFT (2026-12-19), for finite samples of linear Gaussian data.
For the oracle regime use the original implementation, proposal.py.

PIPELINE
    1  marginal Fisher-z tests for all pairs, vectorized; alpha_marginal
    2  groups, ordered by characteristic number tau = number of variables they depend on
           signature    variables with identical dependence signatures (standard DEFT)
           singleton    one variable per group (alternative)
    3  order search that reduces the number of group links: refine_passes passes of walks, then rounds in which a group may move to
       any position, until no move helps; insertion_rounds
    4  group discovery: an earlier group i is a parent of group k iff the block-wise F-test rejects
           R_i _||_ R_k | all other predecessors of k; alpha_group, Bonferroni over the variables of R_k
    5  DEFT's local discovery on each group plus its parent groups; solver
    6  DEFT's aggregation (merge_adj_mtx): links between groups are directed parent group -> group

Strict signature containment is not used anywhere.
Code: steps 1-2 in utils/grouping.py, 3-4 in utils/group_discovery.py and utils/order_insertion.py, 5-6 in utils/local_discovery.py
(utils/prior_pc.py with --solver pc).

TWO VERSIONS (--version), each available with both groupings
    walk        2 refinement passes, then the rounds, no screening (default)
    screening   no refinement and no rounds; links must also pass a precision-matrix screen at 0.05 (fast, less accurate)
--refine_passes, --insertion_rounds and --alpha_screen override the preset.
The rounds are the default since 2026-12-21. --insertion_rounds 0 gives the walk version as it was before, which the validation reports
and all earlier results used.

LOCAL SOLVERS (--solver, upper or lower case)
    varsort, r2sort                     covered by the validation reports
    pc                                  see PC below
    score, icalingam, grandag, golem    the other algorithms of baseline.py, with the settings that proposal.py uses for them
                                        inside DEFT; not validated in this pipeline yet
    golem_1000                          GOLEM with 1,000 iterations and learning rate 0.005 (golem: 500 and 0.1)
score needs R, memory of several times samples^2 x subproblem size x 8 bytes (so about 1,000 samples, not 10,000), and only one
score run at a time per folder, because SCORE writes ./results.csv. grandag, golem and golem_1000 use the GPU if there is one; set
CUDA_VISIBLE_DEVICES="" to force the CPU. A subproblem on which the solver crashes counts as empty: check that
statistics.solver_failures is 0.

PC (--solver pc; formerly empirical_DEFT_PC.py, 2026-12-20)
Step 5 solves the subproblems in the order of the groups. A subproblem is a group and its parent groups, which come earlier in the order,
so all pairs of parent variables are already settled. PC takes them as prior knowledge and only tests pairs with a variable of the group.
    --pc prior      the above (default)
    --pc textbook   the same PC without prior knowledge, to see what the prior knowledge changes
    --pc gcastle    gcastle's PC solving every subproblem from scratch, with faster tests: the graphs of --solver pc before 2026-12-22
--alpha_pc sets PC's significance level (0.3). Every test is computed from the correlation matrix. An exception in PC stops the program,
--solver_timeout is not used, and statistics counts PC's tests and the settled pairs instead of solver failures.

ORDER SEARCH (utils/order_insertion.py), the default since 2026-12-21
    --insertion_rounds N   after the walks, up to N rounds in which a group may move to any position (default 1000; they normally end by
                           themselves). 0: walks only, the search of all earlier results
    --insertion_walks start   --refine_passes passes of walks, then rounds only (default)
                      every   walks again after every round, until they are stuck (--refine_passes is not used); slower
    --insertion_tables fast|slow   two implementations of a round, O(d^3) and O(d^4), with the same result
                       reuse       a faster implementation of the whole search, same result (utils/order_search_fast.py);
                                   the default, except with --insertion_walks every, where it is fast

RUNTIME
runtime_seconds in result.json (also printed) is wall-clock time from the start of step 1 to the end of step 6, the same span
that proposal.py and baseline.py measure. Excluded: reading the data, standardizing, input checks, loading the solver library,
scoring, writing files. statistics.seconds splits it by step.

Validated, without the rounds, in docs/final_validation_report.md (walk, both groupings) and docs/extensions_report.md (screening, signature
groups). Screening with singleton groups has not been evaluated. legacy/scripts/verify_empirical_DEFT.sh checks this file
against those results. Needs more samples than variables.

Run from the DEFT folder:
    python empirical_DEFT.py --data_path data/ER-gauss-10000-500-1000/0/data.csv \
        --groundtruth_path data/ER-gauss-10000-500-1000/0/groundtruth.csv --out_dir runs/empirical_DEFT/example
    python empirical_DEFT.py --solver pc --data_path data/win95pts-gauss-w0.25-1-10000/0/data.csv \
        --groundtruth_path data/win95pts-gauss-w0.25-1-10000/0/groundtruth.csv --out_dir runs/empirical_DEFT/pc_example
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from utils.group_discovery import OrderScorer, precision_pvalues, refine_order
from utils.grouping import correlation, marginal_pvalues, signature_groups
from utils.local_discovery import BASELINE_SOLVERS, SOLVERS, BaselineLocalSolver, GaussianLocalSolver, local_discovery
from utils.order_insertion import TABLE_CHOICES, WALKS, refine_with_insertions

GROUPINGS = ["signature", "singleton"]
PC_VARIANTS = ["prior", "textbook", "gcastle"]                 # VARIANTS of utils/prior_pc.py, which loads gcastle when imported
VERSIONS = {"walk": {"refine_passes": 2, "insertion_rounds": 1000, "alpha_screen": None},
            "screening": {"refine_passes": 0, "insertion_rounds": 0, "alpha_screen": 0.05}}


def make_groups(dependent, grouping):
    """{0..K-1: members}, by characteristic number; ties by first appearance. dependent: d x d boolean, diagonal True."""
    if grouping == "signature":
        return signature_groups(dependent)[0]
    tau = dependent.sum(axis=1)
    return {g: [int(v)] for g, v in enumerate(np.argsort(tau, kind="stable"))}


def empirical_DEFT(X, grouping="signature", solver="varsort", alpha_marginal=1e-4, alpha_group=1e-4, refine_passes=2,
                   alpha_screen=None, solver_timeout=0, insertion_rounds=1000, insertion_tables=None, insertion_walks="start",
                   pc="prior", alpha_pc=0.3):
    """
    insertion_tables, insertion_walks: implementation of step 3 (tables: same result; None: the fastest); see utils/order_insertion.py.
    pc, alpha_pc: PC variant and significance level, only with solver "pc"; see the top of this file.
    insertion_rounds: limit for the rounds of step 3, which normally end by themselves; 0 turns them off.
    X: n x d array. solver: one of SOLVERS. alpha_screen: None disables screening.
    solver_timeout: seconds per local problem, 0 disables; a problem that times out counts as a solver failure.
    Returns a dict: graph (d x d, [i, j] = 1 means i -> j; both directions = undirected), groups and parents in the final
    order, runtime_seconds (steps 1 to 6 only, see the top of this file) and statistics.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("the data must be a samples x variables table")
    n, d = X.shape
    if n <= d + 1:
        raise ValueError(f"the F-tests need more samples than variables: n = {n}, d = {d}")
    if not np.isfinite(X).all() or (X.std(axis=0) == 0).any():
        raise ValueError("the data must be finite and no column may be constant")
    if grouping not in GROUPINGS or solver not in SOLVERS:
        raise ValueError(f"grouping must be one of {GROUPINGS} and solver one of {SOLVERS}")
    if solver == "pc" and pc not in PC_VARIANTS:
        raise ValueError(f"pc must be one of {PC_VARIANTS}")
    if refine_passes < 0 or not all(0 < a < 1 for a in (alpha_marginal, alpha_group, alpha_screen, alpha_pc) if a is not None):
        raise ValueError("refine_passes must be at least 0 and every significance level between 0 and 1")
    # loads the solver library, so before the clock starts
    if solver == "pc":
        from utils.prior_pc import local_discovery_in_order
    else:
        local_solver = (BaselineLocalSolver if solver in BASELINE_SOLVERS else GaussianLocalSolver)(X, solver, solver_timeout)
    clock = [time.perf_counter()]

    def lap():
        clock.append(time.perf_counter())
        return clock[-1] - clock[-2]

    # 1, 2: marginal tests, groups, initial order
    S = correlation(X)
    groups = make_groups(marginal_pvalues(S, n) <= alpha_marginal, grouping)
    times = {"marginal_and_grouping": lap()}

    # 3: order refinement
    initial = list(range(len(groups)))
    scorer = OrderScorer(S, n, groups, alpha_group)
    if insertion_rounds > 0:
        state = refine_with_insertions(scorer, initial, insertion_rounds, insertion_walks, refine_passes, insertion_tables)
    else:
        state = refine_order(scorer, initial, [refine_passes])[refine_passes]
    times["refinement"] = lap()

    # 4: parent groups
    allowed = None if alpha_screen is None else precision_pvalues(S, n, groups) <= alpha_screen
    links, _ = OrderScorer(S, n, groups, alpha_group, allowed=allowed).evaluate(state["order"])
    times["group_discovery"] = lap()

    # 5, 6: local discovery and aggregation; PC: in the order of the groups, each subproblem merged before the next one starts
    if solver == "pc":
        graph, ordered, parents, sizes, solver_statistics = local_discovery_in_order(
            groups, state["order"], links, S, n, alpha_pc, pc)
    else:
        graph, ordered, parents, sizes, _, failures = local_discovery(
            groups, state["order"], links, local_solver, d)
        solver_statistics = {"solver_failures": int(failures), "solver_device": getattr(local_solver, "device", "cpu")}
    times["local_and_merge"] = lap()
    times["total"] = clock[-1] - clock[0]
    return {"graph": graph, "groups": ordered, "parents": parents, "runtime_seconds": times["total"],
            "statistics": {"n": n, "d": d, "groups": len(groups), "group_links": sum(map(len, parents.values())),
                           "passes_run": state["passes"], "moves": state["moves"], "swaps": state["swaps"],
                           "subproblem_mean": float(sizes.mean()), "subproblem_max": int(sizes.max()), **solver_statistics,
                           **({"order_search": state["search"]} if insertion_rounds > 0 else {}),
                           "seconds": times}}


def scores(graph, B):
    from utils.utils import count_accuracy
    return dict(zip(["precision", "recall", "F1", "spurious", "SHD"], map(float, count_accuracy(B_true=B, B_est=graph))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Continuous data csv with a header.")
    parser.add_argument("--groundtruth_path", type=str, default=None, help="Optional adjacency csv, only used for the scores.")
    parser.add_argument("--out_dir", type=str, required=True, help="Receives graph.csv, groups.csv and result.json.")
    parser.add_argument("--version", type=str, default="walk", choices=list(VERSIONS))
    parser.add_argument("--grouping", type=str, default="signature", choices=GROUPINGS)
    parser.add_argument("--solver", type=str.lower, default="varsort", choices=SOLVERS, help="Local solver.")
    parser.add_argument("--pc", type=str, default="prior", choices=PC_VARIANTS, help="PC variant, only with --solver pc.")
    parser.add_argument("--alpha_pc", type=float, default=0.3, help="PC's tests, only with --solver pc.")
    parser.add_argument("--alpha_marginal", type=float, default=1e-4, help="Marginal Fisher-z tests.")
    parser.add_argument("--alpha_group", type=float, default=1e-4, help="Group-level F-tests.")
    parser.add_argument("--refine_passes", type=int, default=None, help="Refinement budget; default: 2 for walk, 0 for screening.")
    parser.add_argument("--insertion_rounds", type=int, default=None,
                        help="Limit for the rounds of the order search; 0: off. Default: 1000 for walk, 0 for screening.")
    parser.add_argument("--insertion_tables", type=str, default=None, choices=TABLE_CHOICES,
                        help="Implementation of the order search, same result. Default: reuse, the fastest.")
    parser.add_argument("--insertion_walks", type=str, default="start", choices=WALKS, help="See the top of this file.")
    parser.add_argument("--alpha_screen", type=float, default=None,
                        help="Precision-matrix screening; default: off for walk, 0.05 for screening.")
    parser.add_argument("--solver_timeout", type=int, default=0, help="Seconds per local problem; 0 disables. Not used with pc.")
    parser.add_argument("--standardize", action="store_true", help="Scale every variable to unit variance first.")
    options = vars(parser.parse_args())
    for name, value in VERSIONS[options["version"]].items():
        if options[name] is None:
            options[name] = value
    print("Running:", options)

    data_df = pd.read_csv(options["data_path"])
    X = data_df.to_numpy(dtype=float)
    if options["standardize"]:
        X = (X - X.mean(axis=0)) / X.std(axis=0)
    result = empirical_DEFT(X, **{k: options[k] for k in ("grouping", "solver", "alpha_marginal", "alpha_group",
                                                          "refine_passes", "alpha_screen", "solver_timeout", "insertion_rounds",
                                                          "insertion_tables", "insertion_walks", "pc", "alpha_pc")})
    report = {"options": options, "runtime_seconds": result["runtime_seconds"], "statistics": result["statistics"]}
    if options["groundtruth_path"]:
        report["scores"] = scores(result["graph"], (pd.read_csv(options["groundtruth_path"]).to_numpy() != 0).astype(int))

    os.makedirs(options["out_dir"], exist_ok=True)
    columns = list(data_df.columns)
    pd.DataFrame(result["graph"].astype(int), columns=columns).to_csv(os.path.join(options["out_dir"], "graph.csv"), index=False)
    pd.DataFrame([{"position": g, "variables": " ".join(str(columns[v]) for v in members),
                   "parent_groups": " ".join(map(str, result["parents"][g]))} for g, members in result["groups"].items()]
                 ).to_csv(os.path.join(options["out_dir"], "groups.csv"), index=False)
    with open(os.path.join(options["out_dir"], "result.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "options"}, indent=2))
