"""
The decomposition of practical DEFT alone: steps 1 to 4 of empirical_DEFT.py (marginal tests and groups, order search, parent groups),
without the local solver. Same functions, defaults and timing as empirical_DEFT(); nothing of it is changed.
Writes to --out_dir:
    groups.csv    the same file as empirical_DEFT.py: groups in the final order and their parent groups
    result.json   runtime_seconds: steps 1 to 4 (from the data matrix in memory to the parent groups; no reading, no writing);
                  statistics: seconds per step, groups, group links, order-search rounds, and subproblem_sizes, one per group: the group
                  and its parent groups, the columns that empirical_DEFT.py gives to the local solver (groups of size 1 included)
Run from the DEFT folder; see scripts/scalability.sh:
    python scripts/lib/deft_decomposition.py --data_path data/ER-gauss-5000-500-1000/0/data.csv --out_dir runs/example
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))  # DEFT root
import numpy as np
import pandas as pd

from empirical_DEFT import GROUPINGS, VERSIONS, make_groups
from utils.group_discovery import OrderScorer, precision_pvalues, refine_order
from utils.grouping import correlation, marginal_pvalues
from utils.order_insertion import TABLE_CHOICES, WALKS, refine_with_insertions


def decompose(X, grouping="signature", alpha_marginal=1e-4, alpha_group=1e-4, refine_passes=2, alpha_screen=None,
              insertion_rounds=1000, insertion_walks="start", insertion_tables=None):
    """Steps 1 to 4 of empirical_DEFT(), with its checks. Returns the groups and parents renumbered by position, as empirical_DEFT() does."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if n <= d + 1:
        raise ValueError(f"the F-tests need more samples than variables: n = {n}, d = {d}")
    if not np.isfinite(X).all() or (X.std(axis=0) == 0).any():
        raise ValueError("the data must be finite and no column may be constant")
    clock = [time.perf_counter()]

    def lap():
        clock.append(time.perf_counter())
        return clock[-1] - clock[-2]

    # 1, 2: marginal tests, groups, initial order
    S = correlation(X)
    groups = make_groups(marginal_pvalues(S, n) <= alpha_marginal, grouping)
    times = {"marginal_and_grouping": lap()}

    # 3: order search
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
    times["total"] = clock[-1] - clock[0]

    # renumbering by position, as in utils/local_discovery.py
    position = {g: i for i, g in enumerate(state["order"])}
    ordered = {i: list(groups[g]) for i, g in enumerate(state["order"])}
    parents = {position[k]: sorted(position[p] for p in ps) for k, ps in links.items()}
    sizes = [len(members) + sum(len(ordered[p]) for p in parents[g]) for g, members in ordered.items()]
    return {"groups": ordered, "parents": parents, "runtime_seconds": times["total"],
            "statistics": {"n": n, "d": d, "groups": len(groups), "group_links": sum(map(len, parents.values())),
                           "passes_run": state["passes"], "moves": state["moves"], "swaps": state["swaps"],
                           **({"order_search": state["search"]} if insertion_rounds > 0 else {}),
                           "subproblem_sizes": sizes, "seconds": times}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Continuous data csv with a header.")
    parser.add_argument("--out_dir", type=str, required=True, help="Receives groups.csv and result.json.")
    parser.add_argument("--version", type=str, default="walk", choices=list(VERSIONS))
    parser.add_argument("--grouping", type=str, default="signature", choices=GROUPINGS)
    parser.add_argument("--alpha_marginal", type=float, default=1e-4)
    parser.add_argument("--alpha_group", type=float, default=1e-4)
    parser.add_argument("--refine_passes", type=int, default=None)
    parser.add_argument("--insertion_rounds", type=int, default=None)
    parser.add_argument("--insertion_walks", type=str, default="start", choices=WALKS)
    parser.add_argument("--insertion_tables", type=str, default=None, choices=TABLE_CHOICES)
    parser.add_argument("--alpha_screen", type=float, default=None)
    options = vars(parser.parse_args())
    for name, value in VERSIONS[options["version"]].items():
        if options[name] is None:
            options[name] = value
    print("Running:", options)

    data_df = pd.read_csv(options["data_path"])
    result = decompose(data_df.to_numpy(dtype=float), **{k: options[k] for k in (
        "grouping", "alpha_marginal", "alpha_group", "refine_passes", "alpha_screen", "insertion_rounds", "insertion_walks",
        "insertion_tables")})
    report = {"options": options, "runtime_seconds": result["runtime_seconds"], "statistics": result["statistics"]}
    os.makedirs(options["out_dir"], exist_ok=True)
    columns = list(data_df.columns)
    pd.DataFrame([{"position": g, "variables": " ".join(str(columns[v]) for v in members),
                   "parent_groups": " ".join(map(str, result["parents"][g]))} for g, members in result["groups"].items()]
                 ).to_csv(os.path.join(options["out_dir"], "groups.csv"), index=False)
    with open(os.path.join(options["out_dir"], "result.json"), "w") as f:
        json.dump(report, f, indent=2)
    shown = {k: v for k, v in report["statistics"].items() if k not in ("subproblem_sizes", "order_search")}
    print(json.dumps({"runtime_seconds": report["runtime_seconds"], "statistics": shown}, indent=2))
