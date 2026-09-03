"""CLI runner for oracle-decomposition HCD with seeded random merge."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Sequence

import pandas as pd

from args import get_args
from merge import GraphMergeError
from model import PaperHCD
from utils.utils import count_accuracy


RESULT_COLUMNS = (
    "data_path",
    "routine",
    "P",
    "R",
    "F1",
    "S",
    "shd",
    "time",
    "CIT",
    "K",
    "d",
    "V_mean",
    "V_var",
)


def experiment_routine(args) -> str:
    """Identify the stochastic merge configuration without changing schema."""
    seed = getattr(args, "merge_seed", 0)
    return f"{args.method}_random_seed_{seed}"


def ensure_output_schema(output_path: str | Path) -> Path:
    """Create the fixed-mode CSV or reject an incompatible existing header."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open("r", newline="", encoding="utf-8") as stream:
            existing_header = tuple(next(csv.reader(stream), ()))
        if existing_header != RESULT_COLUMNS:
            raise ValueError(
                f"output header mismatch in {path}: expected "
                f"{RESULT_COLUMNS}, got {existing_header}"
            )
    else:
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(RESULT_COLUMNS)
    return path


def append_result_row(
    output_path: str | Path,
    row: Sequence[object],
) -> None:
    if len(row) != len(RESULT_COLUMNS):
        raise ValueError(
            f"result row must have {len(RESULT_COLUMNS)} fields, got {len(row)}"
        )
    path = ensure_output_schema(output_path)
    with path.open("a", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(row)


def append_cluster_artifact(
    output_path: str | Path,
    data_path: str,
    routine: str,
    artifact: dict[str, object],
) -> Path:
    """Append structured decomposition details next to the result CSV."""
    output = Path(output_path)
    artifact_path = output.with_suffix(".clusters.jsonl")
    record = {
        "data_path": data_path,
        "routine": routine,
        **artifact,
    }
    with artifact_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
    return artifact_path


def run_experiment(args, model_class=PaperHCD):
    """Run one CSV experiment, persist metrics and return model plus row."""
    output_path = ensure_output_schema(args.output)
    routine = experiment_routine(args)
    data = pd.read_csv(args.data_path).to_numpy()
    truth = pd.read_csv(args.groundtruth_path).to_numpy()

    start = time.time()
    model = model_class(data, truth, args)
    try:
        model.run()
    except GraphMergeError as exc:
        failure_artifact = {
            **model.cluster_artifact,
            "status": "strict_merge_error",
            "error": str(exc),
            "reciprocal_edges": [
                list(edge) for edge in exc.reciprocal_edges
            ],
        }
        append_cluster_artifact(
            output_path,
            args.data_path,
            routine,
            failure_artifact,
        )
        raise
    elapsed = time.time() - start

    precision, recall, f1, score, shd = count_accuracy(
        B_true=truth,
        B_est=model.global_graph,
    )
    row = (
        args.data_path,
        routine,
        precision,
        recall,
        f1,
        score,
        shd,
        elapsed,
        model.CIT,
        model.K,
        model.d,
        model.V_mean,
        model.V_var,
    )
    append_result_row(output_path, row)
    artifact_path = append_cluster_artifact(
        output_path,
        args.data_path,
        routine,
        {"status": "success", **model.cluster_artifact},
    )
    return model, row, artifact_path


def main() -> None:
    args = get_args()
    print(f"Starting oracle-decomposition HCD: {args.data_path}")
    model, row, artifact_path = run_experiment(args)
    print(
        "Finished oracle-decomposition HCD: "
        f"CIT={model.CIT}, K={model.K}, d={model.d}, "
        f"V_mean={model.V_mean}, V_var={model.V_var}, "
        f"merge_seed={model.merge_diagnostics.seed}, "
        f"reciprocal_pairs="
        f"{len(model.merge_diagnostics.reciprocal_pairs)}, "
        f"cycle_rejected="
        f"{len(model.merge_diagnostics.cycle_rejected_edges)}"
    )
    print(f"Result row written to {args.output}")
    print(f"Cluster artifact written to {artifact_path}")


if __name__ == "__main__":
    main()
