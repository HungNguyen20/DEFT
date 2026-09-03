"""CLI for oracle-only HCD decomposition complexity experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from decompose_only import (
    DecompositionOnlyResult,
    run_oracle_decomposition,
)


ROUTINE = "oracle_decompose_only"
RESULT_COLUMNS = (
    "data_path",
    "groundtruth_path",
    "routine",
    "oracle_setup_time",
    "decomposition_time",
    "total_time",
    "CIT",
    "CIT_marginal",
    "CIT_singleton",
    "CI_requests",
    "CI_cache_hits",
    "CIT_upper_bound",
    "CIT_upper_ratio",
    "K",
    "d",
    "C_size",
    "V_min",
    "V_max",
    "V_mean",
    "V_var",
    "V_sum",
)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run only paper HCD Algorithm 1 with oracle CIT"
    )
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--groundtruth_path", required=True)
    parser.add_argument(
        "--output",
        default=(
            "HCD/fix_algo/res/"
            "semi_synthetic_HCD_decompose_only_oracle.csv"
        ),
    )
    return parser


def ensure_output_schema(output_path: str | Path) -> Path:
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


def _data_column_count(data_path: str | Path) -> int:
    """Read only the CSV header; observed sample values are never loaded."""
    path = Path(data_path)
    with path.open("r", newline="", encoding="utf-8") as stream:
        header = next(csv.reader(stream), ())
    if not header:
        raise ValueError(f"observed data CSV has no header: {path}")
    return len(header)


def _load_groundtruth(groundtruth_path: str | Path) -> np.ndarray:
    return np.loadtxt(
        groundtruth_path,
        delimiter=",",
        skiprows=1,
        ndmin=2,
    )


def result_row(
    data_path: str,
    groundtruth_path: str,
    result: DecompositionOnlyResult,
) -> tuple[object, ...]:
    return (
        data_path,
        groundtruth_path,
        ROUTINE,
        result.oracle_setup_time,
        result.decomposition_time,
        result.total_time,
        result.CIT,
        result.CIT_marginal,
        result.CIT_singleton,
        result.CI_requests,
        result.CI_cache_hits,
        result.CIT_upper_bound,
        result.CIT_upper_ratio,
        result.K,
        result.d,
        result.C_size,
        result.V_min,
        result.V_max,
        result.V_mean,
        result.V_var,
        result.V_sum,
    )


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


def append_decomposition_artifact(
    output_path: str | Path,
    data_path: str,
    groundtruth_path: str,
    result: DecompositionOnlyResult,
) -> Path:
    output = Path(output_path)
    artifact_path = output.with_suffix(".decomposition.jsonl")
    record = {
        "data_path": data_path,
        "groundtruth_path": groundtruth_path,
        "routine": ROUTINE,
        **result.artifact(),
    }
    with artifact_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
    return artifact_path


def run_experiment(args):
    output_path = ensure_output_schema(args.output)
    observed_d = _data_column_count(args.data_path)
    truth = _load_groundtruth(args.groundtruth_path)
    if truth.shape != (observed_d, observed_d):
        raise ValueError(
            "ground-truth shape must match the number of observed data columns: "
            f"data d={observed_d}, truth shape={truth.shape}"
        )

    result = run_oracle_decomposition(truth)
    row = result_row(args.data_path, args.groundtruth_path, result)
    append_result_row(output_path, row)
    artifact_path = append_decomposition_artifact(
        output_path,
        args.data_path,
        args.groundtruth_path,
        result,
    )
    return result, row, artifact_path


def main() -> None:
    args = get_parser().parse_args()
    print(f"Starting oracle decomposition only: {args.groundtruth_path}")
    result, _row, artifact_path = run_experiment(args)
    print(
        "Finished oracle decomposition only: "
        f"CIT={result.CIT} "
        f"(marginal={result.CIT_marginal}, "
        f"singleton={result.CIT_singleton}), "
        f"time={result.decomposition_time:.6f}s, "
        f"K={result.K}, d={result.d}, C_size={result.C_size}, "
        f"V_mean={result.V_mean}, V_var={result.V_var}"
    )
    print(f"Result row written to {args.output}")
    print(f"Detailed decomposition written to {artifact_path}")


if __name__ == "__main__":
    main()
