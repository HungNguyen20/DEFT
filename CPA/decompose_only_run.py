"""CLI for measuring CPA decomposition and oracle CIT count only."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from decompose_only import run_decomposition_only
from io_utils import (
    append_csv_row,
    append_jsonl,
    artifact_path,
    load_csv_matrix,
)


FIELDS = (
    "data_path",
    "groundtruth_path",
    "routine",
    "k_par",
    "effective_k_par",
    "d",
    "oracle_setup_time",
    "ci_table_time",
    "partition_time",
    "decomposition_time",
    "CIT",
    "CIT_upper_bound",
    "CIT_upper_ratio",
    "superstructure_edges",
    "connected_components",
    "K",
    "overlap_node_occurrences",
    "V_min",
    "V_max",
    "V_mean",
    "V_var",
    "V_sum",
    "trivial_components",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run paper-faithful CPA decomposition using oracle CIT."
    )
    parser.add_argument("--groundtruth_path", required=True)
    parser.add_argument("--data_path")
    parser.add_argument("--output", required=True)
    parser.add_argument("--k_par", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=1)
    return parser


def _dataset_name(data_path: str | None, truth_path: str) -> str:
    selected = Path(data_path) if data_path else Path(truth_path)
    if selected.parent.name.isdigit() and selected.parent.parent.name:
        return selected.parent.parent.name
    return selected.parent.name or selected.stem


def main(argv: list[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    if options.repeat < 1:
        raise ValueError("repeat must be positive")

    truth = load_csv_matrix(options.groundtruth_path)
    if options.data_path:
        column_count = len(pd.read_csv(options.data_path, nrows=0).columns)
        if column_count != truth.shape[0]:
            raise ValueError("data and ground-truth dimensions disagree")
    dataset = _dataset_name(options.data_path, options.groundtruth_path)
    jsonl_path = artifact_path(options.output, ".decomposition")

    for repeat_index in range(options.repeat):
        result = run_decomposition_only(truth, k_par=options.k_par)
        by_order = result.ci_stats.by_order()
        row = {
            "data_path": options.data_path or "",
            "groundtruth_path": options.groundtruth_path,
            "routine": "decomposition_only",
            "k_par": result.k_par,
            "effective_k_par": result.effective_k_par,
            "d": result.d,
            "oracle_setup_time": result.oracle_setup_time,
            "ci_table_time": result.ci_table_time,
            "partition_time": result.partition_time,
            "decomposition_time": result.decomposition_time,
            "CIT": result.CIT,
            "CIT_upper_bound": result.ci_stats.query_upper_bound,
            "CIT_upper_ratio": (
                result.CIT / result.ci_stats.query_upper_bound
                if result.ci_stats.query_upper_bound
                else 0.0
            ),
            "superstructure_edges": len(result.superstructure_edges),
            "connected_components": result.connected_components,
            "K": result.K,
            "overlap_node_occurrences": result.overlap_node_occurrences,
            "V_min": result.V_min,
            "V_max": result.V_max,
            "V_mean": result.V_mean,
            "V_var": result.V_var,
            "V_sum": result.V_sum,
            "trivial_components": result.trivial_components,
        }
        append_csv_row(options.output, FIELDS, row)
        artifact = result.artifact()
        artifact.update(
            {
                "dataset": dataset,
                "repeat": repeat_index,
                "data_path": options.data_path,
                "groundtruth_path": options.groundtruth_path,
                "routine": "decomposition_only",
            }
        )
        append_jsonl(jsonl_path, artifact)
        print(
            f"{dataset} repeat={repeat_index} CIT={result.CIT} "
            f"CIT_by_order={by_order} "
            f"Q_max={result.ci_stats.query_upper_bound} "
            f"decomposition_time={result.decomposition_time:.6f} "
            f"K={result.K} V_mean={result.V_mean:.3f} "
            f"V_var={result.V_var:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
