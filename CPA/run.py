"""CLI for the complete paper-faithful CPA pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from io_utils import (
    append_csv_row,
    append_jsonl,
    artifact_path,
    load_csv_matrix,
)
from pipeline import run_cpa_pipeline
from utils.utils import count_accuracy


FIELDS = (
    "data_path",
    "groundtruth_path",
    "routine",
    "datatype",
    "k_par",
    "k_pc",
    "merge_seed",
    "P",
    "R",
    "F1",
    "S",
    "shd",
    "total_time",
    "decomposition_time",
    "learner_time",
    "merge_time",
    "CIT",
    "K",
    "V_min",
    "V_max",
    "V_mean",
    "V_var",
    "V_sum",
    "trivial_components",
    "merge_conflicts",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run paper-faithful CPA with oracle partition CIT."
    )
    parser.add_argument("--routine", choices=("PC",), default="PC")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--groundtruth_path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--datatype", choices=("continuous", "discrete"), default="continuous"
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--k_par", type=int, default=2)
    parser.add_argument("--k_pc", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--cit_test", choices=("fisherz", "g2", "chi2"))
    parser.add_argument("--merge_seed", type=int, default=0)
    return parser


def _dataset_name(data_path: str) -> str:
    selected = Path(data_path)
    if selected.parent.name.isdigit() and selected.parent.parent.name:
        return selected.parent.parent.name
    return selected.parent.name or selected.stem


def main(argv: list[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    if options.repeat < 1:
        raise ValueError("repeat must be positive")
    data = load_csv_matrix(options.data_path)
    truth = load_csv_matrix(options.groundtruth_path)
    if truth.ndim != 2 or truth.shape[0] != truth.shape[1]:
        raise ValueError("ground-truth adjacency must be square")
    if data.shape[1] != truth.shape[0]:
        raise ValueError("data and ground-truth dimensions disagree")
    ci_test = options.cit_test or (
        "fisherz" if options.datatype == "continuous" else "chi2"
    )
    dataset = _dataset_name(options.data_path)
    jsonl_path = artifact_path(options.output, ".pipeline")

    for repeat_index in range(options.repeat):
        seed = options.merge_seed + repeat_index
        result = run_cpa_pipeline(
            data,
            truth,
            k_par=options.k_par,
            k_pc=options.k_pc,
            alpha=options.alpha,
            ci_test=ci_test,
            merge_seed=seed,
        )
        precision, recall, f1, score_s, shd = count_accuracy(
            truth, result.graph
        )
        by_order = result.decomposition.ci_stats.by_order()
        row = {
            "data_path": options.data_path,
            "groundtruth_path": options.groundtruth_path,
            "routine": options.routine,
            "datatype": options.datatype,
            "k_par": options.k_par,
            "k_pc": options.k_pc,
            "merge_seed": seed,
            "P": precision,
            "R": recall,
            "F1": f1,
            "S": score_s,
            "shd": shd,
            "total_time": result.total_time,
            "decomposition_time": result.decomposition.decomposition_time,
            "learner_time": result.local_learning_time,
            "merge_time": result.merge_time,
            "CIT": result.CIT,
            "K": result.decomposition.K,
            "V_min": result.decomposition.V_min,
            "V_max": result.decomposition.V_max,
            "V_mean": result.decomposition.V_mean,
            "V_var": result.decomposition.V_var,
            "V_sum": result.decomposition.V_sum,
            "trivial_components": result.decomposition.trivial_components,
            "merge_conflicts": result.merge_diagnostics.conflict_count,
        }
        append_csv_row(options.output, FIELDS, row)
        artifact = result.artifact()
        artifact.update(
            {
                "dataset": dataset,
                "repeat": repeat_index,
                "k_pc": options.k_pc,
                "alpha": options.alpha,
                "ci_test": ci_test,
            }
        )
        append_jsonl(jsonl_path, artifact)
        print(
            f"{dataset} repeat={repeat_index} CIT={result.CIT} "
            f"F1={f1:.4f} SHD={shd}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
