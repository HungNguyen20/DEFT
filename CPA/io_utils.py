"""Strict result-file helpers shared by the fixed CPA entry points."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd


def load_csv_matrix(path: str | Path):
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"input CSV does not exist: {input_path}")
    return pd.read_csv(input_path).to_numpy()


def append_csv_row(
    path: str | Path,
    fieldnames: tuple[str, ...],
    row: dict[str, object],
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size:
        with output_path.open(newline="", encoding="utf-8") as handle:
            existing = next(csv.reader(handle), None)
        if existing != list(fieldnames):
            raise ValueError(
                f"incompatible CSV header in {output_path}: {existing}"
            )
        write_header = False
    else:
        write_header = True

    with output_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({field: row[field] for field in fieldnames})


def append_jsonl(path: str | Path, artifact: dict[str, object]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(artifact, sort_keys=True))
        handle.write("\n")


def artifact_path(csv_path: str | Path, suffix: str) -> Path:
    output_path = Path(csv_path)
    return Path(f"{output_path}{suffix}.jsonl")
