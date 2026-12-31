"""Create a small synthetic split for checking the pipeline on CPU."""

import csv
import io
import random
from pathlib import Path

import pytest


def csv_bytes(header, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _write_split(data_root, *, include_test=False):
    root = Path(data_root) / "Demo"
    raw = root / "raw"
    split = root / "splits" / "sample1"
    rng = random.Random(42)
    genes = [(i, f"gene{i}") for i in range(12)]
    files = {
        raw / "Target.csv": csv_bytes(["index", "Gene"], genes),
        raw / "TF.csv": csv_bytes(["index", "Gene"], genes[:4]),
        raw / "BL--ExpressionData.csv": csv_bytes(
            ["Gene", *(f"cell{i}" for i in range(8))],
            [[name, *rng.choices(range(20), k=8)] for _, name in genes],
        ),
    }

    # Each TF has eight distinct targets. Overlap between TFs exercises both channels.
    partitions = {"Train": (1, 1, 1, 0), "Validation": (1, 0)}
    if include_test:
        partitions["Test"] = (0, 1)
    start = 0
    for name, labels in partitions.items():
        rows = [
            (tf, 4 + (2 * tf + offset) % 8, label)
            for tf in range(4)
            for offset, label in enumerate(labels, start)
        ]
        files[split / f"{name}_set.csv"] = csv_bytes(["TF", "Target", "Label"], rows)
        start += len(labels)

    for path, content in files.items():
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Refusing to replace different data at {path}")
    for path, content in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(content)


@pytest.fixture
def make_demo():
    return _write_split


@pytest.fixture
def small_plan():
    return {
        "dataset": "Demo",
        "samples": ["sample1"],
        "candidates": [
            {"k_target": 1, "k_tf": 1, "lr": 0.001},
            {"k_target": 3, "k_tf": 2, "lr": 0.001},
        ],
        "epochs": 2,
        "patience": 2,
        "batch_size": 8,
        "eval_batch_size": 8,
        "node_dim": 8,
        "edge_dim": 16,
        "heads": 2,
        "layers": 2,
        "seed": 42,
    }
