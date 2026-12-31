"""Load a single directed-edge split with a strict development-data allowlist."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    x: np.ndarray
    pairs: np.ndarray
    labels: np.ndarray
    split_ids: dict
    context_ids: np.ndarray
    genes: list
    hashes: dict


def digest(path):
    with Path(path).open("rb") as stream:
        result = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
        return result.hexdigest()


def integers(frame, columns):
    values = frame[columns].to_numpy()
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"Expected integer values in {columns}")
    return values.astype(np.int64)


def load_dataset(root, dataset, sample, *, evaluation=False):
    """Never enumerate a directory or open the full reference during selection."""
    base = Path(root) / dataset
    hashes = {}

    def read(name, **kwargs):
        path = base / name
        payload = path.read_bytes()
        hashes[name] = sha256(payload).hexdigest()
        return pd.read_csv(BytesIO(payload), keep_default_na=False, **kwargs)

    genes = read("raw/Target.csv", dtype={"Gene": str})
    tf = read("raw/TF.csv")
    expression = read("raw/BL--ExpressionData.csv", index_col=0)
    n = len(genes)
    if not np.array_equal(integers(genes, "index"), np.arange(n)):
        raise ValueError("Gene indices must be consecutive from zero")
    names = genes.Gene.tolist()
    if len(set(names)) != n or list(expression.index.astype(str)) != names:
        raise ValueError("Expression rows must match unique genes in Target.csv in order")
    tf_ids = integers(tf, "index")
    if not np.isin(tf_ids, np.arange(n)).all() or len(np.unique(tf_ids)) != len(tf_ids):
        raise ValueError("Invalid or duplicate TF index")
    raw = expression.to_numpy(dtype=np.float32)
    if not raw.shape[1] or not np.isfinite(raw).all():
        raise ValueError("Missing or non-finite expression values")
    x = (raw - raw.mean(1, keepdims=True)) / np.maximum(raw.std(1, keepdims=True), 1e-8)
    # Float32 mean rounding can turn a constant profile into a nonzero vector.
    x[raw.max(axis=1) == raw.min(axis=1)] = 0.0
    splits = {"train": "Train_set.csv", "val": "Validation_set.csv"}
    if evaluation:
        splits["test"] = "Test_set.csv"
    arrays, ids, offset = [], {}, 0
    for split, name in splits.items():
        frame = read(f"splits/{sample}/{name}")
        edges = integers(frame, ["TF", "Target", "Label"])
        source, target, label = edges.T
        if set(label) != {0, 1}:
            raise ValueError(f"{split} must contain both binary labels")
        if not np.isin(source, tf_ids).all() or (source == target).any():
            raise ValueError(f"{split} contains invalid TFs or self-edges")
        if (target < 0).any() or (target >= n).any():
            raise ValueError("Target outside gene list")
        ids[split] = np.arange(offset, offset + len(edges))
        offset += len(edges)
        arrays.append(edges)
    edges = np.concatenate(arrays)
    pairs = edges[:, :2]
    if len(np.unique(pairs, axis=0)) != len(pairs):
        raise ValueError("Duplicate directed edge within or across splits")
    labels = edges[:, 2].astype(np.float32)
    if evaluation and (base / "raw/Label.csv").is_file():
        reference = integers(read("raw/Label.csv"), ["TF", "Target"])
        if set(map(tuple, reference)) != set(map(tuple, pairs[labels == 1])):
            raise ValueError("Split positives disagree with the reference network")
    train_ids = ids["train"]
    context = train_ids[labels[train_ids] == 1]
    return Dataset(x, pairs, labels, ids, context, names, hashes)
