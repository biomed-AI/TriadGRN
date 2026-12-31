"""Freeze a complete development run before allowing any test evaluation."""

import json
import math
import platform
import statistics
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

from .config import Plan
from .data import digest, load_dataset
from .engine import predict_model
from .evaluation import metrics, top10_metrics
from .training import build_rows, fit, setup


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    if path.exists():
        raise FileExistsError(path)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)


def source_hashes():
    return {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def environment(device):
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "device": str(device),
        "threads": torch.get_num_threads(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def winner(results):
    """Maximize validation AUROC, then validation AP, then prefer earlier plan order."""

    def key(i):
        validation = results[i]["best"]["validation"]
        values = validation["auroc"], validation["ap"]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError("Invalid validation metrics")
        return values

    return max(range(len(results)), key=key)


def run_split(root, output, plan, sample, device):
    data = load_dataset(root, plan.dataset, sample)
    folder = output / sample
    folder.mkdir()
    ranked = build_rows(data, plan, plan.candidates, training=True)
    trials = []
    for i, candidate in enumerate(plan.candidates):
        trial_dir = folder / str(i)
        trial_dir.mkdir()
        trial = fit(data, plan, candidate, ranked, device, trial_dir)
        trial["weights_sha256"] = digest(trial_dir / "weights.pt")
        trials.append(trial)
        best = trial["best"]
        print(
            f"{sample} [{i + 1}/{len(plan.candidates)}] {candidate} "
            f"epoch={best['epoch']} validation AUROC={best['validation']['auroc']:.5f} "
            f"AP={best['validation']['ap']:.5f}",
            flush=True,
        )
    write(folder / "validation.json", trials)
    index = winner(trials)
    return {
        "index": index,
        "candidate": trials[index]["candidate"],
        "best": trials[index]["best"],
        "weights_sha256": trials[index]["weights_sha256"],
        "validation_sha256": digest(folder / "validation.json"),
        "inputs": data.hashes,
    }


def check_device(device):
    """Check the requested backend before reserving a run or evaluation directory."""
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu, cuda or cuda:N")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"Unavailable CUDA device: {device}")
    torch.empty(1, device=device)


def select(root, output, plan, device):
    check_device(device)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", asdict(plan))
    plan_hash = digest(output / "plan.json")
    code = source_hashes()
    selected = {sample: run_split(root, output, plan, sample, device) for sample in plan.samples}
    if digest(output / "plan.json") != plan_hash or source_hashes() != code:
        raise ValueError("Code or plan changed during selection")
    frozen = {
        "plan_sha256": plan_hash,
        "code": code,
        "environment": environment(device),
        "selected": selected,
        "rule": "per-split validation AUROC, AP, then plan order",
    }
    write(output / "frozen.json", frozen)
    fingerprint = digest(output / "frozen.json")
    write(output / "freeze.sha256.json", {"sha256": fingerprint})
    print(f"Frozen selection SHA-256 {fingerprint}")
    return frozen


def verify(root, output):
    """Check every split, including losing validation scores, before opening test inputs."""
    if digest(output / "frozen.json") != read(output / "freeze.sha256.json")["sha256"]:
        raise ValueError("Selection manifest changed")
    frozen = read(output / "frozen.json")
    if frozen["code"] != source_hashes() or frozen["plan_sha256"] != digest(output / "plan.json"):
        raise ValueError("Code or plan changed since selection")
    plan = Plan.parse(read(output / "plan.json"))
    if set(frozen["selected"]) != set(plan.samples):
        raise ValueError("Incomplete selection")
    for sample in plan.samples:
        selected = frozen["selected"][sample]
        folder = output / sample
        if digest(folder / "validation.json") != selected["validation_sha256"]:
            raise ValueError("Validation results changed")
        trials = read(folder / "validation.json")
        if [t["candidate"] for t in trials] != [asdict(c) for c in plan.candidates]:
            raise ValueError("Candidate list changed or incomplete")
        index = winner(trials)
        if selected["index"] != index or any(
            trials[index][k] != selected[k] for k in ("candidate", "best", "weights_sha256")
        ):
            raise ValueError("Frozen selection does not match validation ranking")
        if digest(folder / str(index) / "weights.pt") != selected["weights_sha256"]:
            raise ValueError("Selected weights changed")
        if load_dataset(root, plan.dataset, sample).hashes != selected["inputs"]:
            raise ValueError("Development data changed since selection")
    return plan, frozen


def score_split(data, output, plan, sample, selected, device):
    index = selected["index"]
    candidate = plan.candidates[index]
    rows = build_rows(data, plan, [candidate], training=False)
    model, graph, x = setup(data, plan, candidate, rows, device)
    weights = output / sample / str(index) / "weights.pt"
    payload = weights.read_bytes()
    if sha256(payload).hexdigest() != selected["weights_sha256"]:
        raise ValueError("Selected weights changed during evaluation")
    state = torch.load(BytesIO(payload), map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    del state, payload
    ids = data.split_ids["test"]
    probability = predict_model(model, x, graph, ids, device, plan.eval_batch_size)
    dest = output / "evaluation" / f"{sample}.npz"
    np.savez_compressed(
        dest, pairs=data.pairs[ids], labels=data.labels[ids], probability=probability
    )
    return {
        "inputs": data.hashes,
        "predictions_sha256": digest(dest),
        "test": {
            **metrics(data.labels[ids], probability),
            **top10_metrics(data.labels[ids], probability),
        },
        "candidate": asdict(candidate),
        "epoch": selected["best"]["epoch"],
    }


def evaluate(root, output, device):
    check_device(device)
    dest = output / "evaluation"
    if dest.exists():
        raise FileExistsError(
            "Evaluation already started for this run. Preserve the original record."
        )
    plan, frozen = verify(root, output)
    # Validate every input before scoring the first split. A missing test file
    # can be supplied later without consuming this run's evaluation.
    datasets = {
        sample: load_dataset(root, plan.dataset, sample, evaluation=True) for sample in plan.samples
    }
    for sample, data in datasets.items():
        dev = frozen["selected"][sample]["inputs"]
        if any(data.hashes[k] != v for k, v in dev.items()):
            raise ValueError("Development data changed during verification")
    dest.mkdir()
    results = {}
    for sample in plan.samples:
        results[sample] = score_split(
            datasets.pop(sample), output, plan, sample, frozen["selected"][sample], device
        )
        write(dest / f"{sample}.json", results[sample])
    summary = {}
    for name in (
        "auroc", "ap", "aupr_trapz", "precision_at_10pct", "recall_at_10pct", "f1_at_10pct"
    ):
        values = [r["test"][name] for r in results.values()]
        summary[name] = {
            "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        }
    report = {
        "dataset": plan.dataset,
        "n_splits": len(results),
        "environment": environment(device),
        "frozen_sha256": digest(output / "frozen.json"),
        "splits": results,
        "summary": summary,
    }
    write(dest / "report.json", report)
    print(json.dumps(summary, indent=2))
    return report
