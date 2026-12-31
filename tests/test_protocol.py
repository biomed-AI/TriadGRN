"""Test stage isolation, provenance, ranking and end-to-end evaluation."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from triadgrn.config import Plan
from triadgrn.data import load_dataset
from triadgrn.protocol import evaluate, read, select, verify, winner

CPU = torch.device("cpu")


@pytest.fixture
def example(tmp_path, make_demo, small_plan):
    torch.set_num_threads(1)
    root = tmp_path / "data"
    make_demo(root)
    return root, tmp_path / "run", Plan.parse(small_plan)


def test_rank_uses_validation_only_and_resolves_ties():
    def trial(auc, ap, test):
        return {"best": {"validation": {"auroc": auc, "ap": ap}}, "test": test}

    rows = [trial(0.8, 0.99, 1), trial(0.9, 0.81, 0.99), trial(0.9, 0.93, 0)]
    assert winner(rows + [trial(0.9, 0.93, 1)]) == 2
    with pytest.raises(ValueError):
        winner(rows + [trial(float("nan"), 0.5, 0)])


def test_selection_never_opens_test_or_reference(example, monkeypatch, make_demo):
    root, output, plan = example
    make_demo(root, include_test=True)
    forbidden = {"Test_set.csv", "Label.csv"}

    def guard(old):
        def wrapped(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and Path(path).name in forbidden:
                pytest.fail(f"Selection read {path}")
            return old(path, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(Path, "open", guard(Path.open))
    monkeypatch.setattr(pd, "read_csv", guard(pd.read_csv))
    frozen = select(root, output, plan, CPU)
    assert not any(
        key.endswith(tuple(forbidden)) for key in frozen["selected"]["sample1"]["inputs"]
    )
    assert not (output / "evaluation").exists()
    assert "test" not in read(output / "sample1" / "validation.json")[0]["best"]


def test_end_to_end_and_one_evaluation(example, make_demo):
    root, output, plan = example
    with pytest.raises(FileNotFoundError):
        evaluate(root, output, CPU)
    frozen = select(root, output, plan, CPU)
    with pytest.raises(FileExistsError):
        select(root, output, plan, CPU)
    with pytest.raises(FileNotFoundError):
        evaluate(root, output, CPU)
    make_demo(root, include_test=True)
    report = evaluate(root, output, CPU)
    result = report["splits"]["sample1"]
    assert result["candidate"] == frozen["selected"]["sample1"]["candidate"]
    with np.load(output / "evaluation" / "sample1.npz", allow_pickle=False) as pred:
        labels, scores = pred["labels"], pred["probability"]
        assert result["test"]["auroc"] == roc_auc_score(labels, scores)
        assert result["test"]["ap"] == average_precision_score(labels, scores)
    assert report["summary"]["ap"]["sample_sd"] is None
    with pytest.raises(FileExistsError):
        evaluate(root, output, CPU)


def test_verify_rejects_changes_before_opening_test(example):
    root, output, plan = example
    frozen = select(root, output, plan, CPU)
    number = str(frozen["selected"]["sample1"]["index"])
    paths = [
        output / "frozen.json",
        output / "plan.json",
        output / "sample1/validation.json",
        output / "sample1" / number / "weights.pt",
        root / "Demo/splits/sample1/Train_set.csv",
    ]
    for path in paths:
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="changed"):
            evaluate(root, output, CPU)
        assert not (output / "evaluation").exists()
        path.write_bytes(original)
    verify(root, output)


def test_overlapping_directed_edges_rejected(example):
    root, _, _ = example
    folder = root / "Demo/splits/sample1"
    shutil.copyfile(folder / "Train_set.csv", folder / "Validation_set.csv")
    with pytest.raises(ValueError, match="Duplicate directed edge"):
        load_dataset(root, "Demo", "sample1")


def test_constant_gene_profiles_have_zero_similarity(example):
    root, _, _ = example
    path = root / "Demo/raw/BL--ExpressionData.csv"
    genes = pd.read_csv(path, index_col=0).index
    values = np.tile(np.arange(100, dtype=np.float32), (len(genes), 1))
    values[:2] = 0.1
    pd.DataFrame(values, index=genes).to_csv(path)

    data = load_dataset(root, "Demo", "sample1")
    assert np.count_nonzero(data.x[:2]) == 0
    np.testing.assert_allclose(data.x[2:].std(axis=1), 1.0, atol=1e-6)


def test_split_local_selection_and_sample_sd(example, monkeypatch, make_demo, small_plan):
    import triadgrn.protocol as protocol

    root, output, _ = example
    make_demo(root, include_test=True)
    shutil.copytree(root / "Demo/splits/sample1", root / "Demo/splits/sample2")
    plan = Plan.parse({**small_plan, "samples": ["sample1", "sample2"]})
    original = protocol.fit

    def fit(data, plan, candidate, rows, device, folder):
        trial = original(data, plan, candidate, rows, device, folder)
        # Artificially give the two validation splits opposite preferences.
        preferred = 0 if folder.parent.name == "sample1" else 1
        trial["best"]["validation"]["auroc"] = 0.9 if int(folder.name) == preferred else 0.7
        return trial

    monkeypatch.setattr(protocol, "fit", fit)
    selected = select(root, output, plan, CPU)["selected"]
    assert [selected[name]["index"] for name in plan.samples] == [0, 1]
    report = evaluate(root, output, CPU)
    values = [report["splits"][name]["test"]["ap"] for name in plan.samples]
    assert report["summary"]["ap"]["sample_sd"] == pytest.approx(np.std(values, ddof=1))


@pytest.mark.parametrize(
    "bad",
    [
        {"epochs": 0},
        {"lr_gamma": -1},
        {"edge_dim": 3},
        {"samples": ["sample1", "sample1"]},
        {"dataset": "../data"},
        {"candidates": []},
        {"candidates": [{"k_target": 0, "k_tf": 2, "lr": 1e-4}]},
        {"test_metric": "ap"},
    ],
)
def test_invalid_plan(bad, small_plan):
    with pytest.raises((ValueError, TypeError)):
        Plan.parse({**small_plan, **bad})


@pytest.mark.parametrize("backend", ["meta", "cuda:9"])
def test_unavailable_device_does_not_reserve_run(example, monkeypatch, backend):
    root, output, plan = example
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    device = torch.device(backend)
    with pytest.raises(ValueError, match="cuda|CUDA"):
        select(root, output, plan, device)
    assert not output.exists()
    with pytest.raises(ValueError, match="cuda|CUDA"):
        evaluate(root, output, device)
    assert not (output / "evaluation").exists()


def test_reject_weight_change_between_verification_and_loading(example, make_demo, monkeypatch):
    import triadgrn.protocol as protocol

    root, output, plan = example
    frozen = select(root, output, plan, CPU)
    make_demo(root, include_test=True)
    selected = frozen["selected"]["sample1"]
    weights = output / "sample1" / str(selected["index"]) / "weights.pt"
    original = protocol.verify

    def replace_after_check(*args):
        verified = original(*args)
        weights.write_bytes(b"changed after verification")
        return verified

    monkeypatch.setattr(protocol, "verify", replace_after_check)
    with pytest.raises(ValueError, match="weights changed"):
        evaluate(root, output, CPU)
    assert not (output / "evaluation/report.json").exists()
