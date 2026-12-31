import numpy as np
import pytest

from triadgrn.evaluation import metrics, top10_metrics


def test_top10_counts_and_metrics():
    y = np.array([1, 0, 1, 1] + [0] * 16)
    scores = np.arange(20, 0, -1)
    result = top10_metrics(y, scores)
    assert result["top10_count"] == 2
    assert result["top10_true_positives"] == 1
    assert result["precision_at_10pct"] == 0.5
    assert result["recall_at_10pct"] == pytest.approx(1 / 3)
    assert result["f1_at_10pct"] == pytest.approx(0.4)


def test_stable_ties_and_small_dataset():
    assert top10_metrics([1, 0], [0.5, 0.5])["f1_at_10pct"] == 1
    assert top10_metrics([0, 1], [0.5, 0.5])["f1_at_10pct"] == 0
    assert metrics([1, 0], [0.9, 0.1])["auroc"] == 1
    assert metrics([1, 0], [0.9, 0.1])["ap"] == 1
