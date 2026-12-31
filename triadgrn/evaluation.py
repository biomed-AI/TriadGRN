"""Metrics for directed-edge prediction and top-ranked retrieval."""

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


def metrics(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if len(np.unique(labels)) < 2:
        raise ValueError("Both labels are required for AUROC/AP")
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    ap = average_precision_score(labels, probabilities)
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "ap": float(ap),
        "aupr_trapz": float(auc(recall, precision)),
        "ap_norm": float(ap / labels.mean()),
        "prevalence": float(labels.mean()),
        "n": int(len(labels)),
    }


def top10_metrics(labels, probabilities):
    """Select floor(10% of test pairs), at least one; ties follow input order."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if labels.ndim != 1 or probabilities.shape != labels.shape or not len(labels):
        raise ValueError("Expected nonempty aligned one-dimensional test arrays")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(probabilities).all():
        raise ValueError("Expected binary labels and finite scores")
    k = max(1, len(labels) // 10)
    ranked = np.argsort(-probabilities, kind="stable")[:k]
    tp = int(labels[ranked].sum())
    positives = int(labels.sum())
    precision = tp / k
    recall = tp / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision_at_10pct": precision,
        "recall_at_10pct": recall,
        "f1_at_10pct": f1,
        "top10_count": k,
        "top10_true_positives": tp,
    }
