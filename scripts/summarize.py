"""Aggregate the seven main-experiment reports with equal dataset weight."""

import argparse
import json
import statistics
from pathlib import Path

DATASETS = ("hESC1000", "hHEP1000", "mDC1000", "mESC1000", "mHSC-E1000", "mHSC-GM1000", "mHSC-L1000")
METRICS = ("auroc", "ap", "aupr_trapz", "precision_at_10pct", "recall_at_10pct", "f1_at_10pct")


def summarize(runs):
    rows = {}
    for dataset in DATASETS:
        path = Path(runs) / dataset / "evaluation/report.json"
        report = json.loads(path.read_text())
        if report["dataset"] != dataset or set(report["splits"]) != {f"sample{i}" for i in range(1, 6)}:
            raise ValueError(f"Incomplete or mismatched report: {path}")
        rows[dataset] = {}
        for metric in METRICS:
            values = [report["splits"][f"sample{i}"]["test"][metric] for i in range(1, 6)]
            rows[dataset][metric] = {
                "mean": statistics.mean(values),
                "sample_sd": statistics.stdev(values),
            }
    return {
        "datasets": rows,
        "macro_mean": {m: statistics.mean(row[m]["mean"] for row in rows.values()) for m in METRICS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    print(json.dumps(summarize(args.runs), indent=2, allow_nan=False))
