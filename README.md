# TriadGRN

**Direction-Aware Triadic Edge Reasoning for Gene Regulatory Network Inference**

TriadGRN predicts directed transcription factor (TF)–target interactions
from single-cell expression profiles and observed training-positive regulatory
edges. It combines Target-Similarity and TF-Similarity triads with direction-aware
node encoding and gated multi-head attention to refine candidate edge embeddings.

This repository provides the full TriadGRN model and evaluation workflow for
overall prediction and top-ranked interaction evaluation (Section 4.2).
It does not contain implementations of baseline methods.

## Framework Overview

![TriadGRN Framework](framework.png)

## Installation

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -e .
```

For GPU training, first install a CUDA-compatible PyTorch build and use
`--device cuda` (or `--device cuda:0`). The default device is CPU.

## Benchmark data

The seven cell-type-specific TFs+1000 benchmarks are hESC, hHEP, mDC, mESC,
mHSC-E, mHSC-GM and mHSC-L. Each is evaluated on five train/validation/test
splits. Data are distributed separately by their respective providers.

Download the [GCLink source archive](https://github.com/Yoyiming/GCLink/archive/e0f3582b7f142367d255d47c279121a3a6595a0d.zip)
as `GCLink.zip`. The importer reads data files only; it never executes GCLink
code. It reads exact pre-existing split files from the archive when available.
For datasets whose original splits are absent from the archive, supply the
actual split files used for your experiment with `--splits-dir original_splits`.
No new splits are silently generated. The external split root must have the
following layout (example for hHEP):

```text
original_splits/
  hHEP1000/
    splits/
      sample1/
        Train_set.csv
        Validation_set.csv
        Test_set.csv
      sample2/ ... sample5/
```

Split CSVs contain integer `TF`, `Target`, and binary `Label` columns.
The indices must match GCLink's Target.csv and TF.csv. Gene expression rows
must match the ordered gene list. The importer copies the available inputs
byte for byte and refuses to overwrite differing files. The actual paper
split files and final historical hyperparameter records are not included
in this release archive; use those records for exact historical reproduction.

## Training and evaluation

The following example uses hESC1000. Add `--splits-dir original_splits` to
both preparation commands if using externally supplied splits. Use a new
run directory for each run.

```bash
python scripts/prepare_gclink.py --archive GCLink.zip --dataset hESC1000
python -m triadgrn select --config configs/hESC1000.json --run runs/hESC1000
python scripts/prepare_gclink.py --archive GCLink.zip --dataset hESC1000 --include-test
python -m triadgrn evaluate --run runs/hESC1000
```

Repeat with each dataset's name and matching JSON configuration. Each split
selects a checkpoint by validation AUROC, then candidate configurations by
validation AUROC, validation AP, and configuration order. Model selection
does not read test labels. The selected configuration, development inputs,
source code and checkpoint hashes are recorded before independent evaluation.
The test stage runs once per run directory. Training masks positive query
edges from the observed context before selecting the top-K triads; validation
and test use the training-positive graph.

The supplied search grids are the defaults in this release, not a record of
historical winning configurations. This release follows validation-only
selection. Earlier experiments used test scores for configuration selection;
their metrics are not evidence of this protocol. Historical results must be
checked against the exact splits, parameter records and evaluation protocol.

## Default model and training settings

| Setting | Value |
| --- | --- |
| Node / edge dimension | 64 / 128 |
| Triadic reasoning layers | 2 |
| Attention heads | 4 |
| Dropout | 0.15 |
| Optimizer | AdamW |
| Training / evaluation batch size | 256 / 2048 |
| Maximum epochs / patience | 60 / 15 |
| Weight decay | 0.0001 |
| Gradient clipping | 5.0 |
| StepLR step / gamma | 10 / 0.5 |
| Seed | 42 |
| Target-side K | 8, 32 |
| TF-side K | 2, 8 |
| Learning rate | 0.00005, 0.0001 |

The three search parameters form eight combinations per split by default.
Edit the JSON configuration to change settings; a single candidate specifies
a fixed hyperparameter combination. The full model is always used.

## Results

Find per-split scores, mean and sample standard deviation in
`runs/<dataset>/evaluation/report.json`. Predicted pairs, labels and
probabilities are saved in `sample1.npz` through `sample5.npz` in the same
evaluation folder. The report includes:

- `auroc`: area under the ROC curve.
- `ap`: average precision (non-interpolated PR summary).
- `aupr_trapz`: trapezoidal area under the PR curve, reported separately to
  avoid conflating AP and trapezoidal AUPRC.
- `precision_at_10pct`, `recall_at_10pct`, `f1_at_10pct`: computed on the
  highest-scored floor(10% of test candidates), at least one candidate.
  Equal scores retain the original test-file row order. F1 is calculated
  on each split before averaging.

After evaluating all seven datasets in their named run directories:

```bash
python scripts/summarize.py --runs runs
```

This prints each dataset's five-split mean and sample standard deviation,
and the equal-weight macro-mean across the seven datasets. Confirm the
paper's AUPRC convention and top-10% rounding/tie convention against the
original experiment records before claiming exact numerical reproduction.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The tests use synthetic data without downloading a benchmark.

## Data attribution

Please cite [GCLink](https://doi.org/10.1093/bioinformatics/btaf074) and
the original data providers when using their benchmark data.
