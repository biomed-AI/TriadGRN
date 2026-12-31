"""Prepare Specific TFs+1000 data with exact, externally supplied splits."""

import argparse
from pathlib import Path
from zipfile import ZipFile

CELLS = ("hESC", "hHEP", "mDC", "mESC", "mHSC-E", "mHSC-GM", "mHSC-L")
DATASETS = {f"{cell}{size}": (cell, size) for cell in CELLS for size in (1000,)}
SAMPLES = tuple(f"sample{i}" for i in range(1, 6))
SPLITS = ("Train_set.csv", "Validation_set.csv", "Test_set.csv")
MAX_BYTES = 32 * 1024**2


def read_member(archive, relative):
    """Only read an explicitly requested table under one archive root."""
    members = [
        entry for entry in archive.infolist() if entry.filename.partition("/")[2] == relative
    ]
    if len(members) != 1 or members[0].file_size > MAX_BYTES:
        raise ValueError(f"Missing, ambiguous or oversized ZIP entry: {relative}")
    return archive.read(members[0])


def prepare(archive_path, data_root, dataset, sample=None, include_test=False, splits_dir=None):
    if dataset not in DATASETS or (sample is not None and sample not in SAMPLES):
        raise ValueError("Unknown Specific dataset or sample")
    cell, size = DATASETS[dataset]
    raw_path = f"Benchmark Datasets/Specific Dataset/{cell}/TFs+{size}"
    raw_names = ["BL--ExpressionData.csv", "Target.csv", "TF.csv"]
    with ZipFile(archive_path) as archive:
        raw = {name: read_member(archive, f"{raw_path}/{name}") for name in raw_names}
        if include_test:
            raw["Label.csv"] = read_member(archive, f"{raw_path}/Label.csv")
        files = {f"raw/{name}": raw[name] for name in raw_names}
        if include_test:
            files["raw/Label.csv"] = raw["Label.csv"]
        for split in (sample,) if sample else SAMPLES:
            names = SPLITS if include_test else SPLITS[:2]
            if splits_dir is None:
                prefix = f"Data/Specific/{cell} {size}/{split}"
                tables = {name: read_member(archive, f"{prefix}/{name}") for name in names}
            else:
                prefix = Path(splits_dir) / dataset / "splits" / split
                tables = {name: (prefix / name).read_bytes() for name in names}
            files.update({f"splits/{split}/{name}": data for name, data in tables.items()})

    # Do all conflict checks before releasing any additional files.
    root = Path(data_root).resolve()
    pending = {}
    for relative, data in files.items():
        path = root / dataset / relative
        if path.resolve() != path:
            raise ValueError(f"Unexpected output link: {path}")
        if path.exists():
            if path.stat().st_size != len(data) or path.read_bytes() != data:
                raise FileExistsError(f"Refusing to overwrite different input: {path}")
        else:
            pending[path] = data
    for path, data in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--sample", choices=SAMPLES, help="Default: all five splits")
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Also materialize Test_set.csv and Label.csv after selection",
    )
    parser.add_argument("--splits-dir", type=Path, help="Root of exact original split files")
    args = parser.parse_args()
    prepare(args.archive, args.data_root, args.dataset, args.sample, args.include_test, args.splits_dir)
    mode = "all splits" if args.include_test else "train and validation"
    print(f"Prepared {args.dataset} ({args.sample or 'sample1-5'}, {mode})")


if __name__ == "__main__":
    main()
