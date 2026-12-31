"""Preparation tests use a synthetic archive and never download a benchmark."""

from pathlib import Path
from runpy import run_path
from zipfile import ZipFile

import pytest

# Load the standalone script without requiring a package called "scripts".
script = run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "prepare_gclink.py"))
prepare = script["prepare"]
SPLITS = script["SPLITS"]


def make_archive(path, cell, with_test=True):
    raw = f"GCLink-source/Benchmark Datasets/Specific Dataset/{cell}/TFs+1000"
    sample = f"GCLink-source/Data/Specific/{cell} 1000/sample1"
    with ZipFile(path, "w") as archive:
        archive.writestr("../stray.csv", b"ignore")
        archive.writestr("GCLink-source/Train_Test_Split.py", b"raise RuntimeError")
        archive.writestr(f"{raw}/BL--ExpressionData.csv", b"Gene,c1,c2\n")
        archive.writestr(f"{raw}/TF.csv", b"index\n0\n1\n2\n")
        archive.writestr(f"{raw}/Target.csv", "index\n" + "".join(f"{i}\n" for i in range(24)))
        if with_test:
            archive.writestr(
                f"{raw}/Label.csv",
                "TF,Target\n0,1\n1,0\n1,2\n" + "".join(f"2,{i}\n" for i in range(3, 13)),
            )
        if cell == "hESC":
            for i, name in enumerate(SPLITS if with_test else SPLITS[:2]):
                archive.writestr(f"{sample}/{name}", f"TF,Target,Label\r\n0,{i + 1},1\r\n")


def test_published_splits_need_no_test_or_reference(tmp_path):
    archive, root = tmp_path / "example.zip", tmp_path / "data"
    make_archive(archive, "hESC", with_test=False)
    prepare(archive, root, "hESC1000", "sample1")
    folder = root / "hESC1000" / "splits" / "sample1"
    assert (folder / SPLITS[0]).read_bytes() == b"TF,Target,Label\r\n0,1,1\r\n"
    assert not (folder / SPLITS[2]).exists()
    assert not (root / "hESC1000" / "raw" / "Label.csv").exists()
    assert not (tmp_path / "stray.csv").exists()
    with pytest.raises(ValueError, match="Missing"):
        prepare(archive, root, "hESC1000", "sample1", include_test=True)


def test_external_splits_are_copied_exactly(tmp_path):
    archive, root = tmp_path / "example.zip", tmp_path / "data"
    make_archive(archive, "hHEP")
    original = tmp_path / "original"
    folder = original / "hHEP1000/splits/sample1"
    folder.mkdir(parents=True)
    for i, name in enumerate(SPLITS):
        (folder / name).write_bytes(f"TF,Target,Label\n0,{i + 1},1\n".encode())
    with pytest.raises(ValueError, match="Missing"):
        prepare(archive, root, "hHEP1000", "sample1")
    prepare(archive, root, "hHEP1000", "sample1", splits_dir=original)
    destination = root / "hHEP1000/splits/sample1"
    assert not (destination / SPLITS[2]).exists()
    prepare(archive, root, "hHEP1000", "sample1", include_test=True, splits_dir=original)
    assert all((destination / name).read_bytes() == (folder / name).read_bytes() for name in SPLITS)


def test_conflicting_and_unsafe_destinations_are_refused(tmp_path):
    archive, root = tmp_path / "example.zip", tmp_path / "data"
    make_archive(archive, "hESC")
    for dataset, sample in [("../escape", "sample1"), ("hESC1000", "../sample1")]:
        with pytest.raises(ValueError, match="Unknown"):
            prepare(archive, root, dataset, sample)
    prepare(archive, root, "hESC1000", "sample1")
    folder = root / "hESC1000" / "splits" / "sample1"
    (folder / SPLITS[1]).write_bytes(b"conflict")
    with pytest.raises(FileExistsError):
        prepare(archive, root, "hESC1000", "sample1", include_test=True)
    assert (folder / SPLITS[1]).read_bytes() == b"conflict"
    assert not (folder / SPLITS[2]).exists()
    assert not (root / "hESC1000" / "raw" / "Label.csv").exists()
