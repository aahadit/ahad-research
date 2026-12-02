from pathlib import Path

from PIL import Image

from btgate.data.download import deterministic_zip, safe_extract
from btgate.data.hashing import file_digest
from btgate.data.inventory import check_counts, inventory


def _fake_kaggle(root: Path) -> None:
    for split, folder in [("Training", "glioma"), ("Training", "notumor"), ("Testing", "pituitary")]:
        d = root / split / folder
        d.mkdir(parents=True)
        Image.new("L", (32, 24)).save(d / "a.jpg")
    (root / "Training" / "glioma" / "notes.txt").write_text("not an image")


def test_zip_is_deterministic_and_inventory_counts(tmp_path):
    src = tmp_path / "src"
    _fake_kaggle(src)
    z1 = deterministic_zip(src, tmp_path / "a.zip")
    z2 = deterministic_zip(src, tmp_path / "b.zip")
    assert file_digest(z1) == file_digest(z2)

    out = safe_extract(z1, tmp_path / "out")
    df = inventory(out, "fake")
    assert len(df) == 3
    assert df.attrs["skipped"] == {".txt": 1}
    assert set(df["split"]) == {"train", "test"}
    expected = {"train": {"glioma": 1, "notumor": 1}, "test": {"pituitary": 1}}
    assert check_counts(df, expected) == []
    assert check_counts(df, {"train": {"glioma": 2, "notumor": 1}, "test": {"pituitary": 1}}) != []
