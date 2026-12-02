import numpy as np
from PIL import Image

from btgate.data.audit import (
    add_ncc, build_groups, dihedral, features_from_arrays, hash_candidates, ncc, to_gray,
)


def _blob(seed: int, size: int = 200) -> np.ndarray:
    """A brain-like test image: random smooth blobs on black."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    img = np.zeros((size, size))
    for _ in range(6):
        cy, cx, r = rng.uniform(40, size - 40, 2).tolist() + [rng.uniform(10, 40)]
        img += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)) * rng.uniform(80, 200)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_to_gray_handles_palette_and_alpha():
    for mode in ["L", "RGB", "RGBA", "P"]:
        im = Image.fromarray(_blob(0)).convert(mode)
        g = to_gray(im)
        assert g.dtype == np.uint8 and g.ndim == 2


def test_rotated_and_rescaled_copy_is_found_but_a_different_image_is_not():
    a = _blob(1)
    rotated = dihedral(a, 1)                                    # 90 degrees
    darker = (a * 0.7).astype(np.uint8)                         # contrast change
    other = _blob(2)
    feats = features_from_arrays(["a", "rot", "dark", "other"], [a, rotated, darker, other], size=64)

    pairs = hash_candidates(feats.hashes, feats.hashes, max_dist=10, same_set=True)
    pairs = add_ncc(pairs, feats.thumbs, feats.thumbs)
    verified = {(feats.ids[i], feats.ids[j]) for i, j, c in zip(pairs.i, pairs.j, pairs.ncc) if c >= 0.95}
    assert ("a", "rot") in verified
    assert ("a", "dark") in verified
    assert not any("other" in p for p in verified)


def test_exact_digest_and_ncc_identity():
    a = _blob(3)
    f = features_from_arrays(["x", "y"], [a, a.copy()], size=64)
    assert f.digests[0] == f.digests[1]
    assert abs(ncc(f.thumbs[0], f.thumbs[1]) - 1.0) < 1e-9


def test_groups_are_connected_components():
    g = build_groups(["a", "b", "c", "d", "e"], [("a", "b"), ("b", "c"), ("d", "e")])
    assert g["a"] == g["b"] == g["c"]
    assert g["d"] == g["e"] != g["a"]


def test_read_figshare_mat_layout(tmp_path):
    import h5py
    from btgate.data.audit import read_figshare_mat

    img = np.arange(12, dtype=np.int16).reshape(3, 4)      # 3 rows x 4 columns
    mask = np.zeros((3, 4), dtype=np.uint8)
    mask[1, 2] = 1
    p = tmp_path / "1.mat"
    with h5py.File(p, "w") as f:                            # MATLAB v7.3 stores arrays transposed
        g = f.create_group("cjdata")
        g["label"] = np.array([[2.0]])
        g["PID"] = np.array([[ord(c)] for c in "100360"], dtype=np.uint16)
        g["image"] = img.T
        g["tumorMask"] = mask.T
    rec = read_figshare_mat(p)
    assert rec["label"] == "glioma" and rec["pid"] == "100360"
    assert rec["image"].shape == (3, 4) and rec["image"][2, 3] == 11
    assert rec["mask"][1, 2] and rec["mask"].sum() == 1


def test_pipeline_end_to_end(tmp_path):
    import h5py
    import pandas as pd
    from btgate.data.audit import (
        assemble_groups, audit_summary, exact_duplicate_sets, figshare_features,
        kaggle_features, match_figshare, near_duplicate_pairs,
    )

    kroot, froot = tmp_path / "kaggle", tmp_path / "fig"
    rows = []

    def put(split, label, name, arr):
        d = kroot / split / label
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(d / name, quality=95)
        rows.append({"relpath": f"{split}/{label}/{name}", "split": "train" if split == "Training" else "test",
                     "label": label})

    base = {s: _blob(s) for s in range(10, 18)}
    put("Training", "glioma", "g1.png", base[10])
    put("Testing", "glioma", "g1_copy.png", base[10])                 # exact duplicate across split
    put("Training", "glioma", "g2.png", base[11])
    put("Training", "glioma", "g2_rot.png", dihedral(base[11], 1))    # rotated near-duplicate
    put("Training", "meningioma", "m1.png", base[12])
    put("Testing", "pituitary", "m1_wrong.png", base[12])             # same image, other class
    put("Training", "pituitary", "p1.png", base[13])
    put("Testing", "pituitary", "p2.png", base[14])                   # same patient as p1 (Figshare)
    put("Testing", "notumor", "n1.png", base[15])
    images = pd.DataFrame(rows)

    froot.mkdir()
    for n, (src, lab, pid) in enumerate([(13, 3, "P7"), (14, 3, "P7"), (11, 2, "P9")], start=1):
        with h5py.File(froot / f"{n}.mat", "w") as f:
            g = f.create_group("cjdata")
            g["label"] = np.array([[float(lab)]])
            g["PID"] = np.array([[ord(c)] for c in pid], dtype=np.uint16)
            g["image"] = (base[src].astype(np.int16) * 3).T
            g["tumorMask"] = (base[src] > 120).astype(np.uint8).T

    kf = kaggle_features(kroot, images.relpath.tolist(), size=64)
    ff, findex, masks = figshare_features(froot, ["1.mat", "2.mat", "3.mat"], size=64)
    exact = exact_duplicate_sets(images, kf)
    pairs = near_duplicate_pairs(images, kf, max_dist=10, ncc_min=0.95)
    matches = match_figshare(images, kf, ff, findex, max_dist=12, ncc_min=0.95)
    g = assemble_groups(images, exact, pairs, matches).set_index("relpath")
    s = dict(audit_summary(g.reset_index(), exact, pairs, matches).values)

    assert s["Exact-duplicate sets"] == 2          # g1 + copy, m1 + wrong-class copy
    assert g.loc["Training/glioma/g2.png", "group"] == g.loc["Training/glioma/g2_rot.png", "group"]
    assert g.loc["Training/pituitary/p1.png", "group"] == g.loc["Testing/pituitary/p2.png", "group"]
    assert g.loc["Training/pituitary/p1.png", "pid"] == "P7"
    assert g.loc["Testing/pituitary/m1_wrong.png", "label_conflict"]
    assert g.loc["Testing/glioma/g1_copy.png", "official_test_leaked"]
    assert not g.loc["Testing/notumor/n1.png", "official_test_leaked"]
    assert s["Official test images"] == 4 and s["Official test images leaked (group also in train)"] == 3
    assert len(masks) == 3
