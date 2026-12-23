import numpy as np
import pandas as pd

from btgate.data.preprocess import preprocess
from btgate.data.probe import run_probe
from btgate.data.units import build_units, exclusions, first_audit_edges


def _head(h=200, w=160, scale=1.0):
    yy, xx = np.mgrid[:h, :w]
    d = ((yy - h / 2) / 80) ** 2 + ((xx - w / 2) / 60) ** 2
    return np.where(d < 1, (90 + 60 * np.cos(yy / 9.0)) * scale, 0).astype(np.uint8)


def test_preprocess_removes_framing_and_brightness():
    a = _head()
    framed = np.pad(a, ((40, 10), (5, 90)))
    x, y, z = (preprocess(g, 128).astype(float) for g in (a, framed, _head(scale=0.6)))
    assert x.shape == (128, 128)
    assert np.abs(x - y).mean() < 1.0
    assert np.abs(x - z).mean() < 4.0


def _images(labels):
    return pd.DataFrame({"relpath": list("abcdefgh")[:len(labels)], "split": "train", "label": labels})


def test_units_join_links_from_both_audits_and_drop_doubtful_labels():
    im = _images(["glioma", "glioma", "glioma", "notumor", "notumor", "pituitary", "meningioma", "pituitary"])
    exact = pd.DataFrame({"relpath": ["a", "b"], "exact_set": ["x0", "x0"]})
    pairs = pd.DataFrame({"relpath_a": ["f", "d"], "relpath_b": ["g", "e"], "verified": [True, False]})
    matches = pd.DataFrame({"relpath": ["h"], "pid": ["1"], "label_agrees": [False]})
    groups = im.assign(label_conflict=im.relpath.isin(["f", "g"]))
    shared = pd.DataFrame({"relpath": im.relpath, "unit_id": ["1", "2", "2", "3", "3", "4", "5", "6"],
                           "excluded": [""] * 8})
    im["excluded"] = exclusions(groups, matches, shared)
    out, info = build_units(im, first_audit_edges(exact, pairs, matches), shared, max_share=1.0)
    u = out.set_index("relpath")
    assert info["used"] == "both audits"
    assert u.unit["a"] == u.unit["b"] == u.unit["c"]           # a-b from one audit, b-c from the other
    assert u.unit["d"] == u.unit["e"] != u.unit["a"]
    assert set(out[out.excluded != ""].relpath) == {"f", "g", "h"}
    assert (out[out.excluded != ""].unit == "").all()


def test_oversized_union_falls_back_to_second_audit():
    im = _images(["glioma"] * 8).assign(excluded="")
    shared = pd.DataFrame({"relpath": im.relpath, "unit_id": list("12345678"), "excluded": ""})
    chain = list(zip("abcdefg", "bcdefgh"))
    out, info = build_units(im, chain, shared, max_share=0.15)
    assert info["used"] == "second audit only" and out.unit.nunique() == 8


def test_probe_finds_a_planted_shortcut_and_nothing_in_noise():
    rng = np.random.default_rng(0)
    y = np.repeat(["glioma", "meningioma", "notumor", "pituitary"], 60)
    unit = np.arange(240) // 3
    noise = pd.DataFrame(rng.normal(size=(240, 3)))
    planted = noise.assign(s=pd.factorize(y)[0] + rng.normal(0, 0.05, 240))
    best = lambda F: max(r["balanced_accuracy"] for r in run_probe(F, y, unit) if r["task"] == "4 classes")
    assert best(planted) > 0.95
    assert best(noise) < 0.40
