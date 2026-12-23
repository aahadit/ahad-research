import numpy as np
import torch
from PIL import Image

from btgate.data import copycheck as C
from btgate.data.audit import dihedral
from test_audit import _blob


def _scan(seed, n=128):
    yy, xx = np.mgrid[:n, :n]
    head = ((yy - 64) / 58) ** 2 + ((xx - 64) / 46) ** 2 < 1
    rng = np.random.default_rng(seed)                       # coarse and fine structure, as in a brain
    tex = sum(w * np.asarray(Image.fromarray(rng.random((m, m)).astype(np.float32)).resize((n, n), Image.BICUBIC))
              for m, w in ((5, 0.5), (12, 0.35), (24, 0.15)))
    return np.where(head, np.clip(40 + 190 * tex, 0, 255), 0).astype(np.uint8)


def _framed(a):
    """The leftover fault: head small inside a thin bright frame."""
    out = np.zeros_like(a)
    out[24:104, 24:104] = np.asarray(Image.fromarray(a).resize((80, 80)))
    out[2, 2:-2] = out[-3, 2:-2] = out[2:-2, 2] = out[2:-2, -3] = 160
    return out


def test_flips_match_audit_variants():
    a = _blob(3)
    for k in range(8):
        assert (C.flips(torch.from_numpy(a.copy())[None], k)[0].numpy() == dihedral(a, k)).all()


def test_tight_view_removes_a_frame():
    a = _scan(1)
    t = C.tight_view(_framed(a)).astype(float)
    ref = C.tight_view(a).astype(float)
    assert np.corrcoef(t.ravel(), ref.ravel())[0, 1] > 0.97


def test_copies_are_found_and_other_scans_are_not():
    base = [_scan(s) for s in range(20)]
    X = np.stack(base + [dihedral(base[0], 5), (base[1] * 0.6).astype(np.uint8), _framed(base[2])])
    views = [C.rank_descriptors(C.rank_maps(v), "cpu") for v in (X, np.stack([C.tight_view(a) for a in X]))]
    sim = C.best_similarity(views)
    assert min(sim[0, 20], sim[1, 21], sim[2, 22]) > 0.82
    patient = np.array([f"p{k}" for k in range(20)] + ["p0", "p1", "p2"])
    thr, best = C.patient_threshold(sim, patient)
    assert best.max() < 0.80
    unit = np.array([f"u{k:02d}" for k in range(23)])
    links = C.new_links({"rank": sim}, {"rank": thr}, unit)
    assert {(0, 20), (1, 21), (2, 22)} <= set(zip(links.i, links.j))
    assert C.best_similarity(views[:1])[2, 22] < sim[2, 22]      # the second view is what finds the framed copy


def test_two_different_heads_in_the_same_frame_do_not_match():
    X = np.stack([_framed(_scan(1)), _framed(_scan(2))])
    r = [C.rank_descriptors(C.rank_maps(v), "cpu") for v in (X, np.stack([C.tight_view(a) for a in X]))]
    assert C.best_similarity(r[:1])[0, 1] > 0.7 > C.best_similarity(r)[0, 1]


def test_resolve_joins_same_class_and_handles_label_conflicts():
    import pandas as pd
    links = pd.DataFrame({"i": [0, 2, 4], "j": [1, 3, 5]})
    label = np.array(["notumor", "notumor", "notumor", "pituitary", "glioma", "meningioma"])
    patient = np.array(["", "", "", "7", "1", "2"])
    unit = np.array(list("abcdef"))
    new, drop = C.resolve(links, label, patient, unit)
    assert new[0] == new[1] and len(set(new)) == 5
    assert drop == {2}


def test_thresholds_rise_when_a_unit_gets_too_large():
    import pandas as pd
    n = 20
    label, patient, unit = np.array(["glioma"] * n), np.array([""] * n), np.array([f"u{k:02d}" for k in range(n)])
    links = pd.DataFrame({"i": range(n - 1), "j": range(1, n), "rank": [0.90] * (n - 2) + [0.96]})
    new, _, used, thr, share = C.rebuild_units(links, {"rank": 0.90}, label, patient, unit, 0.15)
    assert thr["rank"] == 0.91 and len(used) == 1 and share == 0.10


def test_excluded_images_keep_their_row_but_no_role():
    from btgate.data.folds import Run, check, nested_folds
    from test_folds_paired import _index
    idx = _index()
    f = C.folds_with_exclusions(idx, idx.unit.to_numpy(), {0, 7}, lambda d: nested_folds(d, 5, 5, 0.12, 1))
    assert f.relpath.tolist() == idx.relpath.tolist() and (f.outer == -1).sum() == 2
    check(f[f.outer >= 0], 5, 5)
    r = Run.load(f, 0, 0, sorted(f.label.unique()))
    used = np.concatenate(list(r.rows.values()))
    assert not {0, 7} & set(used) and len(used) == len(f) - 2
