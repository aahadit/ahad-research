import numpy as np
import torch

from btgate.data import headcrop
from btgate.data.audit import dihedral, thumbnail
from btgate.explain import gradcam as G
from btgate.explain import masks as K
from btgate.explain import overlap as O
from btgate.explain.cost import member_cost
from btgate.models.members import build_member


def _scan(h=300, w=260):
    """Head with an off-centre bright tumor and an ear, so that every flip and rotation differs."""
    y, x = np.mgrid[:h, :w]
    head = ((y - 150) / 120) ** 2 + ((x - 130) / 95) ** 2 < 1
    tumor = ((y - 95) / 22) ** 2 + ((x - 175) / 18) ** 2 < 1
    ear = (abs(y - 160) < 14) & (abs(x - 30) < 18)
    g = np.zeros((h, w)); g[head | ear] = 90; g[tumor] = 230
    return (g + np.random.default_rng(0).normal(0, 2, g.shape)).clip(0, 255).astype(np.uint8), tumor


def test_masks_follow_flips_rotation_scale_and_crop():
    slice_, tumor = _scan()                                       # plays the Figshare slice
    for k in range(8):
        kaggle = np.ascontiguousarray(K.undo_dihedral(slice_, k))  # so that dihedral(kaggle, k) = slice
        assert np.array_equal(dihedral(kaggle, k), slice_)
        from PIL import Image
        kaggle = np.asarray(Image.fromarray(kaggle).resize((kaggle.shape[1] * 3 // 2, kaggle.shape[0] * 3 // 2), Image.BILINEAR))
        got, r = K.best_variant(kaggle, thumbnail(slice_, 128))
        assert got == k and r > 0.95
        t = K.tumor_in_kaggle_frame(tumor, kaggle.shape, got)
        sq, head, tm = K.crop_like_image(kaggle, t)
        want = headcrop.crop_and_mask(kaggle)
        assert np.array_equal(sq, want[0]) and np.array_equal(head > 0, want[1])
        img, m = headcrop.preprocess(kaggle, 256)[0], K.fit_mask(tm, 256)
        bright = img > 200
        assert (m & bright).sum() / (m | bright).sum() > 0.9      # the mask sits on the bright tumor


def _hooked(net, name, x):
    """Independent Grad-CAM with hooks and a full forward pass."""
    layer = net.layer4 if name == "resnet101" else net.features
    keep = {}
    h = layer.register_forward_hook(lambda m, i, o: keep.update(A=o.clone()) or keep["A"])
    x = x.clone().requires_grad_()
    z = net(x)
    h.remove()
    A = keep["A"]
    g, = torch.autograd.grad(z.max(1).values.sum(), A)
    return torch.relu((g.mean((2, 3), keepdim=True) * torch.relu(A)).sum(1)), z


def test_grad_cam_matches_a_hook_version_and_randomising_changes_it():
    X = torch.randint(0, 255, (12, 256, 256), dtype=torch.uint8)
    rows = np.arange(12)
    for name in ("resnet101", "densenet169"):
        torch.manual_seed(0)
        net = build_member(name, pretrained=False).eval()
        x = G.warp(X[:2], 224, None, None)
        cam, z, t = G.grad_cam(net, name, x)
        ref, z2 = _hooked(net, name, x)
        assert cam.shape == (2, 7, 7) and torch.allclose(z, z2, atol=1e-4, rtol=1e-3)
        if name == "resnet101":
            assert torch.allclose(cam, ref.detach(), rtol=1e-2, atol=1e-6 + 1e-3 * float(ref.detach().max()))
        before = {k: v.clone() for k, v in net.state_dict().items()}
        G.randomise(net, name, "last_stage", X, rows, 224, 4, 2, seed=1)
        changed = {k for k, v in net.state_dict().items() if not torch.equal(v, before[k])}
        stage = G.LAST_STAGE[name] + (G.HEAD[name],)
        assert changed and all(k.startswith(stage) for k in changed)
        assert not any(m.training for m in net.modules())
        c, _ = G.cams(net, name, X, rows[:2], 224, 2, target=t.numpy())
        assert np.isfinite(c).all()


def test_overlap_scores():
    head = np.zeros((64, 64), bool); head[8:56, 8:56] = True
    tumor = np.zeros_like(head); tumor[10:20, 10:20] = True
    around = O.near(tumor, 2)
    assert around.sum() > 100
    s = O.tumor_scores(tumor.astype(float), tumor, head, around)
    assert s["hit"] == 1 and s["energy"] == 1 and abs(s["area"] - 100 / 48 ** 2) < 1e-12
    s = O.tumor_scores(head.astype(float), tumor, head, around)
    assert abs(s["energy"] - s["area"]) < 1e-12
    s = O.tumor_scores(np.zeros((64, 64)), tumor, head, around)
    assert s["empty"] == 1 and s["energy"] == s["area"]
    assert O.tumor_scores(O.centre_map(head, 0.25), tumor, head, around)["hit"] == 0
    assert O.outside_share(head.astype(float), head)[0] == 0
    a = np.random.default_rng(0).random((3, 7, 7))
    assert np.allclose(O.map_correlation(a, a), 1) and np.allclose(O.map_correlation(a, -a), -1)
    assert O.map_correlation(a, np.zeros_like(a)).sum() == 0


def test_cost_table():
    c = member_cost("resnet101", "cpu", repeats=1, batch=2)
    assert 42 < c["parameters_million"] < 45 and 7.5 < c["gmacs"] < 8.2
