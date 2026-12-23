
import numpy as np
import pandas as pd
import torch

from btgate.data.folds import Run, nested_folds
from btgate.models.members import build_member
from btgate.train import members as T

CFG = {"members": ["resnet101", "densenet169"], "backbone_lr_grid": [1e-4, 3e-4], "head_lr": 1e-3,
       "weight_decay": 1e-4, "batch_size": 8, "input_size": 64, "stage1_epochs": 1, "stage2_epochs": 2, "patience": 5,
       "augment": {"area": [0.85, 1.0], "rotation_deg": 10, "flip": 0.5, "brightness": 0.1, "contrast": 0.1},
       "keep_weights_of_inner": 0}
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def test_warp_without_augmentation_is_a_plain_resize():
    x = torch.randint(0, 256, (2, 256, 256), dtype=torch.uint8)
    x = torch.nn.functional.avg_pool2d(x[:, None].float(), 9, 1, 4)[:, 0].byte()
    z = T.warp(x, 224, None, None)
    ref = torch.nn.functional.interpolate(x[:, None].float() / 255, (224, 224), mode="bilinear", align_corners=False)
    assert torch.allclose(z[:, :1] * 0.229 + 0.485, ref, atol=1e-3)


def test_augmentation_moves_little_and_stays_in_range():
    yy, xx = np.mgrid[:128, :128]
    disc = torch.from_numpy((((yy - 64) ** 2 + (xx - 64) ** 2 < 50 ** 2) * 200).astype(np.uint8))[None].repeat(16, 1, 1)
    z = T.warp(disc, 128, CFG["augment"], torch.Generator().manual_seed(0))[:, 0] * 0.229 + 0.485
    area = (z > 0.3).float().mean((1, 2))
    base = (disc[0] > 0).float().mean()
    assert z.min() > -1e-3 and z.max() < 1 + 1e-3
    assert (area > base * 0.98).all() and (area < base * 1.25).all()
    assert z.std(0).max() > 0.05


def test_stages_train_the_right_layers():
    for m in CFG["members"]:
        net = build_member(m, pretrained=False)
        T.set_stage(net, m, 1)
        assert {k.split(".")[0] for k, p in net.named_parameters() if p.requires_grad} == {T.HEAD[m][:-1]}
        n1 = sum(p.numel() for p in net.parameters() if p.requires_grad)
        T.set_stage(net, m, 2)
        n2 = sum(p.numel() for p in net.parameters() if p.requires_grad)
        total = sum(p.numel() for p in net.parameters())
        assert n1 < n2 < total
        first_bn = next(x for x in net.modules() if isinstance(x, torch.nn.BatchNorm2d))
        assert not first_bn.training


def test_run_saves_logits_hides_test_labels_and_resumes(tmp_path):
    rng = np.random.default_rng(0)
    rows = [(f"{c}{u}_{j}", c, f"{c}{u}", "figshare") for c in CLASSES for u in range(12) for j in range(2)]
    folds = nested_folds(pd.DataFrame(rows, columns=["relpath", "label", "unit", "source"]), 5, 3, 0.2, 0)
    X = torch.from_numpy(rng.integers(0, 60, (len(folds), 64, 64), dtype=np.uint8))
    run = Run.load(folds, 1, 0, CLASSES)
    seen = []
    m = T.train_run(X, run, "resnet101", 1e-4, CFG, tmp_path / "a", pretrained=False, log=seen.append)
    z = np.load(tmp_path / "a" / "logits.npz")
    assert z["test_logits"].shape == (len(run.rows["test"]), 4) and np.isfinite(z["test_logits"]).all()
    assert (z["heldout_rows"] == run.rows["heldout"]).all()
    assert (tmp_path / "a" / "weights_fp16.pt").exists()
    again = T.train_run(X, run, "resnet101", 1e-4, CFG, tmp_path / "a", pretrained=False, log=seen.append)
    assert again == m and len(seen) == 1
    same = T.train_run(X, run, "resnet101", 1e-4, CFG, tmp_path / "b", pretrained=False, log=seen.append)
    assert same["val_loss"] == m["val_loss"]


def test_chosen_lr():
    assert T.chosen_lr([{"val_loss": 0.2, "backbone_lr": 1e-4}, {"val_loss": 0.1, "backbone_lr": 3e-4}]) == 3e-4
    assert T.chosen_lr([{"val_loss": 0.1, "backbone_lr": 3e-4}, {"val_loss": 0.1, "backbone_lr": 1e-4}]) == 1e-4
