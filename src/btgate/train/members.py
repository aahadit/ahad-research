"""Fine-tune one member network for one run of the nested cross-validation.

All images sit on the GPU as uint8 and are augmented there, so there is no data-loading delay.
A finished run has a DONE file and is skipped; an interrupted run starts again from its beginning
(a run takes minutes). Labels of the round's test images are never available here: they arrive as
-1 (see data/folds.py), and only their logits are saved.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from btgate.data.folds import Run
from btgate.models.members import build_member
from btgate.utils.seed import set_seed

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BACKBONE_TAIL = {   # "last two stages"
    "resnet101": ("layer3.", "layer4."),
    "densenet169": ("features.denseblock3.", "features.transition3.", "features.denseblock4.", "features.norm5."),
}
HEAD = {"resnet101": "fc.", "densenet169": "classifier."}


def warp(x: torch.Tensor, size: int, aug: dict | None, g: torch.Generator | None) -> torch.Tensor:
    """uint8 (N, H, H) -> normalised float (N, 3, size, size), augmented when `aug` is given."""
    n, dev = len(x), x.device
    x = x[:, None].float() / 255
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    if aug:
        u = lambda a, b: a + (b - a) * torch.rand(n, device=dev, generator=g)
        side = u(*aug["area"]).sqrt()
        ang = u(-aug["rotation_deg"], aug["rotation_deg"]) * math.pi / 180
        flip = torch.where(u(0, 1) < aug["flip"], -1.0, 1.0)
        theta[:, 0, 0], theta[:, 0, 1] = side * ang.cos() * flip, -side * ang.sin()
        theta[:, 1, 0], theta[:, 1, 1] = side * ang.sin() * flip, side * ang.cos()
        theta[:, 0, 2], theta[:, 1, 2] = (1 - side) * u(-1, 1), (1 - side) * u(-1, 1)
    x = F.grid_sample(x, F.affine_grid(theta, (n, 1, size, size), align_corners=False),
                      mode="bilinear", padding_mode="zeros", align_corners=False)
    if aug:
        c = u(1 - aug["contrast"], 1 + aug["contrast"])[:, None, None, None]
        b = u(1 - aug["brightness"], 1 + aug["brightness"])[:, None, None, None]
        m = x.mean((1, 2, 3), keepdim=True)
        x = (((x - m) * c + m) * b).clamp(0, 1)
    mean, std = (torch.tensor(v, device=dev)[None, :, None, None] for v in (MEAN, STD))
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def set_stage(net: nn.Module, name: str, stage: int) -> None:
    """Stage 1 trains the head; stage 2 also the last two backbone stages. Frozen batch-norm layers
    keep their ImageNet statistics."""
    active = (HEAD[name],) + (BACKBONE_TAIL[name] if stage == 2 else ())
    for k, p in net.named_parameters():
        p.requires_grad = k.startswith(active)
    net.train()
    for k, m in net.named_modules():
        if isinstance(m, nn.BatchNorm2d) and not (k + ".").startswith(active):
            m.eval()


@torch.no_grad()
def predict(net: nn.Module, X: torch.Tensor, rows: np.ndarray, size: int, batch: int = 128) -> np.ndarray:
    net.eval()
    out = []
    for s in range(0, len(rows), batch):
        x = warp(X[torch.as_tensor(rows[s:s + batch], device=X.device)], size, None, None)
        with torch.autocast(X.device.type, dtype=torch.float16, enabled=X.is_cuda):
            z = net(x)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def nll(logits: np.ndarray, y: np.ndarray) -> float:
    return float(F.cross_entropy(torch.from_numpy(logits).double(), torch.from_numpy(y)))


def run_dir(root: Path, member: str, outer: int, inner: int, lr: float) -> Path:
    return Path(root) / member / f"round{outer}" / f"inner{inner}_lr{lr:g}"


def train_run(X: torch.Tensor, run: Run, member: str, lr: float, cfg: dict, out: Path,
              pretrained: bool = True, log=print, info: dict | None = None) -> dict:
    """Train, save logits / curve / metrics (and weights if asked), return the metrics."""
    out = Path(out)
    if (out / "DONE").exists():
        return json.loads((out / "metrics.json").read_text())
    if out.exists():
        shutil.rmtree(out)                      # leftovers of an interrupted run
    dev, t0 = X.device, time.time()
    seed = 10_000 * (run.outer + 1) + 100 * run.inner + cfg["members"].index(member)
    set_seed(seed, deterministic=True)
    g = torch.Generator(dev).manual_seed(seed)
    order = np.random.default_rng(seed)
    y = torch.as_tensor(run.labels, device=dev)
    tr, va = run.rows["train"], run.rows["val"]
    assert (run.labels[tr] >= 0).all() and (run.labels[va] >= 0).all()

    net = build_member(member, pretrained).to(dev).to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler(dev.type, enabled=X.is_cuda)
    curve, best = [], {"val_loss": np.inf}

    def epoch(stage: int, opt, sched=None) -> float:
        set_stage(net, member, stage)
        total, perm = 0.0, order.permutation(tr)
        n = len(perm) - (1 if len(perm) % cfg["batch_size"] == 1 else 0)   # batch norm needs 2 images
        for s in range(0, n, cfg["batch_size"]):
            idx = torch.as_tensor(perm[s:min(n, s + cfg["batch_size"])], device=dev)
            x = warp(X[idx], cfg["input_size"], cfg["augment"], g)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=X.is_cuda):
                loss = F.cross_entropy(net(x).float(), y[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched:
                sched.step()
            total += loss.detach() * len(idx)
        total = float(total) / n
        if not math.isfinite(total):
            raise RuntimeError(f"{member} round {run.outer} inner {run.inner}: training loss is not finite")
        return total

    def validate(stage: int, ep: int, train_loss: float) -> float:
        z = predict(net, X, va, cfg["input_size"])
        v = nll(z, run.labels[va])
        curve.append({"stage": stage, "epoch": ep, "train_loss": round(train_loss, 5), "val_loss": round(v, 5),
                      "val_accuracy": round(float((z.argmax(1) == run.labels[va]).mean()), 4),
                      "seconds": round(time.time() - t0, 1)})
        return v

    set_stage(net, member, 1)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=cfg["head_lr"],
                            weight_decay=cfg["weight_decay"])
    for ep in range(cfg["stage1_epochs"]):
        validate(1, ep + 1, epoch(1, opt))

    set_stage(net, member, 2)
    head = [p for k, p in net.named_parameters() if p.requires_grad and k.startswith(HEAD[member])]
    tail = [p for k, p in net.named_parameters() if p.requires_grad and not k.startswith(HEAD[member])]
    opt = torch.optim.AdamW([{"params": tail, "lr": lr}, {"params": head, "lr": cfg["head_lr"]}],
                            weight_decay=cfg["weight_decay"])
    steps = cfg["stage2_epochs"] * math.ceil(len(tr) / cfg["batch_size"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    state = None
    for ep in range(cfg["stage2_epochs"]):
        v = validate(2, ep + 1, epoch(2, opt, sched))
        if v < best["val_loss"]:
            best = {"val_loss": v, "epoch": ep + 1, "val_accuracy": curve[-1]["val_accuracy"]}
            state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        elif ep + 1 - best["epoch"] >= cfg["patience"]:
            break
    if state is None:
        raise RuntimeError(f"{member} round {run.outer} inner {run.inner}: validation loss was never finite")
    net.load_state_dict(state)

    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "logits.npz", **{f"{r}_{k}": v for r in ("val", "heldout", "test")
                                    for k, v in (("rows", run.rows[r]),
                                                 ("logits", predict(net, X, run.rows[r], cfg["input_size"])))})
    if run.inner == cfg["keep_weights_of_inner"]:
        torch.save({k: (t.half() if t.is_floating_point() else t).cpu() for k, t in state.items()}, out / "weights_fp16.pt")
    pd.DataFrame(curve).to_csv(out / "curve.csv", index=False)
    metrics = {"member": member, "outer": run.outer, "inner": run.inner, "backbone_lr": lr, "seed": seed,
               "best_epoch": best["epoch"], "epochs_run": curve[-1]["epoch"], "val_loss": round(best["val_loss"], 5),
               "val_accuracy": best["val_accuracy"], "minutes": round((time.time() - t0) / 60, 2), **(info or {})}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "DONE").write_text("")
    log(f"{member:12s} round {run.outer} inner {run.inner} lr {lr:g}: best epoch {best['epoch']}/{curve[-1]['epoch']}, "
        f"val loss {best['val_loss']:.4f}, val acc {best['val_accuracy']:.3f}, {metrics['minutes']:.1f} min")
    del net, opt, state
    if X.is_cuda:
        torch.cuda.empty_cache()
    return metrics


def chosen_lr(tuning: list[dict]) -> float:
    """Lowest validation loss; ties go to the smaller learning rate."""
    return min(tuning, key=lambda m: (m["val_loss"], m["backbone_lr"]))["backbone_lr"]


def train_all(X: torch.Tensor, folds: pd.DataFrame, classes: list[str], cfg: dict, root: Path,
              k_outer: int, k_inner: int, **kw) -> pd.DataFrame:
    """Every run of the plan, round by round. Safe to call again after an interruption."""
    rows = []
    for o in range(k_outer):
        for member in cfg["members"]:
            go = lambda i, lr: train_run(X, Run.load(folds, o, i, classes), member, lr, cfg,
                                         run_dir(root, member, o, i, lr), **kw)
            tuning = [go(0, lr) for lr in cfg["backbone_lr_grid"]]
            lr = chosen_lr(tuning)
            for other in cfg["backbone_lr_grid"]:
                if other != lr:                 # weights of the rejected setting are never used
                    (run_dir(root, member, o, 0, other) / "weights_fp16.pt").unlink(missing_ok=True)
            runs = [m for m in tuning if m["backbone_lr"] == lr] + [go(i, lr) for i in range(1, k_inner)]
            rows += [{**m, "used": True} for m in runs]
            rows += [{**m, "used": False} for m in tuning if m["backbone_lr"] != lr]
    return pd.DataFrame(rows)
