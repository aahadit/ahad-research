"""Measure training throughput on random tensors, to replace the plan's GPU-hour estimate."""

import time

import torch
import torch.nn as nn

from btgate.models.members import build_member


def training_throughput(
    name: str, batch_size: int = 32, image_size: int = 224, warmup: int = 5, steps: int = 30
) -> dict:
    """Images per second for full fine-tuning (all layers trainable, AMP, channels_last)."""
    device = "cuda"
    net = build_member(name).to(device).to(memory_format=torch.channels_last)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.CrossEntropyLoss()
    x = torch.randn(batch_size, 3, image_size, image_size, device=device).to(
        memory_format=torch.channels_last
    )
    y = torch.randint(0, 4, (batch_size,), device=device)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_fn(net(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    result = {
        "member": name,
        "batch_size": batch_size,
        "images_per_second": steps * batch_size / seconds,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    del net, opt
    torch.cuda.empty_cache()
    return result


def budget_from_throughput(
    images_per_second: float,
    train_images: int = 4500,
    eval_images: int = 1700,
    epochs: int = 28,
    eval_speedup: float = 3.0,
) -> float:
    """Minutes for one fine-tuning run.

    Training passes over train_images per epoch; evaluation (inner validation, held-out fold,
    test, external) is forward-only, assumed eval_speedup times faster. Data loading is not
    included, so treat the result as a lower bound until Phase 5 measures real runs.
    """
    train_s = epochs * train_images / images_per_second
    eval_s = epochs * eval_images / (images_per_second * eval_speedup)
    return (train_s + eval_s) / 60
