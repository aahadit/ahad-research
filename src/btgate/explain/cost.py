"""Computing cost of the members at prediction time."""
from __future__ import annotations

import time

import numpy as np
import torch

from btgate.models.members import build_member, count_parameters


def member_cost(name: str, device, size: int = 224, repeats: int = 100, batch: int = 32) -> dict:
    from torch.utils.flop_counter import FlopCounterMode
    cuda = torch.device(device).type == "cuda"
    net = build_member(name, pretrained=False).to(device).to(memory_format=torch.channels_last).eval()
    make = lambda n: torch.randn(n, 3, size, size, device=device).contiguous(memory_format=torch.channels_last)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(make(1))

    def clock(n, reps):
        x, t = make(n), []
        with torch.no_grad(), torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=cuda):
            for r in range(reps + 10):
                if cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                net(x)
                if cuda:
                    torch.cuda.synchronize()
                t.append(time.perf_counter() - t0)
        return float(np.median(t[10:]))
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    one, many = clock(1, repeats), clock(batch, max(3, repeats // 5))
    return {"parameters_million": count_parameters(net)[0] / 1e6, "gmacs": fc.get_total_flops() / 2e9,
            "ms_per_image_alone": one * 1e3, "images_per_second": batch / many,
            "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else float("nan")}
