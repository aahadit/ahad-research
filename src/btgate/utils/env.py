"""Record the software and hardware environment of a run."""

import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import torch

PACKAGES = [
    "torch", "torchvision", "numpy", "pandas", "scikit-learn", "scipy",
    "statsmodels", "pillow", "opencv-python-headless", "imagehash", "kagglehub", "grad-cam",
]


def git_commit(repo_dir: str | Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def environment_report(repo_dir: str | Path) -> str:
    lines = [
        f"timestamp_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"git_commit: {git_commit(repo_dir)}",
        f"python: {platform.python_version()}",
        f"platform: {platform.platform()}",
        f"cuda_available: {torch.cuda.is_available()}",
    ]
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        lines += [
            f"gpu: {props.name}",
            f"gpu_memory_gb: {props.total_memory / 1e9:.1f}",
            f"cuda_version: {torch.version.cuda}",
            f"cudnn_version: {torch.backends.cudnn.version()}",
        ]
    for pkg in PACKAGES:
        try:
            lines.append(f"{pkg}: {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{pkg}: not installed")
    return "\n".join(lines)
