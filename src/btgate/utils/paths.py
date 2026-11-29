"""Load configs/paths.yaml and create the Drive folder layout."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_paths(config_file: str | Path = REPO_ROOT / "configs" / "paths.yaml") -> dict:
    """Return a dict of absolute Paths: drive_root, local_cache and one entry per subdir."""
    with open(config_file) as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["drive_root"])
    paths = {"drive_root": root, "local_cache": Path(cfg["local_cache"])}
    for name, sub in cfg["subdirs"].items():
        paths[name] = root / sub
    return paths


def make_dirs(paths: dict) -> None:
    """Create every folder in paths (no error if it already exists)."""
    for p in paths.values():
        Path(p).mkdir(parents=True, exist_ok=True)
