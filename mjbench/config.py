"""Parameter loading and project paths."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"


def load_params(path: Path | str | None = None) -> dict:
    with open(path or ROOT / "params.yaml") as f:
        return yaml.safe_load(f)


def release_cfg(params: dict, version: str) -> dict:
    if version not in params["releases"]:
        raise KeyError(f"unknown dataset version {version!r}; have {list(params['releases'])}")
    return params["releases"][version]
