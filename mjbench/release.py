"""Reproducible dataset releases: SHA-256 manifests, verification and result linkage.

DVC stores/caches the data (MD5 internally); the manifest written here is an independent,
human-readable, SHA-256 record that benchmark results point back to via ``snapshot_id``.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from mjbench import schema as S
from mjbench.config import DATA_DIR

DATA_FILES = ("trajectories.csv", "episodes.csv")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _software() -> dict:
    try:
        import mujoco
        mj = mujoco.__version__
    except ImportError:
        mj = None
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "mujoco": mj}


def _snapshot_id(files: dict, rel: dict) -> str:
    payload = json.dumps({"files": {k: v["sha256"] for k, v in sorted(files.items())}, "config": rel}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def write_manifest(out_dir: Path, version: str, rel: dict, params: dict, eps: pd.DataFrame, n_rows: int) -> dict:
    files = {}
    for name in DATA_FILES:
        p = out_dir / name
        files[name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    files["trajectories.csv"]["rows"] = int(n_rows)
    files["episodes.csv"]["rows"] = int(len(eps))
    manifest = {
        "version": version,
        "description": rel.get("description", ""),
        "snapshot_id": _snapshot_id(files, rel),
        "experiment": {
            "release_config": rel,
            "global": params["global"],
            "sim": params["sim"],
            "n_episodes": int(len(eps)),
            "n_steps_total": int(n_rows),
            "backends": sorted(eps["backend"].unique().tolist()),
        },
        "units": S.UNITS,
        "software": _software(),
        "files": files,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def load_manifest(out_dir: Path) -> dict:
    with open(out_dir / "manifest.json") as f:
        return json.load(f)


def verify(out_dir: Path) -> list[str]:
    """Recompute every checksum; return a list of problems (empty = snapshot intact)."""
    problems = []
    try:
        m = load_manifest(out_dir)
    except FileNotFoundError:
        return [f"{out_dir}/manifest.json missing"]
    for name, info in m["files"].items():
        p = out_dir / name
        if not p.exists():
            problems.append(f"{name}: missing")
        elif sha256_file(p) != info["sha256"]:
            problems.append(f"{name}: SHA-256 mismatch")
    if not problems and _snapshot_id(m["files"], m["experiment"]["release_config"]) != m["snapshot_id"]:
        problems.append("snapshot_id does not match file checksums + config")
    return problems


def data_dir(version: str, root: Path | None = None) -> Path:
    return (root or DATA_DIR) / version


def load_dataset(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(out_dir / "trajectories.csv"), pd.read_csv(out_dir / "episodes.csv")


def snapshot_link(out_dir: Path) -> dict:
    m = load_manifest(out_dir)
    return {
        "dataset_version": m["version"],
        "dataset_snapshot_id": m["snapshot_id"],
        "trajectories_sha256": m["files"]["trajectories.csv"]["sha256"],
        "episodes_sha256": m["files"]["episodes.csv"]["sha256"],
    }

