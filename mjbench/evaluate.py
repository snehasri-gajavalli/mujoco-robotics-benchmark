"""Performance evaluation computed purely from a dataset snapshot.

Success rate, execution time and trajectory error are derived from the logged trajectories +
episode scene metadata, so every number is traceable to an exact dataset version (the snapshot
checksums are stamped onto every result row).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mjbench import schema as S
from mjbench import tasks as T
from mjbench.release import load_dataset, snapshot_link


def _seg_dist(points: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Distance from each point to the polyline `path` (m+1 vertices)."""
    best = np.full(len(points), np.inf)
    for a, b in zip(path[:-1], path[1:]):
        ab = b - a
        denom = float(ab @ ab)
        t = np.zeros(len(points)) if denom < 1e-12 else np.clip(((points - a) @ ab) / denom, 0, 1)
        best = np.minimum(best, np.linalg.norm(points - (a + t[:, None] * ab), axis=1))
    return best


def _success_series(task: str, scene: dict, ee, obj, grip):
    """Return (success boolean per step, error per step)."""
    if task == "reach":
        d = np.linalg.norm(ee - np.array(scene["target"]), axis=1)
        return d < T.REACH_TOL, d
    if task == "push":
        d = np.linalg.norm(obj[:, :2] - np.array(scene["goal"])[:2], axis=1)
        return d < T.PUSH_TOL, d
    d = np.linalg.norm(obj[:, :2] - np.array(scene["target"])[:2], axis=1)
    return (d < T.PLACE_TOL) & (obj[:, 2] < 0.03) & (grip < 0.5), d


def episode_metrics(traj: pd.DataFrame, eps: pd.DataFrame) -> pd.DataFrame:
    groups = traj.groupby("episode_id", sort=False).indices
    rows = []
    for e in eps.itertuples(index=False):
        sub = traj.iloc[groups[e.episode_id]]
        ee, obj = sub[S.EE_COLS].to_numpy(), sub[S.OBJ_COLS].to_numpy()
        t, grip = sub["t"].to_numpy(), sub["grip"].to_numpy()
        ok, err = _success_series(e.task, json.loads(e.scene), ee, obj, grip)
        success = bool(ok[-1])
        tts = np.nan
        if success:
            bad = np.flatnonzero(~ok)
            tts = float(t[bad[-1] + 1]) if len(bad) else float(t[0])   # first step after which success holds
        wps = [w["pos"] for w in json.loads(e.waypoints)]
        ref = T.reference_path(ee[0], [T.Waypoint(p) for p in wps])
        rmse = float(np.sqrt(np.mean(_seg_dist(ee, ref) ** 2)))
        rows.append({
            "episode_id": e.episode_id, "task": e.task, "controller": e.controller, "seed": e.seed,
            "episode_index": e.episode_index, "success": success, "time_to_success_s": tts,
            "final_error_m": float(err[-1]), "traj_rmse_m": rmse, "duration_s": float(t[-1]), "n_steps": len(sub),
        })
    return pd.DataFrame(rows)


def summarize(em: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (task, ctrl), g in em.groupby(["task", "controller"], sort=False):
        per_seed = g.groupby("seed")["success"].mean()
        out.append({
            "task": task, "controller": ctrl, "n_episodes": len(g), "n_seeds": g["seed"].nunique(),
            "success_rate": g["success"].mean(),
            "success_rate_seed_std": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0,
            "time_to_success_s_mean": g["time_to_success_s"].mean(),
            "traj_rmse_m_mean": g["traj_rmse_m"].mean(),
            "final_error_m_mean": g["final_error_m"].mean(),
        })
    return pd.DataFrame(out)


def run_evaluation(data_path: Path, out_dir: Path) -> dict:
    traj, eps = load_dataset(data_path)
    link = snapshot_link(data_path)
    em = episode_metrics(traj, eps)
    summary = summarize(em)
    backend = ",".join(sorted(eps["backend"].unique()))
    for df in (em, summary):
        for k, v in link.items():
            df[k] = v
        df["backend"] = backend
    out_dir.mkdir(parents=True, exist_ok=True)
    em.to_csv(out_dir / "episode_metrics.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    metrics = {
        "dataset_version": link["dataset_version"],
        "dataset_snapshot_id": link["dataset_snapshot_id"],
        "n_episodes": int(len(em)),
        "overall_success_rate": float(em["success"].mean()),
    }
    for r in summary.itertuples(index=False):
        metrics[f"{r.task}.{r.controller}.success_rate"] = float(r.success_rate)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics
