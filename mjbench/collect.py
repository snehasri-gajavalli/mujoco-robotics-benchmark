"""Automated trajectory collection: tasks x controllers x seeds x episodes."""
from __future__ import annotations

import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from mjbench import schema as S
from mjbench.rollout import run_episode

FLOAT_FORMAT = "%.6g"


def episode_id(task: str, controller: str, seed: int, ep: int) -> str:
    return f"{task}-{controller}-s{seed}-e{ep:02d}"


def _job(args):
    task, controller, seed, ep, rel, params = args
    arr, meta = run_episode(task, controller, seed, ep, rel, params)
    meta["episode_id"] = episode_id(task, controller, seed, ep)
    return arr, meta


def collect_dataset(params: dict, rel: dict, tasks=None, controllers=None, seeds=None,
                    episodes_per_seed=None, workers: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = params["global"]
    tasks = tasks or g["tasks"]
    controllers = controllers or g["controllers"]
    seeds = g["seeds"] if seeds is None else seeds
    n_ep = rel["episodes_per_seed"] if episodes_per_seed is None else episodes_per_seed
    jobs = [(t, c, s, e, rel, params) for t, c, s, e in itertools.product(tasks, controllers, seeds, range(n_ep))]
    if workers > 1:
        with Pool(workers) as pool:
            results = pool.map(_job, jobs, chunksize=4)
    else:
        results = [_job(j) for j in jobs]

    traj_parts, metas = [], []
    for arr, meta in results:
        part = pd.DataFrame(arr, columns=[c for c in S.TRAJ_COLUMNS if c != "episode_id"])
        part.insert(0, "episode_id", meta["episode_id"])
        traj_parts.append(part)
        metas.append(meta)
    traj = pd.concat(traj_parts, ignore_index=True)
    traj["step"] = traj["step"].astype(int)
    eps = pd.DataFrame(metas)[S.EPISODE_COLUMNS]
    return traj, eps


def write_dataset(traj: pd.DataFrame, eps: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    traj.to_csv(out_dir / "trajectories.csv", index=False, float_format=FLOAT_FORMAT)
    eps.to_csv(out_dir / "episodes.csv", index=False, float_format=FLOAT_FORMAT)
