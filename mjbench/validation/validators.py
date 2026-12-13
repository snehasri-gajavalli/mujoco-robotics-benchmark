"""Dataset integrity checks (15). Each returns a CheckResult; a crash inside a check counts as a failure.

`validate(traj, eps, vcfg)` runs all of them. `vcfg` = params["validation"] + {"control_dt": ...,
"tasks": [...], "controllers": [...]}.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from mjbench import kinematics as K
from mjbench import schema as S
from mjbench import tasks as T


@dataclass
class CheckResult:
    name: str
    passed: bool
    violations: int = 0
    detail: str = ""


def validation_cfg(params: dict) -> dict:
    v = dict(params["validation"])
    v["control_dt"] = params["sim"]["timestep"] * params["sim"]["frame_skip"]
    v["tasks"] = params["global"]["tasks"]
    v["controllers"] = params["global"]["controllers"]
    return v


def _result(name: str, n_bad: int, detail: str = "") -> CheckResult:
    return CheckResult(name, n_bad == 0, int(n_bad), detail if n_bad else "")


def _groups(df: pd.DataFrame) -> dict:
    return df.groupby("episode_id", sort=False).indices


# 1 ------------------------------------------------------------------------------------
def required_columns(df, eps, c):
    miss = [x for x in S.TRAJ_COLUMNS if x not in df.columns] + [x for x in S.EPISODE_COLUMNS if x not in eps.columns]
    return _result("required_columns", len(miss), f"missing columns: {miss}")


# 2 ------------------------------------------------------------------------------------
def no_missing_values(df, eps, c):
    n = int(df.isna().sum().sum() + eps.isna().sum().sum())
    return _result("no_missing_values", n, f"{n} null cells")


# 3 ------------------------------------------------------------------------------------
def numeric_dtypes(df, eps, c):
    bad = [x for x in S.TRAJ_NUMERIC if not pd.api.types.is_numeric_dtype(df[x])]
    return _result("numeric_dtypes", len(bad), f"non-numeric columns: {bad}")


# 4 ------------------------------------------------------------------------------------
def finite_values(df, eps, c):
    arr = df[S.TRAJ_NUMERIC].to_numpy(dtype=float)
    n = int((~np.isfinite(arr)).sum())
    return _result("finite_values", n, f"{n} NaN/inf cells")


# 5 ------------------------------------------------------------------------------------
def step_index_contiguous(df, eps, c):
    bad = sum(not np.array_equal(df["step"].to_numpy()[ix], np.arange(len(ix))) for ix in _groups(df).values())
    return _result("step_index_contiguous", bad, f"{bad} episodes with gaps/reordering in `step`")


# 6 ------------------------------------------------------------------------------------
def timestamps_valid(df, eps, c):
    t = df["t"].to_numpy(float)
    t_max = max(s.max_steps for s in T.TASKS.values()) * c["control_dt"] * 1.01
    bad = 0
    for ix in _groups(df).values():
        te = t[ix]
        if not (np.isfinite(te).all() and abs(te[0]) < 1e-6 and (np.diff(te) > 0).all() and te.min() >= 0 and te.max() <= t_max):
            bad += 1
    return _result("timestamps_valid", bad, f"{bad} episodes with negative/duplicate/non-monotonic/out-of-range timestamps")


# 7 ------------------------------------------------------------------------------------
def sampling_rate(df, eps, c):
    t, dt, bad = df["t"].to_numpy(float), c["control_dt"], 0
    for ix in _groups(df).values():
        d = np.diff(t[ix])
        if len(d) == 0:
            continue
        if abs(np.median(d) - dt) / dt > c["dt_rel_tol"] or np.max(np.abs(d - dt)) / dt > c["dt_max_rel_dev"]:
            bad += 1
    return _result("sampling_rate", bad, f"{bad} episodes deviate from the nominal {1 / dt:.0f} Hz")


# 8 ------------------------------------------------------------------------------------
def joint_position_limits(df, eps, c):
    q, tol = df[S.Q_COLS].to_numpy(float), c["joint_limit_tol"]
    n = int(((q < K.JOINT_LO - tol) | (q > K.JOINT_HI + tol)).any(axis=1).sum())
    return _result("joint_position_limits", n, f"{n} rows outside joint limits")


# 9 ------------------------------------------------------------------------------------
def joint_velocity_bounds(df, eps, c):
    n = int((np.abs(df[S.QD_COLS].to_numpy(float)) > c["max_joint_speed"]).any(axis=1).sum())
    return _result("joint_velocity_bounds", n, f"{n} rows exceed {c['max_joint_speed']} rad/s")


# 10 -----------------------------------------------------------------------------------
def velocity_consistency(df, eps, c):
    q, qd, dt, bad = df[S.Q_COLS].to_numpy(float), df[S.QD_COLS].to_numpy(float), c["control_dt"], 0
    for ix in _groups(df).values():
        if len(ix) < 3:
            continue
        fd = (q[ix][2:] - q[ix][:-2]) / (2 * dt)
        if np.median(np.abs(qd[ix][1:-1] - fd)) > c["vel_consistency_tol"]:
            bad += 1
    return _result("velocity_consistency", bad, f"{bad} episodes where qd disagrees with d(q)/dt (unit/scale error?)")


# 11 -----------------------------------------------------------------------------------
def action_bounds(df, eps, c):
    a, g, tol = df[S.A_COLS].to_numpy(float), df["grip"].to_numpy(float), c["joint_limit_tol"]
    n = int(((a < K.JOINT_LO - tol) | (a > K.JOINT_HI + tol)).any(axis=1).sum() + (np.abs(g * (g - 1)) > 1e-6).sum())
    return _result("action_bounds", n, f"{n} rows with actions outside actuator range / non-binary grip")


# 12 -----------------------------------------------------------------------------------
def ee_fk_consistency(df, eps, c):
    ee, _ = K.fk_ee_batch(df[S.Q_COLS].to_numpy(float))
    err = np.linalg.norm(ee - df[S.EE_COLS].to_numpy(float), axis=1)
    n = int((err > c["fk_tol"]).sum())
    return _result("ee_fk_consistency", n, f"{n} rows where logged ee != FK(q) (max {np.nanmax(err):.3g} m)")


# 13 -----------------------------------------------------------------------------------
def workspace_bounds(df, eps, c):
    ee, ob = df[S.EE_COLS].to_numpy(float), df[S.OBJ_COLS].to_numpy(float)
    lo_e, hi_e = np.array([-0.2, -0.7, -0.01]), np.array([0.9, 0.7, 0.8])
    lo_o, hi_o = np.array([0.0, -0.7, 0.01]), np.array([1.0, 0.7, 0.7])
    n = int((((ee < lo_e) | (ee > hi_e)).any(axis=1) | ((ob < lo_o) | (ob > hi_o)).any(axis=1)).sum())
    return _result("workspace_bounds", n, f"{n} rows outside the workspace box (wrong length unit?)")


def _within_episode_steps(df):
    ids = df["episode_id"].to_numpy()
    return ids[1:] == ids[:-1]


# 14 -----------------------------------------------------------------------------------
def state_continuity(df, eps, c):
    q = df[S.Q_COLS].to_numpy(float)
    same = _within_episode_steps(df)
    jump = np.abs(np.diff(q, axis=0)).max(axis=1)
    n = int(((jump > c["max_joint_speed"] * c["control_dt"] * 1.2) & same).sum())
    return _result("state_continuity", n, f"{n} implausible joint jumps between consecutive samples")


# 15 -----------------------------------------------------------------------------------
def object_continuity(df, eps, c):
    ob = df[S.OBJ_COLS].to_numpy(float)
    same = _within_episode_steps(df)
    jump = np.linalg.norm(np.diff(ob, axis=0), axis=1)
    n = int(((jump > c["obj_jump_tol"]) & same).sum())
    return _result("object_continuity", n, f"{n} object teleports between consecutive samples")


# 16 -----------------------------------------------------------------------------------
def episode_metadata_consistency(df, eps, c):
    problems = 0
    if eps["episode_id"].duplicated().any():
        problems += 1
    counts = df.groupby("episode_id", sort=False).size()
    if set(counts.index) != set(eps["episode_id"]):
        problems += 1
    else:
        problems += int((counts.reindex(eps["episode_id"]).to_numpy() != eps["n_steps"].to_numpy()).sum())
    problems += int((~np.isclose(eps["dt"].astype(float), c["control_dt"])).sum())
    problems += int((~eps["task"].isin(c["tasks"])).sum() + (~eps["controller"].isin(c["controllers"])).sum())
    return _result("episode_metadata_consistency", problems, f"{problems} metadata inconsistencies")


CHECKS: list[Callable] = [
    required_columns, no_missing_values, numeric_dtypes, finite_values, step_index_contiguous,
    timestamps_valid, sampling_rate, joint_position_limits, joint_velocity_bounds, velocity_consistency,
    action_bounds, ee_fk_consistency, workspace_bounds, state_continuity, object_continuity,
    episode_metadata_consistency,
]


def validate(df: pd.DataFrame, eps: pd.DataFrame, vcfg: dict) -> list[CheckResult]:
    results = []
    for chk in CHECKS:
        name = chk.__name__
        try:
            with np.errstate(invalid="ignore", over="ignore"):
                results.append(chk(df, eps, vcfg))
        except Exception as exc:  # corrupted data may break a check outright -> that is a detection
            results.append(CheckResult(name, False, -1, f"check raised {type(exc).__name__}: {exc}"))
    return results


def failed(results: list[CheckResult]) -> list[str]:
    return [r.name for r in results if not r.passed]
