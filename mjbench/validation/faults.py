"""Deliberate data-fault injection used to measure how many corruptions the validators catch.

100 faults = 5 categories x 20 randomised variants each, applied one at a time to a clean copy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mjbench import schema as S
from mjbench.validation.validators import failed, validate

KINDS = ["missing_values", "nan_values", "invalid_timestamps", "sampling_rate", "unit_inconsistency"]


def _set_cell(df, row: int, col: str, value) -> None:
    """Assign one cell; an int column silently becomes float, as it would after a NaN in a real file."""
    if pd.api.types.is_integer_dtype(df[col]):
        df[col] = df[col].astype(float)
    df.iloc[row, df.columns.get_loc(col)] = value


def _episode_rows(df, rng):
    ids = df["episode_id"].dropna().unique()
    ep = rng.choice(ids)
    return ep, np.flatnonzero((df["episode_id"] == ep).to_numpy())


def _missing_values(df, rng):
    v = int(rng.integers(0, 4))
    if v == 0:   # null out a few cells
        for _ in range(int(rng.integers(1, 6))):
            _set_cell(df, int(rng.integers(len(df))), str(rng.choice(S.TRAJ_NUMERIC)), np.nan)
        return "null numeric cells"
    if v == 1:   # drop a required column
        return df.drop(columns=[rng.choice(S.TRAJ_COLUMNS)]), "dropped column"
    if v == 2:   # null identifier cells
        df["episode_id"] = df["episode_id"].astype(object)
        for i in rng.choice(len(df), size=int(rng.integers(1, 6)), replace=False):
            df.iloc[int(i), 0] = None
        return "null episode ids"
    _, ix = _episode_rows(df, rng)   # delete a block of rows (lost samples)
    start = int(rng.integers(0, max(1, len(ix) - 1)))
    block = ix[start:start + int(rng.integers(1, 16))]
    return df.drop(df.index[block]).reset_index(drop=True), "deleted block of rows"


def _nan_values(df, rng):
    for _ in range(int(rng.integers(1, 6))):
        _set_cell(df, int(rng.integers(len(df))), str(rng.choice(S.TRAJ_NUMERIC)),
                  float(rng.choice([np.nan, np.inf, -np.inf])))
    return "NaN/inf cells"


def _invalid_timestamps(df, rng):
    _, ix = _episode_rows(df, rng)
    tcol = df.columns.get_loc("t")
    v = int(rng.integers(0, 5))
    i = int(rng.integers(0, len(ix) - 2))
    if v == 0:    # negative timestamps
        df.iloc[ix[i:i + 5], tcol] = -np.abs(df.iloc[ix[i:i + 5], tcol].to_numpy()) - 0.02
    elif v == 1:  # out-of-order pair
        a, b = df.iloc[ix[i], tcol], df.iloc[ix[i + 1], tcol]
        df.iloc[ix[i], tcol], df.iloc[ix[i + 1], tcol] = b, a
    elif v == 2:  # duplicated timestamp
        df.iloc[ix[i + 1], tcol] = df.iloc[ix[i], tcol]
    elif v == 3:  # clock jump
        df.iloc[ix[i:], tcol] = df.iloc[ix[i:], tcol].to_numpy() + rng.uniform(5, 500)
    else:         # episode does not start at t=0
        df.iloc[ix, tcol] = df.iloc[ix, tcol].to_numpy() + rng.uniform(0.5, 100)
    return "invalid timestamps"


def _sampling_rate(df, rng):
    _, ix = _episode_rows(df, rng)
    v = int(rng.integers(0, 4))
    tcol = df.columns.get_loc("t")
    if v == 0:    # logged at the wrong rate (clock scaled by >=15 %)
        f = rng.choice([rng.uniform(0.4, 0.85), rng.uniform(1.15, 3.0)])
        df.iloc[ix, tcol] = df.iloc[ix, tcol].to_numpy() * f
        return "scaled clock"
    if v == 1:    # every k-th sample dropped
        k = int(rng.integers(2, 5))
        return df.drop(df.index[ix[k - 1::k]]).reset_index(drop=True), "periodic sample drops"
    if v == 2:    # heavy jitter
        t = df.iloc[ix, tcol].to_numpy()
        df.iloc[ix, tcol] = np.sort(t + rng.normal(0, 0.3 * (t[1] - t[0]), len(t)))
        return "timestamp jitter"
    # decimated to a lower rate but step index renumbered
    keep = ix[::2]
    out = df.drop(df.index[np.setdiff1d(ix, keep)]).reset_index(drop=True)
    new_ix = np.flatnonzero((out["episode_id"] == df.iloc[ix[0], 0]).to_numpy())
    out.iloc[new_ix, out.columns.get_loc("step")] = np.arange(len(new_ix))
    return out, "decimated rate"


def _unit_inconsistency(df, rng):
    _, ix = _episode_rows(df, rng)
    v = int(rng.integers(0, 5))
    start = int(rng.integers(0, len(ix) // 2)) if rng.random() < 0.4 else 0   # whole episode or a tail
    rows = ix[start:]
    spec = {
        0: (S.Q_COLS, 180 / np.pi),        # rad -> deg
        1: (S.QD_COLS, 180 / np.pi),       # rad/s -> deg/s
        2: (S.EE_COLS, 1000.0),            # m -> mm
        3: (S.EE_COLS + S.OBJ_COLS, 100.0),  # m -> cm
        4: (S.A_COLS, 180 / np.pi),
    }[v]
    cols = [df.columns.get_loc(c) for c in spec[0]]
    df.iloc[rows, cols] = df.iloc[rows, cols].to_numpy() * spec[1]
    return "unit conversion"


_INJECT = {
    "missing_values": _missing_values, "nan_values": _nan_values,
    "invalid_timestamps": _invalid_timestamps, "sampling_rate": _sampling_rate,
    "unit_inconsistency": _unit_inconsistency,
}


def inject(df: pd.DataFrame, kind: str, rng: np.random.Generator) -> tuple[pd.DataFrame, str]:
    bad = df.copy()
    out = _INJECT[kind](bad, rng)
    if isinstance(out, tuple):
        return out
    return bad, out


def fault_detection_eval(df: pd.DataFrame, eps: pd.DataFrame, vcfg: dict, n_per_kind: int = 20, seed: int = 0) -> dict:
    """Inject n_per_kind faults of each kind (default 5 x 20 = 100) and count detections."""
    clean_failed = failed(validate(df, eps, vcfg))
    detected, total, per_kind, missed = 0, 0, {}, []
    for ki, kind in enumerate(KINDS):
        hit = 0
        for j in range(n_per_kind):
            rng = np.random.default_rng([seed, ki, j])
            bad, desc = inject(df, kind, rng)
            fails = failed(validate(bad, eps, vcfg))
            if fails:
                hit += 1
            else:
                missed.append({"kind": kind, "variant": desc, "index": j})
        per_kind[kind] = {"injected": n_per_kind, "detected": hit}
        detected += hit
        total += n_per_kind
    return {
        "faults_injected": total, "faults_detected": detected, "detection_rate": detected / total,
        "clean_data_failed_checks": clean_failed, "per_kind": per_kind, "missed": missed,
    }
