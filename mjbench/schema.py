"""Dataset schema shared by collection, validation, evaluation and release."""
from __future__ import annotations

N = 7
Q_COLS = [f"q{i + 1}" for i in range(N)]
QD_COLS = [f"qd{i + 1}" for i in range(N)]
A_COLS = [f"a{i + 1}" for i in range(N)]          # joint position targets sent to the actuators [rad]
EE_COLS = ["ee_x", "ee_y", "ee_z"]
OBJ_COLS = ["obj_x", "obj_y", "obj_z"]

TRAJ_COLUMNS = ["episode_id", "step", "t"] + Q_COLS + QD_COLS + A_COLS + ["grip"] + EE_COLS + OBJ_COLS
TRAJ_NUMERIC = [c for c in TRAJ_COLUMNS if c != "episode_id"]
EPISODE_COLUMNS = [
    "episode_id", "version", "task", "controller", "seed", "episode_index", "scene_seed",
    "n_steps", "dt", "backend", "scene", "waypoints",
]
UNITS = {"t": "s", "q": "rad", "qd": "rad/s", "a": "rad", "ee/obj": "m", "grip": "0|1"}
