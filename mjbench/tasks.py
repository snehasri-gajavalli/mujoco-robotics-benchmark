"""The three manipulation tasks: reaching, pushing and pick-and-place.

A task samples a scene from a seeded RNG and turns it into a fixed list of Cartesian
waypoints (a scripted high-level plan). Controllers differ only in HOW they track that plan,
so success rate, execution time and trajectory error compare the controllers fairly.
Success is a pure function of the logged trajectory (see evaluate.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CUBE_Z = 0.02
Z_PUSH = 0.03          # fingertip height while pushing
Z_GRASP = 0.055        # fingertip height at which the cube latches
Z_CARRY = 0.16
REACH_TOL = 0.015      # m
PLACE_TOL = 0.02       # m
PUSH_TOL = 0.02        # m


@dataclass
class Waypoint:
    pos: list
    grip: float = 0.0       # 0 open, 1 closed
    tol: float = 0.015      # m, waypoint counts as reached inside this radius
    timeout: int = 120      # control steps before the plan moves on regardless
    hold: int = 0           # consecutive in-tolerance steps required (dwell)


@dataclass
class TaskSpec:
    name: str
    max_steps: int


TASKS = {
    "reach": TaskSpec("reach", 100),
    "push": TaskSpec("push", 230),
    "pick_place": TaskSpec("pick_place", 330),
}


def sample_scene(task: str, rng: np.random.Generator, workspace_scale: float = 1.0) -> dict:
    s = workspace_scale
    if task == "reach":
        target = [rng.uniform(0.38, 0.38 + 0.22 * s), rng.uniform(-0.25 * s, 0.25 * s), rng.uniform(0.12, 0.40)]
        return {"target": target}
    if task == "push":
        cube = np.array([rng.uniform(0.40, 0.44 + 0.02 * s), rng.uniform(-0.12 * s, 0.12 * s), CUBE_Z])
        ang = np.deg2rad(rng.uniform(-50, 50))
        direction = np.array([np.cos(ang), np.sin(ang), 0.0])
        goal = cube + rng.uniform(0.10, 0.14) * direction
        return {"cube0": cube.tolist(), "goal": goal.tolist(), "dir": direction.tolist()}
    if task == "pick_place":
        side = rng.choice([-1.0, 1.0])
        cube = [rng.uniform(0.40, 0.55), side * rng.uniform(0.08, 0.22 * s), CUBE_Z]
        target = [rng.uniform(0.40, 0.55), -side * rng.uniform(0.08, 0.22 * s), CUBE_Z]
        return {"cube0": cube, "target": target}
    raise KeyError(task)


def waypoints(task: str, scene: dict) -> list[Waypoint]:
    if task == "reach":
        return [Waypoint(scene["target"], tol=0.01, timeout=170)]
    if task == "push":
        c, g, d = (np.array(scene[k]) for k in ("cube0", "goal", "dir"))
        pre = c - d * 0.075
        end = g - d * 0.034
        return [
            Waypoint([pre[0], pre[1], 0.10], tol=0.015, timeout=110),
            Waypoint([pre[0], pre[1], Z_PUSH], tol=0.008, timeout=60),
            Waypoint([end[0], end[1], Z_PUSH], tol=0.012, timeout=170),
            Waypoint([end[0], end[1], 0.12], tol=0.03, timeout=40),
        ]
    if task == "pick_place":
        c, t = np.array(scene["cube0"]), np.array(scene["target"])
        return [
            Waypoint([c[0], c[1], 0.13], 0, 0.015, 130),
            Waypoint([c[0], c[1], Z_GRASP], 0, 0.008, 80),
            Waypoint([c[0], c[1], Z_GRASP], 1, 0.01, 30, hold=8),
            Waypoint([c[0], c[1], Z_CARRY], 1, 0.02, 80),
            Waypoint([t[0], t[1], Z_CARRY], 1, 0.015, 160),
            Waypoint([t[0], t[1], Z_GRASP], 1, 0.008, 80),
            Waypoint([t[0], t[1], Z_GRASP], 0, 0.01, 20, hold=5),
            Waypoint([t[0], t[1], 0.15], 0, 0.03, 60),
        ]
    raise KeyError(task)


class Planner:
    """Steps through waypoints using observed end-effector position."""

    def __init__(self, wps: list[Waypoint]):
        self.wps, self.i, self.t_in, self.dwell = wps, 0, 0, 0

    @property
    def done(self) -> bool:
        return self.i >= len(self.wps)

    def command(self, ee: np.ndarray):
        if not self.done:
            wp = self.wps[self.i]
            reached = np.linalg.norm(ee - np.asarray(wp.pos)) < wp.tol
            self.dwell = self.dwell + 1 if reached else 0
            self.t_in += 1
            if (reached and self.dwell >= max(1, wp.hold)) or self.t_in >= wp.timeout:
                self.i, self.t_in, self.dwell = self.i + 1, 0, 0
        wp = self.wps[min(self.i, len(self.wps) - 1)]
        return np.asarray(wp.pos, float), float(wp.grip)


def reference_path(ee0, wps: list[Waypoint]) -> np.ndarray:
    return np.vstack([np.asarray(ee0, float)] + [np.asarray(w.pos, float) for w in wps])
