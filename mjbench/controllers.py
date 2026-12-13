"""Three controller variants. Each maps (observation, Cartesian target) -> joint position targets.

1. ``dls_resolved_rate``  - damped-least-squares resolved-rate control with null-space posture.
2. ``jacobian_transpose`` - Jacobian-transpose control (cheap, no inversion, slower/less exact).
3. ``ik_joint_pd``        - iterative IK solved each step, tracked by joint-space PD with a speed limit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mjbench import kinematics as K

LOOKAHEAD = 0.10   # s, joint target = q + dq * LOOKAHEAD (matches the servo time constant)


@dataclass
class Obs:
    q: np.ndarray
    qd: np.ndarray
    ee_pos: np.ndarray
    ee_rot: np.ndarray
    J: np.ndarray          # 6x7 geometric Jacobian [v; w]


def _cap(v: np.ndarray, vmax: float) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n <= vmax else v * (vmax / n)


def _task_error(obs: Obs, target: np.ndarray, R_des: np.ndarray, kp: float, ko: float, vmax: float):
    e_pos = _cap(kp * (target - obs.ee_pos), vmax)
    e_rot = _cap(ko * K.rotation_error(obs.ee_rot, R_des), 1.5)
    return np.concatenate([e_pos, e_rot])


class DLSResolvedRate:
    name = "dls_resolved_rate"

    def __init__(self, kp=7.0, ko=3.0, vmax=0.8, damping=0.05, k_null=1.0, qd_max=2.0):
        self.kp, self.ko, self.vmax, self.lam, self.k_null, self.qd_max = kp, ko, vmax, damping, k_null, qd_max

    def __call__(self, obs: Obs, target, R_des):
        e = _task_error(obs, target, R_des, self.kp, self.ko, self.vmax)
        J = obs.J
        Jp = J.T @ np.linalg.inv(J @ J.T + self.lam**2 * np.eye(6))
        dq = Jp @ e + (np.eye(7) - Jp @ J) @ (self.k_null * (K.Q_HOME - obs.q))
        dq = np.clip(dq, -self.qd_max, self.qd_max)
        return obs.q + dq * LOOKAHEAD


class JacobianTranspose:
    name = "jacobian_transpose"

    def __init__(self, kp=5.0, ko=0.5, vmax=0.5, alpha=7.0, qd_max=1.5):
        self.kp, self.ko, self.vmax, self.alpha, self.qd_max = kp, ko, vmax, alpha, qd_max

    def __call__(self, obs: Obs, target, R_des):
        e = _task_error(obs, target, R_des, self.kp, self.ko, self.vmax)
        dq = np.clip(self.alpha * obs.J.T @ e, -self.qd_max, self.qd_max)
        return obs.q + dq * LOOKAHEAD


class IKJointPD:
    name = "ik_joint_pd"

    def __init__(self, iters=6, damping=0.08, kq=2.5, qd_max=1.6, ko=1.0):
        self.iters, self.lam, self.kq, self.qd_max, self.ko = iters, damping, kq, qd_max, ko

    def __call__(self, obs: Obs, target, R_des):
        q = obs.q.copy()
        for _ in range(self.iters):
            J, ee, R = K.jacobian(q)
            err = np.concatenate([target - ee, self.ko * K.rotation_error(R, R_des)])
            if np.linalg.norm(err[:3]) < 1e-4:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + self.lam**2 * np.eye(6), err)
            q = np.clip(q + dq, K.JOINT_LO, K.JOINT_HI)
        dq = np.clip(self.kq * (q - obs.q), -self.qd_max, self.qd_max)
        return obs.q + dq * LOOKAHEAD


CONTROLLERS = {c.name: c for c in (DLSResolvedRate, JacobianTranspose, IKJointPD)}


def make_controller(name: str):
    return CONTROLLERS[name]()
