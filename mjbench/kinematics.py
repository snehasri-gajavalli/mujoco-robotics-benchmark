"""Analytic kinematics of the 7-DoF arm (Franka Panda geometry).

The chain definition below is used BOTH to emit the MJCF (mjcf.py) and for the NumPy
FK/Jacobian, so the two can never drift apart. Every body frame sits at its joint, the
joint axis is the body's local +z, and each entry is (pos, quat_wxyz) relative to the parent.
"""
from __future__ import annotations

import numpy as np

N_JOINTS = 7

JOINT_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
Q_HOME = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])

BODY_POS = [
    (0.0, 0.0, 0.333),
    (0.0, 0.0, 0.0),
    (0.0, -0.316, 0.0),
    (0.0825, 0.0, 0.0),
    (-0.0825, 0.384, 0.0),
    (0.0, 0.0, 0.0),
    (0.088, 0.0, 0.0),
]
BODY_QUAT = [
    (1.0, 0.0, 0.0, 0.0),
    (1.0, -1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0, 0.0),
    (1.0, -1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0, 0.0),
]
HAND_POS = (0.0, 0.0, 0.107)
HAND_QUAT = (0.9238795, 0.0, 0.0, -0.3826834)
EE_OFFSET = (0.0, 0.0, 0.1034)  # end-effector (fingertip) site in the hand frame


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


_PS = np.array(BODY_POS)
_RS = np.array([quat_to_mat(q) for q in BODY_QUAT])
_HP = np.array(HAND_POS)
_HR = quat_to_mat(HAND_QUAT)
_EE = np.array(EE_OFFSET)


def fk(q: np.ndarray):
    """Return (ee_pos, ee_rot, joint_axes[7,3], joint_origins[7,3]) in the world frame."""
    R = np.eye(3)
    p = np.zeros(3)
    axes = np.empty((N_JOINTS, 3))
    origins = np.empty((N_JOINTS, 3))
    for i in range(N_JOINTS):
        p = p + R @ _PS[i]
        R = R @ _RS[i]
        axes[i] = R[:, 2]
        origins[i] = p
        c, s = np.cos(q[i]), np.sin(q[i])
        R = R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    p = p + R @ _HP
    R = R @ _HR
    return p + R @ _EE, R, axes, origins


def jacobian(q: np.ndarray):
    """6x7 geometric Jacobian [v; w] of the ee site, plus (ee_pos, ee_rot)."""
    ee, R, axes, origins = fk(q)
    J = np.empty((6, N_JOINTS))
    J[:3] = np.cross(axes, ee - origins).T
    J[3:] = axes.T
    return J, ee, R


def fk_ee_batch(Q: np.ndarray):
    """Vectorised FK for an (N,7) array of joint angles -> (ee_pos[N,3], ee_rot[N,3,3])."""
    Q = np.atleast_2d(Q)
    n = len(Q)
    R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    p = np.zeros((n, 3))
    for i in range(N_JOINTS):
        p = p + R @ _PS[i]
        R = R @ _RS[i]
        c, s = np.cos(Q[:, i]), np.sin(Q[:, i])
        Rz = np.zeros((n, 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
        R = R @ Rz
    p = p + R @ _HP
    R = R @ _HR
    return p + R @ _EE, R


def rotation_error(R: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Small-angle orientation error vector (world frame) that rotates R towards R_des."""
    return 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))
