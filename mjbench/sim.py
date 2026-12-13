"""Simulation backends with one interface.

* ``MujocoSim``    - the real MuJoCo physics model (mjcf.py).
* ``KinematicSim`` - dependency-free NumPy stand-in used when `mujoco` is not importable.
  It shares the exact arm kinematics and the same grasp/push abstractions, models the
  position actuators as critically-damped joint servos, and treats pushing as a quasi-static
  contact. It exists so the data pipeline, validation suite and release flow can run anywhere;
  every dataset records which backend produced it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mjbench import kinematics as K
from mjbench.mjcf import CUBE_HALF, KP, KV, TIP_RADIUS, build_mjcf

GRASP_RADIUS = 0.045   # m   3-D distance ee<->cube centre within which a grasp can latch
GRASP_XY = 0.02        # m   horizontal alignment required to latch
GRASP_STEPS = 3        # control steps the gripper must be commanded closed before latching
MAX_JOINT_SPEED = 2.0  # rad/s joint-servo speed cap (kinematic backend)
CUBE_PUSH_RADIUS = 0.024


@dataclass
class SimConfig:
    timestep: float = 0.004
    frame_skip: int = 5
    cube_friction: float = 0.6
    backend: str = "auto"

    @property
    def control_dt(self) -> float:
        return self.timestep * self.frame_skip


class SimBase:
    backend = "base"

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.attached = False
        self._offset = np.zeros(3)
        self._grip_count = 0

    # -- shared grasp abstraction: latch the cube to the end effector ("weld grasp") --
    def _grasp_logic(self, grip: float) -> None:
        if grip > 0.5:
            self._grip_count += 1
            if not self.attached and self._grip_count >= GRASP_STEPS:
                d = self.cube_pos - self.ee_pos
                if np.linalg.norm(d) < GRASP_RADIUS and np.linalg.norm(d[:2]) < GRASP_XY:
                    self.attached = True
                    self._offset = d
                    self._on_attach()
        else:
            self._grip_count = 0
            if self.attached:
                self.attached = False
                self._on_detach()

    def _on_attach(self): ...
    def _on_detach(self): ...


class KinematicSim(SimBase):
    backend = "kinematic"

    def __init__(self, cfg: SimConfig):
        super().__init__(cfg)
        self.q = K.Q_HOME.copy()
        self.qd = np.zeros(K.N_JOINTS)
        self._cube = np.array([0.45, 0.0, CUBE_HALF])
        self._cube_vz = 0.0
        self._ee = K.fk(self.q)[0]
        self._prev_ee = self._ee.copy()
        self._push_eff = float(np.clip(0.6 / cfg.cube_friction, 0.5, 1.0))

    def reset(self, q0: np.ndarray, cube0: np.ndarray) -> None:
        self.q = np.array(q0, float)
        self.qd = np.zeros(K.N_JOINTS)
        self._cube = np.array(cube0, float)
        self._cube[2] = CUBE_HALF
        self._cube_vz = 0.0
        self.attached = False
        self._grip_count = 0
        self._ee = K.fk(self.q)[0]
        self._prev_ee = self._ee.copy()

    # properties ------------------------------------------------------------------
    @property
    def ee_pos(self):
        return self._ee.copy()

    @property
    def ee_rot(self):
        return K.fk(self.q)[1]

    @property
    def cube_pos(self):
        return self._cube.copy()

    def jacobian(self):
        return K.jacobian(self.q)[0]

    # dynamics ---------------------------------------------------------------------
    def step(self, q_target: np.ndarray, grip: float) -> None:
        q_target = np.clip(q_target, K.JOINT_LO, K.JOINT_HI)
        self._grasp_logic(grip)
        dt = self.cfg.timestep
        for _ in range(self.cfg.frame_skip):
            acc = KP * (q_target - self.q) - KV * self.qd
            self.qd = np.clip(self.qd + acc * dt, -MAX_JOINT_SPEED, MAX_JOINT_SPEED)
            self.q = self.q + self.qd * dt
            hit = (self.q < K.JOINT_LO) | (self.q > K.JOINT_HI)
            self.q = np.clip(self.q, K.JOINT_LO, K.JOINT_HI)
            self.qd = np.where(hit, 0.0, self.qd)
            self._prev_ee = self._ee
            self._ee = K.fk(self.q)[0]
            self._update_cube(dt)

    def _update_cube(self, dt: float) -> None:
        if self.attached:
            self._cube = self._ee + self._offset
            self._cube[2] = max(self._cube[2], CUBE_HALF)   # carried cube cannot sink into the table
            self._cube_vz = 0.0
            return
        c = self._cube
        # free fall to the table once released
        if c[2] > CUBE_HALF + 1e-9:
            self._cube_vz -= 9.81 * dt
            c[2] = max(CUBE_HALF, c[2] + self._cube_vz * dt)
            if c[2] <= CUBE_HALF:
                self._cube_vz = 0.0
        # quasi-static, sticking-contact push by the spherical fingertip: while in contact and
        # moving into the cube, the cube translates with the pusher; residual penetration is resolved
        if self._ee[2] - TIP_RADIUS < 2 * CUBE_HALF:
            d = c[:2] - self._ee[:2]
            dist = float(np.linalg.norm(d))
            r = CUBE_PUSH_RADIUS + TIP_RADIUS
            if dist < r:
                n = d / max(dist, 1e-9)
                disp = self._ee[:2] - self._prev_ee[:2]
                if disp @ n > 0:
                    c[:2] += self._push_eff * disp
                d = c[:2] - self._ee[:2]
                dist = float(np.linalg.norm(d))
                if dist < r:
                    c[:2] += d / max(dist, 1e-9) * (r - dist)


class MujocoSim(SimBase):
    backend = "mujoco"

    def __init__(self, cfg: SimConfig):
        super().__init__(cfg)
        import mujoco  # noqa: PLC0415 - optional dependency

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(cfg.timestep, cfg.cube_friction))
        self.data = mujoco.MjData(self.model)
        m = self.model
        obj = mujoco.mjtObj
        self._site = mujoco.mj_name2id(m, obj.mjOBJ_SITE, "ee")
        self._cube_geom = mujoco.mj_name2id(m, obj.mjOBJ_GEOM, "cube")
        jid = mujoco.mj_name2id(m, obj.mjOBJ_JOINT, "cube_free")
        self._cq = int(m.jnt_qposadr[jid])
        self._cv = int(m.jnt_dofadr[jid])
        self._contype = int(m.geom_contype[self._cube_geom])
        self._conaff = int(m.geom_conaffinity[self._cube_geom])
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))

    def reset(self, q0: np.ndarray, cube0: np.ndarray) -> None:
        mj, m, d = self.mj, self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[: K.N_JOINTS] = q0
        d.ctrl[: K.N_JOINTS] = q0
        d.qpos[self._cq : self._cq + 7] = [cube0[0], cube0[1], CUBE_HALF, 1, 0, 0, 0]
        self.attached = False
        self._grip_count = 0
        self._set_cube_collision(True)
        mj.mj_forward(m, d)

    def _set_cube_collision(self, on: bool) -> None:
        self.model.geom_contype[self._cube_geom] = self._contype if on else 0
        self.model.geom_conaffinity[self._cube_geom] = self._conaff if on else 0

    def _on_attach(self):
        self._set_cube_collision(False)

    def _on_detach(self):
        self._set_cube_collision(True)

    @property
    def q(self):
        return self.data.qpos[: K.N_JOINTS].copy()

    @property
    def qd(self):
        return self.data.qvel[: K.N_JOINTS].copy()

    @property
    def ee_pos(self):
        return self.data.site_xpos[self._site].copy()

    @property
    def ee_rot(self):
        return self.data.site_xmat[self._site].reshape(3, 3).copy()

    @property
    def cube_pos(self):
        return self.data.qpos[self._cq : self._cq + 3].copy()

    def jacobian(self):
        self.mj.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self._site)
        return np.vstack([self._jacp[:, : K.N_JOINTS], self._jacr[:, : K.N_JOINTS]])

    def step(self, q_target: np.ndarray, grip: float) -> None:
        mj, m, d = self.mj, self.model, self.data
        d.ctrl[: K.N_JOINTS] = np.clip(q_target, K.JOINT_LO, K.JOINT_HI)
        self._grasp_logic(grip)
        for _ in range(self.cfg.frame_skip):
            mj.mj_step(m, d)
            if self.attached:
                mj.mj_kinematics(m, d)
                pos = self.ee_pos + self._offset
                pos[2] = max(pos[2], CUBE_HALF)   # carried cube cannot sink into the table
                d.qpos[self._cq : self._cq + 3] = pos
                d.qvel[self._cv : self._cv + 6] = 0.0
        mj.mj_kinematics(m, d)  # refresh site poses for the logged observation


def make_sim(cfg: SimConfig) -> SimBase:
    if cfg.backend in ("auto", "mujoco"):
        try:
            import mujoco  # noqa: F401, PLC0415
        except ImportError:
            if cfg.backend == "mujoco":
                raise
        else:
            return MujocoSim(cfg)
    return KinematicSim(cfg)
