"""Checks that only run where MuJoCo is installed: the real physics backend must agree with the
NumPy kinematics used by the controllers and the validators."""
import numpy as np
import pytest

from mjbench import kinematics as K
from mjbench.mjcf import build_mjcf

mujoco = pytest.importorskip("mujoco", reason="MuJoCo not installed")


def test_mujoco_fk_matches_numpy():
    m = mujoco.MjModel.from_xml_string(build_mjcf())
    d = mujoco.MjData(m)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee")
    for q in np.random.default_rng(3).uniform(K.JOINT_LO, K.JOINT_HI, (10, 7)):
        d.qpos[:7] = q
        mujoco.mj_forward(m, d)
        assert np.allclose(d.site_xpos[site], K.fk(q)[0], atol=1e-6)
        assert np.allclose(d.site_xmat[site].reshape(3, 3), K.fk(q)[1], atol=1e-6)


def test_mujoco_jacobian_matches_numpy():
    from mjbench.sim import MujocoSim, SimConfig
    sim = MujocoSim(SimConfig())
    sim.reset(K.Q_HOME, np.array([0.45, 0.0, 0.02]))
    assert np.allclose(sim.jacobian(), K.jacobian(K.Q_HOME)[0], atol=1e-6)
