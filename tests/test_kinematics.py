import numpy as np
from mjbench import kinematics as K
from mjbench.mjcf import build_mjcf


def test_home_pose_points_down():
    ee, R, _, _ = K.fk(K.Q_HOME)
    assert np.allclose(ee, [0.307, 0.0, 0.487], atol=2e-3)
    assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-6)


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(1)
    for _ in range(5):
        q = rng.uniform(K.JOINT_LO, K.JOINT_HI)
        J, _, _ = K.jacobian(q)
        Jn = np.zeros((3, 7))
        for i in range(7):
            d = np.zeros(7); d[i] = 1e-6
            Jn[:, i] = (K.fk(q + d)[0] - K.fk(q - d)[0]) / 2e-6
        assert np.allclose(J[:3], Jn, atol=1e-6)


def test_batch_fk_equals_single():
    Q = np.random.default_rng(2).uniform(K.JOINT_LO, K.JOINT_HI, (20, 7))
    ee, R = K.fk_ee_batch(Q)
    for i, q in enumerate(Q):
        e1, R1, _, _ = K.fk(q)
        assert np.allclose(ee[i], e1) and np.allclose(R[i], R1)


def test_mjcf_has_seven_joints_and_actuators():
    xml = build_mjcf()
    assert xml.count("<joint name=\"joint") == 7 and xml.count("<position name=") == 7
