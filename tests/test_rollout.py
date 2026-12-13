import json

import numpy as np

from mjbench import tasks as T
from mjbench.rollout import run_episode, scene_seed
from mjbench.sim import KinematicSim, SimConfig
from mjbench import kinematics as K


def test_rollouts_are_deterministic(params, rel):
    a1, m1 = run_episode("pick_place", "dls_resolved_rate", 1, 2, rel, params)
    a2, m2 = run_episode("pick_place", "dls_resolved_rate", 1, 2, rel, params)
    assert np.array_equal(a1, a2) and m1 == m2


def test_scenes_are_paired_across_controllers(params, rel):
    scenes = {c: run_episode("push", c, 3, 1, rel, params)[1]["scene"] for c in params["global"]["controllers"]}
    assert len(set(scenes.values())) == 1


def test_scene_seed_differs_per_seed_and_episode(params):
    b = params["global"]["base_seed"]
    assert len({scene_seed(b, "reach", s, e) for s in range(5) for e in range(7)}) == 35


def test_logged_timestamps_follow_control_period(params, rel):
    arr, meta = run_episode("reach", "dls_resolved_rate", 0, 0, rel, params)
    t = arr[:, 1]
    assert np.allclose(np.diff(t), meta["dt"]) and t[0] == 0.0


def test_dls_reaches_target(params, rel):
    arr, meta = run_episode("reach", "dls_resolved_rate", 0, 0, rel, params)
    target = np.array(json.loads(meta["scene"])["target"])
    assert np.linalg.norm(arr[-1, -6:-3] - target) < T.REACH_TOL


def test_grasp_latches_and_releases():
    sim = KinematicSim(SimConfig())
    cube = np.array([0.45, 0.0, 0.02])
    sim.reset(K.Q_HOME, cube)
    # descend to the grasp height (fingertip 5.5 cm above the table)
    from mjbench.controllers import DLSResolvedRate, Obs
    ctrl, R = DLSResolvedRate(), sim.ee_rot
    tgt = np.array([0.45, 0.0, 0.055])
    for _ in range(120):
        sim.step(ctrl(Obs(sim.q, sim.qd, sim.ee_pos, sim.ee_rot, sim.jacobian()), tgt, R), 0.0)
    for _ in range(6):
        sim.step(sim.q, 1.0)
    assert sim.attached
    lift = tgt + [0, 0, 0.1]
    for _ in range(60):
        sim.step(ctrl(Obs(sim.q, sim.qd, sim.ee_pos, sim.ee_rot, sim.jacobian()), lift, R), 1.0)
    assert sim.cube_pos[2] > 0.08
    for _ in range(40):
        sim.step(sim.q, 0.0)
    assert not sim.attached and abs(sim.cube_pos[2] - 0.02) < 1e-6


def test_push_moves_cube():
    sim = KinematicSim(SimConfig())
    sim.reset(K.Q_HOME, np.array([0.45, 0.0, 0.02]))
    from mjbench.controllers import DLSResolvedRate, Obs
    ctrl, R = DLSResolvedRate(), sim.ee_rot
    for tgt in ([0.38, 0, 0.1], [0.38, 0, 0.03], [0.52, 0, 0.03]):
        for _ in range(80):
            sim.step(ctrl(Obs(sim.q, sim.qd, sim.ee_pos, sim.ee_rot, sim.jacobian()), np.array(tgt), R), 0.0)
    assert sim.cube_pos[0] > 0.5


def test_carried_cube_never_penetrates_table():
    from mjbench.controllers import DLSResolvedRate, Obs
    sim = KinematicSim(SimConfig())
    sim.reset(K.Q_HOME, np.array([0.45, 0.0, 0.02]))
    ctrl, R = DLSResolvedRate(), sim.ee_rot
    for tgt, grip in (([0.45, 0, 0.055], 0.0), ([0.45, 0, 0.055], 1.0), ([0.45, 0, 0.013], 1.0)):
        for _ in range(100):
            sim.step(ctrl(Obs(sim.q, sim.qd, sim.ee_pos, sim.ee_rot, sim.jacobian()), np.array(tgt), R), grip)
            assert sim.cube_pos[2] >= 0.02 - 1e-9
