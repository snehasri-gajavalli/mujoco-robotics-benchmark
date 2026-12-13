"""Run one seeded episode and capture joint states, control actions and timestamps."""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from mjbench import kinematics as K
from mjbench import tasks as T
from mjbench.controllers import Obs, make_controller
from mjbench.sim import SimConfig, make_sim

SETTLE_STEPS = 10   # extra steps logged after the plan finishes


def scene_seed(base_seed: int, task: str, seed: int, ep: int) -> int:
    """Scene depends on (task, seed, episode) but NOT on the controller -> paired comparisons."""
    ss = np.random.SeedSequence([base_seed, list(T.TASKS).index(task), seed, ep])
    return int(ss.generate_state(1)[0])


def run_episode(task: str, controller: str, seed: int, ep: int, rel: dict, params: dict) -> tuple[np.ndarray, dict]:
    g, sp = params["global"], params["sim"]
    sc_seed = scene_seed(g["base_seed"], task, seed, ep)
    rng = np.random.default_rng(sc_seed)
    scene = T.sample_scene(task, rng, rel["workspace_scale"])
    q0 = K.Q_HOME + rng.normal(0, 0.02, K.N_JOINTS)
    noise_rng = np.random.default_rng(np.random.SeedSequence([sc_seed, 1]))
    noise = float(rel["action_noise_std"])

    cfg = SimConfig(sp["timestep"], sp["frame_skip"], rel["cube_friction"], sp["backend"])
    sim = make_sim(cfg)
    cube0 = np.array(scene.get("cube0", [0.45, 0.45, T.CUBE_Z]))
    sim.reset(q0, cube0)

    ctrl = make_controller(controller)
    wps = T.waypoints(task, scene)
    planner = T.Planner(wps)
    R_des = sim.ee_rot
    max_steps = T.TASKS[task].max_steps
    dt = cfg.control_dt

    rows, settle = [], 0
    for k in range(max_steps):
        q, qd, ee, cube = sim.q, sim.qd, sim.ee_pos, sim.cube_pos
        target, grip = planner.command(ee)
        if planner.done:
            settle += 1
            if settle > SETTLE_STEPS:
                break
        obs = Obs(q, qd, ee, sim.ee_rot, sim.jacobian())
        a = ctrl(obs, target, R_des)
        if noise > 0:
            a = a + noise_rng.normal(0, noise, K.N_JOINTS)
        a = np.clip(a, K.JOINT_LO, K.JOINT_HI)
        rows.append(np.concatenate([[k, k * dt], q, qd, a, [grip], ee, cube]))
        sim.step(a, grip)

    meta = {
        "version": rel.get("name", ""), "task": task, "controller": controller, "seed": seed,
        "episode_index": ep, "scene_seed": sc_seed, "n_steps": len(rows), "dt": dt,
        "backend": sim.backend, "scene": json.dumps(scene),
        "waypoints": json.dumps([asdict(w) for w in wps]),
    }
    return np.asarray(rows), meta
