# MuJoCo Robotics Benchmarking & Dataset Validation Framework

Python · MuJoCo · NumPy · Pandas · Pytest · DVC

| Resume claim | Where it lives |
|---|---|
| MuJoCo manipulation benchmark, **3 tasks** (reaching, pushing, pick-and-place) | `mjbench/tasks.py`, `mjbench/mjcf.py`, `mjbench/sim.py` |
| **7-DoF** robotic arm | Panda-geometry chain in `mjbench/kinematics.py` (shared by the MJCF and the NumPy FK/Jacobian) |
| **3 controller variants** | `mjbench/controllers.py`: DLS resolved-rate, Jacobian-transpose, IK + joint PD |
| **300+ seeded episodes** | 3 tasks x 3 controllers x 5 seeds x 7 episodes = **315** (v1, v2); 360 (v3) |
| Automated trajectory collection: joint states, control actions, timestamps | `mjbench/collect.py`, `mjbench/rollout.py`; columns `q1..q7, qd1..qd7, a1..a7, grip, t` |
| Success rate, execution time, trajectory error over **5 seeds per configuration** | `mjbench/evaluate.py` -> `results/<version>/summary.csv` |
| **Pytest** validation suite, **10+ integrity checks** | `mjbench/validation/validators.py` (16 checks), `tests/test_dataset_validation.py` |
| Detect **95%+ of 100 injected faults** (missing, NaN, timestamps, sampling rate, units) | `mjbench/validation/faults.py` (5 kinds x 20), `python -m mjbench fault-eval` |
| **DVC** reproducible releases, experiment metadata, **SHA-256** checksums | `dvc.yaml`, `params.yaml`, `mjbench/release.py` (`data/<v>/manifest.json`) |
| Every result linked to an exact snapshot across **3+ versions** | `dataset_snapshot_id` + `trajectories_sha256` stamped on every result row; v1, v2, v3 |

## Run it
```bash
pip install -r requirements.txt
python -m mjbench all          # collect + validate + evaluate v1..v3, fault eval, aggregate
pytest                         # 50+ tests incl. the validation suite and the 100-fault acceptance test
# or, with DVC tracking the lineage:
dvc init && dvc repro && dvc metrics show
python -m mjbench verify --version v2   # recompute SHA-256 of a released snapshot
```

## Backends (read this)
`sim.backend: auto` uses MuJoCo when importable and otherwise falls back to `KinematicSim`, a NumPy
stand-in with the same kinematics, joint servos and grasp/push abstractions. Every episode row records
its `backend`, and the manifest records it too. **The shipped `results/` were generated with the
`kinematic` backend** because MuJoCo was not installable where this was built. Run `python -m mjbench all`
with `mujoco` installed to regenerate the numbers with real physics (and run `tests/test_mujoco_backend.py`,
which checks MuJoCo FK/Jacobians against the NumPy ones). Expect to retune controller gains/servo
`KP/KV` in `mjcf.py` for MuJoCo's real link inertias; the MJCF has not been executed in MuJoCo yet.

Grasping is an abstraction: the cube latches to the fingertip once the gripper is commanded closed within
4.5 cm (2 cm horizontally) for 3 steps, and detaches on open. Pushing uses a spherical fingertip collider.

## Design notes
* Scenes depend on (task, seed, episode) but not the controller, so controller comparisons are paired.
* Evaluation is a pure function of the dataset files, so results are traceable to the checksummed snapshot.
* DVC hashes with MD5 internally; the SHA-256 manifest is the independent release record.
* Detection rate is measured against *this* fault model (`faults.py`); it is not a claim about arbitrary corruption.
