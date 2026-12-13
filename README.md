# MuJoCo Robotics Benchmarking & Dataset Validation Framework

A reproducible robotics experimentation framework for benchmarking manipulation controllers, collecting simulation trajectories, validating robotics datasets, and managing versioned experiment releases.

**Technology Stack:** Python · MuJoCo · NumPy · Pandas · Pytest · DVC

---

## 1. Project Overview

This project implements an end-to-end framework for evaluating robotic manipulation controllers in a physics-based simulation environment.

A 7-DoF robotic arm is evaluated across three manipulation tasks using three different control strategies. The framework automates experiment execution, trajectory collection, performance measurement, dataset validation, fault injection, and reproducible dataset releases.

The objective is to establish a consistent evaluation pipeline that makes controller comparisons measurable, dataset quality verifiable, and experimental results traceable to exact dataset snapshots.

### Key Capabilities

- Physics-based robotic simulation using MuJoCo.
- Benchmarking of three manipulation tasks and three controller variants.
- Automated collection of joint states, control actions, and timestamps.
- Quantitative evaluation using success rate, execution time, and trajectory RMSE.
- Automated dataset validation with 16 integrity checks.
- Controlled fault injection to evaluate validation effectiveness.
- Dataset versioning, SHA-256 integrity verification, and experiment traceability.

---

## 2. System Architecture

The framework follows a modular pipeline that separates simulation, data collection, evaluation, validation, and dataset release management.

```mermaid
flowchart TD
    A[Experiment Configuration<br/>params.yaml] --> B[MuJoCo Simulation]
    B --> C[Robotic Manipulation Tasks]
    C --> D[Controller Execution]
    D --> E[Trajectory Collection]
    E --> F[Dataset Generation]
    F --> G[Dataset Validation]
    F --> H[Performance Evaluation]
    G --> I[Validation Reports]
    H --> J[Benchmark Metrics]
    F --> K[SHA-256 Manifest]
    K --> L[Versioned Dataset Snapshots]
    I --> M[Experiment Release]
    J --> M
    L --> M
```

### Execution Pipeline

1. Load experiment parameters and simulation configurations.
2. Initialize the robotic simulation environment.
3. Execute manipulation tasks using the selected controllers.
4. Collect trajectory and episode metadata.
5. Generate versioned datasets.
6. Run automated dataset integrity checks.
7. Calculate controller performance metrics.
8. Perform controlled data-fault injection experiments.
9. Generate SHA-256 manifests and snapshot identifiers.
10. Aggregate benchmark results across dataset versions.

---

## 3. Robotic Simulation Environment

The simulation environment uses **MuJoCo**, a physics engine designed for robotics and model-based control applications.

The project implements a 7-DoF articulated robotic arm using a generated MJCF model and a Panda-geometry kinematic chain.

The environment includes:

- Seven revolute joints.
- Joint position and velocity constraints.
- Position-controlled actuators.
- A robotic end effector.
- A table and manipulable cube.
- Gravity, collision geometry, and contact interactions.

### Simulation Configuration

| Parameter | Configuration |
|---|---|
| Physics timestep | 0.004 seconds |
| Frame skip | 5 |
| Control frequency | 50 Hz |
| Number of joints | 7 |
| Manipulated object | Cube |
| Simulation backend | MuJoCo |

The simulation supports configurable actuation noise, cube friction, workspace scaling, and randomized experiment seeds.

---

## 4. Manipulation Tasks

Three robotic manipulation tasks are implemented to evaluate different aspects of controller performance.

### 4.1 Reaching

The robot moves its end effector from an initial configuration towards a specified target position.

**Evaluation:** Target-position accuracy, task completion, execution time, and trajectory error.

### 4.2 Pushing

The robot makes contact with an object and attempts to move it towards a designated goal position.

**Evaluation:** Object displacement, goal achievement, and manipulation accuracy.

### 4.3 Pick-and-Place

The robot approaches an object, grasps it, transports it, and attempts to place it at a target location.

**Evaluation:** Object placement accuracy and successful task completion.

---

## 5. Controller Benchmarking

Three controller variants are implemented and evaluated under the same task and experiment framework.

### 5.1 Damped Least Squares Resolved-Rate Control

Uses a damped Jacobian-based inverse kinematics formulation to calculate joint velocities from desired end-effector motion.

A common formulation is:

\[
\dot q=J^T(JJ^T+\lambda^2I)^{-1}\dot x
\]

The damping term helps improve numerical stability near singular configurations.

### 5.2 Jacobian Transpose Control

Uses the transpose of the robot Jacobian to map end-effector position error into joint-space velocity commands.

\[
\dot q=J^TKe
\]

This provides a computationally straightforward alternative to Jacobian inversion.

### 5.3 Inverse Kinematics with Joint PD Control

Uses iterative inverse kinematics to determine desired joint configurations and tracks them using proportional-derivative control.

\[
u=K_p(q_d-q)+K_d(\dot q_d-\dot q)
\]

This combines Cartesian target solving with joint-space tracking.

### Controller Comparison

| Controller | Main approach |
|---|---|
| DLS Resolved Rate | Damped Jacobian-based inverse kinematics |
| Jacobian Transpose | Transpose-based differential control |
| IK Joint PD | Iterative IK with joint-space PD tracking |

---

## 6. Experiment Design and Trajectory Collection

Experiments are configured centrally through `params.yaml`.

The framework evaluates:

- 3 manipulation tasks.
- 3 controller variants.
- 5 random seeds.
- Multiple episodes per seed.

### Dataset Releases

| Version | Episodes per seed | Total episodes | Experimental conditions |
|---|---:|---:|---|
| v1 | 7 | 315 | Nominal, noise-free actuation |
| v2 | 7 | 315 | Increased actuation noise and cube friction |
| v3 | 8 | 360 | Increased workspace, noise, and episode count |

Total: **990 versioned benchmark episodes** across the three releases.

Each episode records trajectory observations and experiment metadata.

### Collected Trajectory Data

| Data | Description |
|---|---|
| `q1`–`q7` | Seven joint positions (radians) |
| `qd1`–`qd7` | Seven joint velocities (rad/s) |
| `a1`–`a7` | Joint position control targets |
| `grip` | Gripper command |
| `t` | Simulation timestamp |
| `ee_x`, `ee_y`, `ee_z` | End-effector position |
| `obj_x`, `obj_y`, `obj_z` | Object position |
| `step` | Episode step index |
| `episode_id` | Unique episode identifier |

Episode metadata additionally records the task, controller, random seed, scene configuration, simulation backend, and episode duration.

---

## 7. Performance Evaluation

Controller performance is evaluated using three primary metrics.

### Success Rate

Measures the fraction of episodes that successfully complete the specified manipulation task.

\[
Success\ Rate=
\frac{Successful\ Episodes}{Total\ Episodes}\times100
\]

### Execution Time

Measures the time required to achieve and maintain the task's success condition.

\[
T_{success}=T_{completion}-T_{start}
\]

### Trajectory RMSE

Measures the root mean square distance between the recorded end-effector trajectory and the reference path.

\[
RMSE=\sqrt{\frac{1}{N}\sum_{i=1}^{N}d_i^2}
\]

Here, \(d_i\) is the distance from a recorded end-effector position to the reference trajectory.

Lower trajectory RMSE indicates better path tracking.

### Benchmark Results

Results from the MuJoCo execution:

| Dataset version | Episodes | Overall success rate |
|---|---:|---:|
| v1 | 315 | 61.3% |
| v2 | 315 | 64.1% |
| v3 | 360 | 50.6% |

### Controller Performance — v2

| Task | DLS | Jacobian Transpose | IK Joint PD |
|---|---:|---:|---:|
| Reaching | 100% | 45.7% | 100% |
| Pushing | 85.7% | 0% | 25.7% |
| Pick-and-Place | 100% | 25.7% | 94.3% |

**Observations**

- DLS achieved the strongest overall performance across the three tasks.
- Jacobian Transpose struggled with pushing and achieved no successful pushing episodes in the reported versions.
- IK Joint PD performed strongly in reaching and pick-and-place under v2 conditions.
- Performance varied across dataset versions, highlighting the importance of testing under different simulation conditions.

The benchmark metrics are generated from collected trajectory datasets rather than manually entered performance values.

---

## 8. Dataset Validation Framework

A Pytest-based validation suite verifies the integrity and consistency of collected robotics datasets.

The framework implements 16 automated integrity checks.

| No. | Validation check | Purpose |
|---:|---|---|
| 1 | Required columns | Verify required dataset fields |
| 2 | Missing values | Detect null or missing entries |
| 3 | Numeric data types | Verify numerical column types |
| 4 | Finite values | Detect NaN and infinite values |
| 5 | Step-index continuity | Detect missing or reordered steps |
| 6 | Timestamp validity | Check timestamp ordering and bounds |
| 7 | Sampling rate | Verify expected observation intervals |
| 8 | Joint position limits | Check physical joint constraints |
| 9 | Joint velocity bounds | Detect excessive joint velocities |
| 10 | Velocity consistency | Compare recorded velocities with finite differences |
| 11 | Action bounds | Validate actuator commands |
| 12 | End-effector FK consistency | Compare recorded positions with forward kinematics |
| 13 | Workspace bounds | Check end-effector and object positions |
| 14 | State continuity | Detect implausible joint-state jumps |
| 15 | Object continuity | Detect discontinuous object movement |
| 16 | Episode metadata consistency | Validate episode identifiers, counts, and metadata |

### Validation Results

All three dataset versions passed the complete validation suite.

| Dataset | Checks passed |
|---|---:|
| v1 | 16/16 |
| v2 | 16/16 |
| v3 | 16/16 |

---

## 9. Fault Injection and Detection

To evaluate the effectiveness of the validation framework, controlled data corruption experiments are performed.

A total of 100 faults are deliberately introduced across five categories.

| Fault category | Injected | Detected |
|---|---:|---:|
| Missing values | 20 | 20 |
| NaN values | 20 | 20 |
| Invalid timestamps | 20 | 20 |
| Sampling-rate inconsistencies | 20 | 20 |
| Unit inconsistencies | 20 | 20 |
| **Total** | **100** | **100** |

### Fault Detection Rate

\[
Detection\ Rate=
\frac{Detected\ Faults}{Injected\ Faults}\times100
\]

\[
=\frac{100}{100}\times100=100\%
\]

The validation framework detected all 100 deliberately injected faults in the tested fault model.

This result measures detection performance against the implemented fault-injection scenarios, not every possible real-world data corruption.

---

## 10. Dataset Versioning and Reproducibility

Dataset releases are managed through a structured release workflow using DVC pipeline definitions, experiment metadata, and SHA-256 checksums.

### Dataset Release Structure

Each dataset release contains:

```text
data/
├── v1/
│   ├── trajectories.csv
│   ├── episodes.csv
│   └── manifest.json
│
├── v2/
│   ├── trajectories.csv
│   ├── episodes.csv
│   └── manifest.json
│
└── v3/
    ├── trajectories.csv
    ├── episodes.csv
    └── manifest.json
```

### SHA-256 Integrity Verification

The release module computes SHA-256 checksums for the trajectory and episode datasets.

A snapshot identifier is generated using the dataset checksums and release configuration.

Each benchmark result is associated with:

- Dataset version.
- Dataset snapshot identifier.
- Trajectory SHA-256 checksum.
- Episode metadata SHA-256 checksum.
- Simulation backend.

This provides a traceable relationship between experiment configurations, collected datasets, and benchmark results.

### DVC Pipeline

The `dvc.yaml` file defines the following stages:

1. Collection of versioned datasets.
2. Dataset validation.
3. Performance evaluation.
4. Fault injection.
5. Benchmark result aggregation.

DVC provides pipeline and data-artifact tracking. Its storage remote must be configured separately to share dataset caches across machines.

---

## 11. Project Structure

```text
mujoco-robotics-benchmark/
│
├── mjbench/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── controllers.py
│   ├── kinematics.py
│   ├── mjcf.py
│   ├── sim.py
│   ├── tasks.py
│   ├── rollout.py
│   ├── collect.py
│   ├── evaluate.py
│   ├── schema.py
│   ├── release.py
│   │
│   └── validation/
│       ├── __init__.py
│       ├── validators.py
│       └── faults.py
│
├── tests/
│   ├── conftest.py
│   ├── test_kinematics.py
│   ├── test_mujoco_backend.py
│   ├── test_rollout.py
│   ├── test_release.py
│   └── test_dataset_validation.py
│
├── reports/
│   ├── fault_detection.json
│   ├── validation_v1.json
│   ├── validation_v2.json
│   └── validation_v3.json
│
├── results/
│   ├── v1/
│   ├── v2/
│   ├── v3/
│   └── benchmark_summary.csv
│
├── params.yaml
├── dvc.yaml
├── pytest.ini
├── requirements.txt
├── .dvcignore
├── .gitignore
└── README.md
```

---

## 12. Installation and Setup

### Prerequisites

- Python 3.10 or newer.
- Git.
- MuJoCo Python package.
- Visual Studio Code (optional).

### Clone the Repository

```bash
git clone https://github.com/snehasri-gajavalli/mujoco-robotics-benchmark.git

cd mujoco-robotics-benchmark
```

### Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv

.venv\Scripts\activate
```

**Linux/macOS:**

```bash
python -m venv .venv

source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

---

## 13. Running the Framework

### Execute the Complete Benchmark Pipeline

```bash
python -m mjbench all
```

This command collects datasets, validates them, evaluates controller performance, executes fault detection, and aggregates the results for v1, v2, and v3.

### Execute Individual Operations

Collect a dataset:

```bash
python -m mjbench collect --version v1
```

Validate a dataset:

```bash
python -m mjbench validate --version v1
```

Evaluate controller performance:

```bash
python -m mjbench evaluate --version v1
```

Verify dataset integrity:

```bash
python -m mjbench verify --version v1
```

Run fault injection:

```bash
python -m mjbench fault-eval --version v1
```

Aggregate benchmark results:

```bash
python -m mjbench aggregate
```

### Run Automated Tests

```bash
python -m pytest -v
```

The test suite covers kinematics, the MuJoCo backend, rollout execution, dataset releases, and validation behavior.

### DVC Pipeline Execution

Initialize DVC once if it has not already been initialized:

```bash
dvc init
```

Reproduce the configured pipeline:

```bash
dvc repro
```

Inspect pipeline dependencies:

```bash
dvc dag
```

View tracked metrics:

```bash
dvc metrics show
```

A DVC remote must be configured separately for sharing cached datasets.

---

## 14. Engineering Design Decisions

### Paired Scene Generation

Simulation scenes are generated using task, seed, and episode configuration independently of the selected controller.

This allows controller variants to be evaluated against corresponding scene conditions.

### Dataset-Driven Evaluation

Performance evaluation operates on the collected dataset files and episode metadata.

This separates data collection from metric calculation and supports repeatable evaluation.

### Independent Integrity Verification

SHA-256 checksums provide an independent release-integrity record alongside DVC's own data tracking mechanisms.

### Modular Architecture

Simulation, controller implementations, data collection, evaluation, validation, and release management are maintained in separate modules.

This makes individual components easier to test and extend.

---

## 15. Current Scope and Limitations

The current implementation focuses on simulation-based robotics benchmarking and dataset quality engineering.

- The framework has been executed using the MuJoCo backend.
- The pick-and-place grasping interaction uses a simplified contact/latching abstraction rather than a fully modeled physical gripper grasp.
- Physical robotic hardware validation has not been performed.
- Simulation-to-reality transfer has not been established.
- ROS2 and NVIDIA Isaac Sim integration are outside the current implementation.

These limitations provide clear directions for further development.

---

## 16. Future Enhancements

- Integrate ROS2 for communication with physical robotic systems.
- Extend simulation support to NVIDIA Isaac Sim.
- Validate simulated trajectories against physical robot measurements.
- Implement system identification and robot calibration workflows.
- Improve grasping and contact modeling.
- Extend benchmarking to additional manipulation policies and robotic configurations.
- Develop cross-simulator evaluation and dataset harmonization.

---

## 17. Author

**Snehasri Gajavalli**

GitHub: [snehasri-gajavalli](https://github.com/snehasri-gajavalli)

Repository: [MuJoCo Robotics Benchmarking & Dataset Validation Framework](https://github.com/snehasri-gajavalli/mujoco-robotics-benchmark)

