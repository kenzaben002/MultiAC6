# MultiAC6: a guide to the repository

Branch: `cross-q` (Annex D), made from `sbx-work`. State described for `sbx-work`: commit `ef6f5c6` ("Add .gitignore"), 2026-12-11, plus the **uncommitted switch of the simulated robot from the Franka Panda to a UR5e with a Robotiq Hand-E gripper** (Annex C).

MultiAC6 trains two reinforcement learning (RL) agents that work together to deform a soft foam tube held by a robot arm. The paper used a Franka Panda; on this branch the simulation now uses a UR5e (Annex C). Agent<sub>o</sub> picks the gripper's starting orientation once. Agent<sub>p</sub> then moves the gripper step by step until four tracked points on the tube match a target shape. The paper is Daniel et al., *Multi Actor-Critic DDPG for Robot Action Space Decomposition*, IEEE RA-L 9(2), 2024.

On `main`, both agents were trained with a hand-written PyTorch DDPG run in parallel over MPI. On `sbx-work` they are trained with the DDPG from **sbx** (Stable Baselines Jax). Annex A covers that migration, Annex B explains sbx, and Annex C covers the robot switch.

**Branch `cross-q`:** a copy of `sbx-work` where both agents are trained and loaded with sbx's **CrossQ** instead of its DDPG, to compare the two; `sbx-work` keeps the DDPG version. Annex D covers this switch. Sections 1 to 9 and Annexes A to C describe the DDPG version; where they differ on `cross-q`, Annex D says so.

---

## Contents

1. [Big picture](#1-big-picture)
2. [Repository map: every file and how they connect](#2-repository-map)
3. [Getting started](#3-getting-started)
4. [The simulated scene: URDFs, VTK mesh, anchors](#4-the-simulated-scene)
5. [RL architecture: environments, observations, actions, rewards](#5-rl-architecture)
6. [Algorithm and hyperparameter choices](#6-algorithm-and-hyperparameter-choices)
7. [Config file reference](#7-config-file-reference)
8. [Run folders in `trains_tests/`](#8-run-folders)
9. [Known pitfalls](#9-known-pitfalls)
- [Annex A: from the hand-written DDPG to sbx](#annex-a-from-the-hand-written-ddpg-to-sbx)
- [Annex B: how sbx works and what it needs](#annex-b-how-sbx-works-and-what-it-needs)
- [Annex C: switching the simulated robot to the UR5e](#annex-c-switching-the-simulated-robot-to-the-ur5e)
- [Annex D: from sbx DDPG to sbx CrossQ (branch `cross-q`)](#annex-d-from-sbx-ddpg-to-sbx-crossq-branch-cross-q)
- [Annex E: names after the robot and the algorithm](#annex-e-names-after-the-robot-and-the-algorithm)

---

## 1. Big picture

```mermaid
flowchart LR
    DB[(db.txt<br/>target shapes +<br/>tube/gripper params)] --> ENV
    subgraph Episode
      AO[Agent_o<br/>CrossQ, 18 → 3<br/>runs once at reset] -->|initial gripper<br/>Euler angles| ENV[UR5eFriteEnvComplete<br/>PyBullet: UR5e + soft tube]
      ENV -->|obs: gripper pos/vel,<br/>4 tracked points, 4 goal points| AP[Agent_p<br/>CrossQ, 30 → 3<br/>runs every step]
      AP -->|Δ position in [-1,1]³| ENV
    end
    ENV -->|reward = −max distance<br/>done if < threshold| AP
```

- **The object** is a 1.03 m foam tube ("frite" is French for pool noodle). It is a PyBullet soft body (Neo-Hookean FEM, 70 nodes, 104 tetrahedra), fixed to a cube at the bottom and held by the gripper at the top.
- **The task**: four points along the tube must reach four goal positions (12 numbers), each within `distance_threshold`, which is 5 cm or 3 cm.
- **The decomposition**:
  - Agent<sub>o</sub> handles orientation: 3 Euler angles, chosen once per episode.
  - Agent<sub>p</sub> handles position: a 3D gripper displacement, repeated each step.
  - The baseline it is compared with is a single agent that controls all 6 degrees of freedom (6-DOF). That baseline is `AC6` in the run folders, and `AC3` is the 3-DOF version.
- **Sim-to-real**: in `test_real` mode the same policy drives the real Panda via ROS. Observations then come from motion capture instead of PyBullet.

---

## 2. Repository map

### 2.1 Top level

| Path | Purpose |
|---|---|
| `README.md` | Paper abstract, install, and run commands for this branch (`--n_envs` instead of `mpirun -n 32`). |
| `requirements.txt` | Python dependencies. `sbx-rl`, `jax` and `gymnasium` were added on this branch. `torch` and `mpi4py` are still needed by the legacy scripts. |
| `Images/` | README figures: framework diagram, video cover, demo image. |
| `Additional_results/Table_I–III.png` | Extra result tables from the paper. |
| `DDPG_GPU_MPI/` | All the code. **Run every command from this folder**, because paths such as `urdf/plane.urdf` and `./trains_tests/...` are relative to it. |

### 2.2 `DDPG_GPU_MPI/`: entry points and RL code

| File | Role | Uses | Used by |
|---|---|---|---|
| `main_json.py` | **Main entry point for Agent<sub>p</sub>** (and for MultiAC6 as a whole). Modes: `train`, `test`, `test_real`, `generate_db`. Builds the env, trains or loads an sbx CrossQ (DDPG on `sbx-work`), logs results. | `sbx_utils`, `database_frite`, `json_decoder`, `environment`, reward wrappers | you (CLI) |
| `main_rotation_gripper.py` | **Entry point for Agent<sub>o</sub>**. Modes: `train`, `test`. Its env is pure NumPy with no physics. | `sbx_utils`, `database_frite`, `json_decoder`, `UR5eFriteEnvRotationGripper` | you (CLI) |
| `sbx_utils.py` | **New on this branch.** The glue between the custom envs and sbx: `BulletEnvAdapter`, `EpisodeLoggerCallback`, `make_crossq`, `load_crossq`, `save_model`, `predict` (on `sbx-work`: `make_ddpg`, `load_ddpg` and the OU noise). | `sbx`, `stable_baselines3`, `gymnasium` | both `main_*.py` |
| `database_frite.py` | `Database_Frite`: loads `db.txt` into a dict keyed by the 18-value parameter tuple, samples random targets, and generates new databases by moving the simulated gripper to random points. | the env (via `set_env`) | mains, envs |
| `json_decoder.py` | `JsonDecoder`: loads `config.json`. `config_dir_name` (the folder that holds the config) is the base path for **every** other file: db, vtk, weights, logs. | — | everything |
| `ddpg.py` | **Legacy.** Hand-written PyTorch `DDPGagent` (actor, critic, targets, replay memory, MPI gradient sync). The two main scripts no longer use it. | `models`, `utils`, `mpi4py`, `torch` | `main_box.py`, `main_test_database_json.py` |
| `models.py` | **Legacy.** PyTorch `Actor` and `Critic`: two hidden layers of 256 units each with ReLU; tanh output for the actor. | `torch` | `ddpg.py` |
| `utils.py` | **Legacy.** MPI `sync_networks` (broadcast parameters), `sync_grads` (all-reduce gradients), `OUNoise`, `Memory` (a deque replay buffer), `NormalizedEnv` (unused). | `mpi4py`, `torch` | `ddpg.py` |
| `check_family_reach.py` | **New on this branch.** Offline check of each tilt family's position box: starts an episode as in training, tilts, moves toward box points in training-sized steps, and times the tube's settling. `--mode corners` (box corners), `--mode search` (widest box side that stays fast), `--mode probe` (watch one point for 60 s: tube and joint motion, contacts, snapshots), `--mode diagnose` (same point, one change at a time). `--gui` opens the PyBullet window (VNC). Works on the Panda code too. See `UR5E_CHANGES_LOG.md`, problem 9. | env, `database_frite`, `json_decoder` | you (CLI) |
| `main_box.py` | **Legacy debug tool.** Tests whether the corners of the pose space are reachable by inverse kinematics (IK). Still imports `DDPGagent` and MPI. | old stack | you |
| `main_test_database_json.py` | **Legacy.** Tests a trained Agent<sub>p</sub> on a database, with selection and trajectory logs. Not migrated: it still loads `actor.pth` and `critic.pth`. | old stack | you |

### 2.3 `DDPG_GPU_MPI/gym_ur5e_frite/`: the Gym package

| File | Role |
|---|---|
| `__init__.py` | Registers `UR5eFriteEnvComplete-v0` and `UR5eFriteEnvRotationGripper-v0` with **old `gym`**. `gym.make(name, ...)` resolves through here. |
| `envs/__init__.py` | Exports the env classes and reward wrappers. |
| `envs/environment.py` | `Environment`: connects PyBullet (GUI or DIRECT), resets the deformable world, sets gravity and `numSubSteps`. It runs `p.stepSimulation()` in a **background thread**, so physics runs continuously and is not stepped by the RL loop. |
| `envs/ur5e_frite_env_complete.py` | **The main environment** (about 1,900 lines). Loads the plane, UR5e, cube and tube; anchors the tube; defines spaces; applies actions through IK; waits for the tube to settle; builds observations; hosts the frozen Agent<sub>o</sub> (now an sbx model); contains the full ROS real-robot path. |
| `envs/ur5e_frite_env_wrapper_reward_max.py` | Reward = −max over the 4 points of the distance to the goal. Also detects explosions (a point more than 2 m from its goal). **This is the reward used in the paper.** |
| `envs/ur5e_frite_env_wrapper_reward_mean.py` | Reward = −mean distance. |
| `envs/ur5e_frite_env_wrapper_reward_dtw.py` | Reward = −sum of distances (named "dtw" in the code). |
| `envs/ur5e_frite_env_rotation_gripper.py` | Agent<sub>o</sub>'s env. No physics; the reward is the distance between the chosen and desired Euler angles. |
| `envs/ur5e_robot.py` | `UR5eArm` (was `PandaArm`; drives the **UR5e**, see Annex C): loads `urdf/ur5e/ur5e_gripper.urdf`, finds joints and links by name, reads joint limits from the URDF, does IK with `IK_DH_UR5e.incremental_ik` (`ik_dh_ur5e.py`) and FK with the UR5e DH model (`forward_K`), executes joint targets, reads end-effector pose and velocity. End effector = link `ee_link`. |
| `envs/ik_dh.py` | `IK_DH`: Panda-only. Builds symbolic forward kinematics and the Jacobian from Franka's **Craig DH parameters** with SymPy and solves IK incrementally. **No longer used** since the UR5e switch; kept for the Panda. |
| `envs/ik_dh_ur5e.py` | `IK_DH_UR5e`: the same method as `IK_DH` (symbolic DH with SymPy, symbolic Jacobian, numba, `incremental_ik` from the home pose) for the UR5e's standard DH parameters plus the URDF's fixed transforms. Built once by the env (`create_IK_DH()`) and used by `UR5eArm.calculateInverseKinematics`. See `UR5E_CHANGES_LOG.md`, problem 4. |
| `envs/debug_gui.py` | Draws text, lines, crosses and boxes in the PyBullet GUI. |
| `envs/urdf/` | Robot and scene models (section 4). |
| `envs/vtk/frite.vtk` | Default tetrahedral mesh of the tube. `vtk/meshes/parallelepiped_cell_size_*.vtk` are alternative meshes of a block-shaped object. |

### 2.4 How the files connect at runtime

```mermaid
flowchart TD
    CLI["python main_json.py --mode train --config_file .../config.json"] --> JD[JsonDecoder]
    JD --> MJ[main_json.main]
    MJ -->|train| VE["DummyVecEnv / SubprocVecEnv<br/>(n_envs copies)"]
    VE --> AD[sbx_utils.BulletEnvAdapter]
    AD --> RW[RewardMax / Mean / DTW wrapper]
    RW --> PE[UR5eFriteEnvComplete]
    PE --> ENVPB[environment.Environment<br/>PyBullet + stepping thread]
    PE --> PA["ur5e_robot.UR5eArm (UR5e)<br/>IK_DH_UR5e IK + DH forward_K"]
    PE -->|builds once| IK[ik_dh_ur5e.IK_DH_UR5e]
    PA --> IK
    PE --> DBF[database_frite.Database_Frite] --> DBT[(db.txt)]
    PE -->|orientation index = 2| AO["sbx CrossQ.load<br/>env_rotation_gripper/model.zip"]
    PE --> VTK[(frite.vtk)]
    PE --> URDF[(urdf/*.urdf)]
    MJ --> SBX["sbx CrossQ<br/>(make_crossq / load_crossq)"]
    SBX --> CB[EpisodeLoggerCallback] --> OUT[(mean/min/max_rewards.txt<br/>log_main_json.txt<br/>env_panda/model.zip<br/>model_best.zip)]
```

Agent<sub>o</sub> training (`main_rotation_gripper.py`) follows the same pattern with `UR5eFriteEnvRotationGripper` and no PyBullet. Its output is `env_rotation_gripper/model.zip`.

---

## 3. Getting started

### 3.1 Install

The original setup is Ubuntu 20.04 with Python 3, plus ROS Noetic for the real robot. JAX with GPU needs Linux or WSL2; on native Windows, JAX runs on CPU only.

```bash
virtualenv ve_rl --python=python3
source ve_rl/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# GPU JAX (Linux, CUDA 12):
pip install -U "jax[cuda12]"
```

Check the install:

```bash
python -c "import sbx, jax; print(sbx.__version__, jax.devices())"
```

### 3.2 The run-folder convention

Every run is one folder containing `config.json`. The code reads and writes everything relative to that folder:

```
<run_folder>/
├── config.json              # all parameters (section 7)
├── db.txt                   # target deformations (train / test)
├── frite.vtk                # tube mesh
├── db_selected_save.txt     # targets for test_real only
├── env_rotation_gripper/
│   └── model.zip            # Agent_o (sbx). Old runs hold actor.pth + critic.pth
├── env_panda/
│   ├── model.zip            # Agent_p (sbx), last save. Old runs hold actor.pth + critic.pth
│   ├── model_best.zip       # round with the best mean training reward
│   └── checkpoints/         # model_round_XXX.zip, if ddpg.checkpoint_interval > 0
└── (written) log_main_json.txt, log_env_rank<N>.txt, mean/min/max_rewards.txt, generate_db.txt
```

### 3.3 Typical workflow (sbx branch)

```bash
cd DDPG_GPU_MPI

# 0) (optional) generate a database of reachable target shapes
python main_json.py --mode generate_db --config_file ./trains_tests/simulation/generate_db/with_orientation/small/config.json
#    -> writes generate_db.txt; copy it into a run folder as db.txt

# 1) train Agent_o (fast, no physics). No --n_envs: its config already holds the total, 1920 episodes
python main_rotation_gripper.py --mode train --config_file ./trains_tests/simulation/train/Agent_o/config.json
#    -> trains_tests/simulation/train/Agent_o/env_rotation_gripper/model.zip

# 2) copy Agent_o into the Agent_p folder (needed only if orientation index = 2)
mkdir -p ./trains_tests/simulation/train/Agent_p/reward_max/env_rotation_gripper
cp ./trains_tests/simulation/train/Agent_o/env_rotation_gripper/model.zip \
   ./trains_tests/simulation/train/Agent_p/reward_max/env_rotation_gripper/

# 3) train Agent_p (slow: soft-body physics). Parallel envs set by "crossq": {"n_envs": N},
#    or by --n_envs N on the command line, which replaces `mpirun -n N`
#    n_episodes is the TOTAL with n_envs = 1, not per MPI rank as in the paper (Annex A.4, point 7)
#    reward_max, reward_mean, reward_dtw, AC3 and AC6 have n_envs = 32 in their config
#    add --no_wandb (here or in step 1) to train without logging to W&B
python main_json.py --mode train --config_file ./trains_tests/simulation/train/Agent_p/reward_max/config.json

# 4) copy both model.zip files into a test folder, then test in simulation
python main_json.py --mode test --config_file ./trains_tests/simulation/test/MultiAC6/small_0_05/config.json --gui true

# 5) real robot (ROS Noetic + panda_controllers; uncomment the ROS imports first, see section 9)
python main_json.py --mode test_real --config_file ./trains_tests/real/MultiAC6/config.json --gui true
```

**Important:** the weights shipped in `trains_tests/` are PyTorch `actor.pth` and `critic.pth` files. The sbx code loads `model.zip` and **cannot read them**. To reproduce the paper's numbers with the shipped weights, use `main` (or a conversion script, which is not written yet). On this branch you have to retrain first. See Annex A.5.

### 3.4 What test mode prints

For each episode, test mode prints the initial error, each action, and the distance error at each step. At the end it prints `nb dones` (successes out of `n_episodes`), mean, sum, std, min and max of the final error, and the initial error statistics. The same text goes to `log_main_json.txt`.

---

## 4. The simulated scene

`reset_env_bullet()` loads these objects into a deformable PyBullet world, in this order:

| Object | File | Placement | Notes |
|---|---|---|---|
| Ground | `urdf/plane.urdf` (+ `plane100.obj`, `plane.mtl`, `checker_blue.png`) | z = −0.85 m, fixed | Visual mesh only; lateral friction 1. |
| UR5e arm + Hand-E | `urdf/ur5e/ur5e_gripper.urdf` (+ `meshes/ur5e/{visual,collision}/*`, `meshes/hande/*`) | origin, fixed base | 6 revolute joints (±2π, elbow ±π) and 2 prismatic finger joints (0–0.025 m). Initial joints are solved so the end effector starts exactly where the Panda's did (Annex C.3). |
| *(previous)* Panda arm | `urdf/franka_panda/panda.urdf` | not loaded | Kept in the repo. Annex C.6 explains how to switch back. |
| Pedestal cube | `urdf/my_cube.urdf` (+ `meshes/cube.obj`) | under the gripper, from the floor up | Box 0.1 × 0.1 × 0.365 m, lateral friction 10, fixed. Holds the bottom of the tube. |
| Foam tube | `<run>/frite.vtk` | on top of the cube, rotated 45° about z | Loaded with `p.loadSoftBody`: mass 0.2 kg, Neo-Hookean, self-collision on, friction 0.5. |

### 4.1 Why each model is there

- **`ur5e_gripper.urdf`** gives PyBullet the arm's kinematic chain, joint limits, and the links used for anchors: `ee_link` (the point between the Hand-E fingers, 0.1365 m beyond the flange) is the end effector, and `hande_left_finger` / `hande_right_finger` are the fingers. Their indices are looked up by name at load time. IK is done by `IK_DH_UR5e` (`ik_dh_ur5e.py`); the action-validity check uses the analytic UR5e DH model (`UR5eArm.forward_K`). With the Panda, link 9 was the end effector, links 10 and 11 the fingers, and IK used `IK_DH` (Craig DH, `d7` = 0.2104 m).
- **`my_cube.urdf`** is a rigid, fixed pedestal. The tube's bottom nodes (0, 2, 3, 4, 5) are pinned to it with `createSoftBodyAnchor`.
- **`plane.urdf`** is visual context and a floor.
- **`frite.vtk`** is a Gmsh tetrahedral cylinder: radius 3.5 cm, height 1.03 m, 70 points, 104 cells. Node 0 is the bottom centre and node 1 the top centre. The top nodes are anchored to the gripper: node 1 to the end effector, node 6 to the left finger, node 9 to the right finger. The finger anchor offsets were tuned for the Panda's finger frames, but PyBullet ignores them for this tube (Annex C.5).

### 4.2 Material model

`E` (MPa) and `NU` come from config or db and are converted to Lamé parameters:
λ = E·ν / ((1+ν)(1−2ν)), μ = E / (2(1+ν)), with E scaled ×10⁶. The default is E = 2.5, NU = 0.3. Code comments mention a white tube at E ≈ 0.1 MPa and a black one at E ≈ 35–40 MPa.

### 4.3 The four tracked points

`id_frite_to_follow = [[31,15],[13,10],[18,14],[28,53]]` lists pairs of front-surface nodes, from bottom to top. For each pair the env:

1. averages the two nodes;
2. computes a surface normal from the matching `under_id_frite_to_follow` pair;
3. shifts the average 7 mm along that normal (half the thickness of a mocap marker).

This places each simulated point where the real motion-capture marker sits, which is one of the sim-to-real choices. The 4 resulting points (12 numbers) form both the state of the tube and the goal format.

### 4.4 Physics timing

- `Environment` steps PyBullet in a background thread (`time_step_sleep` = 1 ms between calls, `numSubSteps` = `n_substeps` = 15).
- After each action, `wait_until_frite_deform_ended()` polls the tracked nodes until they move less than 0.1 mm between polls, with a 60 s cap.
- So **one RL step = one quasi-static move**: move the gripper, then wait for the tube to settle. The policy never sees transient dynamics, which also matches how the real robot is driven.
- The cap is in **real seconds**, not simulated time, so a loaded machine makes waits longer.
- With several envs, **each step waits for the slowest env**: sbx steps the 32 envs together (and the old MPI code synchronised the ranks at every update). One env at the 60 s cap holds all of them. Positions where the tube settles slowly therefore cost the whole training, not one env. This happened with the UR5e before its Hand-E collision shapes were removed; see `UR5E_CHANGES_LOG.md`, problem 9.

---

## 5. RL architecture

### 5.1 Environment API (custom, pre-Gymnasium)

The envs do not use `reset()` and `step()`. They expose:

| Method | Returns | Meaning |
|---|---|---|
| `reset_env_bullet()` | — | Reload the whole PyBullet world. Slow; done every training episode and after an explosion. |
| `reset_bullet()` | `obs` (Agent<sub>o</sub> env) or `(obs, initial_error)` (reward wrappers) | Sample a target from the db, apply its tube parameters, set the initial gripper orientation, return the first observation. |
| `step_bullet(action, rank, episode, step)` | `obs, reward, done, info` (old 4-tuple) | Apply the action, wait for the tube to settle, compute the reward in the wrapper. `info` holds `distance_error`, `is_success` and `exploded`. |
| `reset_ros()`, `step_ros()` | same | Real-robot equivalents. |

`BulletEnvAdapter` (Annex B) translates this API to Gymnasium for sbx.

### 5.2 Agent<sub>p</sub>: the position agent (`UR5eFriteEnvComplete` + reward wrapper)

**Action** (`action_space.index`):

| index | dim | Meaning |
|---|---|---|
| 0 = `3d` | 3 | Δx, Δy, Δz ∈ [−1, 1]. New position = current + action × `max_vel` (1) × `dt`, clipped to `pos_space`. Orientation is kept. |
| 1 = `6d` | 6 | Same, plus Δ Euler angles × `dt`, clipped to ±0.5 rad around the initial orientation [−π, 0, 0]. |

`dt = time_step × n_substeps × dt_factor × factor_dt_factor` = 0.003 × 15 × 1 × 1 = **0.045**. So one step moves the gripper at most 4.5 cm per axis (and 0.045 rad per axis in 6D). Small steps keep the IK reliable and the tube quasi-static.

An action is executed only if all three checks pass; otherwise it is skipped and the skip is logged in `log_env_rank*.txt`:
1. the IK solution is within joint limits;
2. its FK position (`UR5eArm.forward_K`, UR5e DH model) is inside `pos_space`;
3. it lands within 1 cm of the requested position.

**Observation** (`get_obs_bullet`):

| Block | 3D (30 values) | 6D (36 values) |
|---|---|---|
| gripper position (x, y, z) | 0–2 | 0–2 |
| gripper orientation (Euler) | — | 3–5 |
| gripper linear velocity | 3–5 | 6–8 |
| gripper angular velocity | — | 9–11 |
| current position of the 4 tracked points | 6–17 | 12–23 |
| goal position of the 4 points | 18–29 | 24–35 |
| (optional) E, NU | +2 if `add_frite_parameters` | +2 |

`pos_of_mesh_in_obs` (6 or 12) is where the wrappers find the tracked points. The observation is **goal-conditioned**: the target is part of the state, so one policy handles every target in the database.

**Reward** (`reward_index`, computed in the wrapper):

| index | Wrapper | Reward | Success test (`done`) |
|---|---|---|---|
| 0 | Mean | −(1/4) Σ dᵢ | mean < threshold |
| 1 | **Max** (paper) | −maxᵢ dᵢ | **every** point < threshold |
| 2 | DTW | −Σ dᵢ | sum < threshold |

Here dᵢ is the Euclidean distance between tracked point i and its goal. The reward is dense and always ≤ 0. The max reward targets the worst point, so the agent cannot trade a large error at one point for small errors at the others. The `MultiAC6Star/reward_*` test folders compare the three.

**Explosion guard**: if any dᵢ > 2 m, the soft-body simulation has blown up. The wrapper then sets `info['exploded'] = True`, and the episode is discarded and the world reloaded (Annex A.3).

**Targets**: each reset samples a random (parameter set, deformation) pair from `db.txt` using the env's seeded `np_random`. The parameter set also resets `pos_space` and `goal_space`, the tube's E/NU, `dt`, and the desired initial orientation.

### 5.3 Agent<sub>o</sub>: the orientation agent (`UR5eFriteEnvRotationGripper`)

| | |
|---|---|
| Observation (18) | current angles to add (3) + goal points (12) + desired angles from the db (3) |
| Action (3) | Euler angles to add ∈ [−1, 1] rad (`dt` = 1 here, so the action is the angle) |
| Reward | −‖action·dt − desired‖ |
| Done | distance < threshold (0.0175, 0.0349 or 0.0524 rad, i.e. 1°, 2°, 3°) |
| Physics | none. Very fast, so 100 steps per episode × 60 episodes is cheap. |

**How MultiAC6 uses it**: when `orientation_gripper.index = 2` (`from_agent`), `UR5eFriteEnvComplete` loads Agent<sub>o</sub> as a **frozen** sbx model. At every reset it calls `predict([0,0,0] + goal + desired)` and rotates the gripper by the result **before** Agent<sub>p</sub> starts. The other options are `0 = from_initial` (no rotation, as in AC3/AC6) and `1 = from_db` (the database's ground-truth rotation; used in the Agent<sub>p</sub> training configs and in `MultiAC6Star`).

> **Note on Agent<sub>o</sub>'s input.** As coded, the desired angles are both part of the observation (indices 15–17) and the reward target. The agent can therefore score well by copying them. Check that this matches the paper's intent. If Agent<sub>o</sub> should infer the orientation from the goal shape alone, those 3 inputs would have to be removed.

### 5.4 Episode lifecycle in training (Agent<sub>p</sub>)

```mermaid
sequenceDiagram
    participant SBX as sbx CrossQ
    participant AD as BulletEnvAdapter
    participant W as Reward wrapper
    participant E as UR5eFriteEnvComplete
    SBX->>AD: reset()
    AD->>E: reset_env_bullet() (reload world)
    AD->>W: reset_bullet()
    W->>E: sample target, set params, Agent_o orientation
    W-->>AD: obs, initial_error
    loop until n_steps / exploded (done does not stop it)
      SBX->>AD: step(a sampled from the policy π(·|obs))
      AD->>W: step_bullet(a)
      W->>E: IK move, wait for the tube to settle
      W-->>AD: obs, −max d, done, info
      AD-->>SBX: obs, r, terminated, truncated, info
      SBX->>SBX: store transition, gradient_steps updates
    end
```

---

## 6. Algorithm and hyperparameter choices

### 6.1 Why DDPG

- **Continuous actions** (gripper displacements) rule out DQN-style methods. DDPG was the standard deterministic actor-critic for continuous control when this work started.
- **Off-policy with a replay buffer**: every soft-body step costs seconds, because the code waits for the tube to settle. Reusing each transition many times is essential, so on-policy methods such as PPO would need far more samples.
- **Deterministic policy**: at test time, and on the real robot, the actor gives one repeatable action per state, with no sampling.
- **Multi actor-critic** (the paper's contribution): splitting orientation from position gives each agent a smaller action space. The paper reports a 66% higher success rate than the single 6-DOF agent.

TD3 or SAC (both available in sbx) would be natural next steps, with twin critics and less Q overestimation. Section B.6 shows the one-line change.

### 6.2 DDPG update, as implemented

Critic: minimise (Q(s,a) − y)², with y = r + γ(1 − done) Q′(s′, μ′(s′)).
Actor: maximise Q(s, μ(s)).
Targets: θ′ ← τθ + (1 − τ)θ′ after every update.

### 6.3 Hyperparameters (identical in the old and the sbx code)

This table is DDPG's. On `cross-q`, CrossQ uses ManeuverNet's hyperparameters instead (Annex D.3).

| Parameter | Value | Where set | Why this value |
|---|---|---|---|
| Hidden layers | 2 × 256, ReLU | `models.py` / `net_arch=[256,256]` | Standard DDPG/TD3 size; enough for a 30-dim input and a smooth mapping. |
| Actor output | tanh → [−1, 1] | both | Matches `action_space`; the env scales by `dt`. |
| Actor learning rate | 1e-4 | `ddpg.py` / `learning_rate` | Lillicrap et al. 2015 default; a slower actor keeps policy updates stable while the critic learns. |
| Critic learning rate | 1e-3 | `ddpg.py` / `qf_learning_rate` | Lillicrap default; the critic must track a moving target faster than the actor moves. |
| γ (discount) | 0.99 | both | Horizon of about 100 steps, long enough for multi-step shaping in a 300-step episode. |
| τ (soft update) | 0.01 | both | 10× Lillicrap's 0.001, so targets follow faster. Chosen because the data budget per run is small. |
| Replay size | 50,000 | `config.json` `max_memory_size` | About 170 episodes of 300 steps; holds recent data without stale early transitions. |
| Batch | 128 (paper); `reward_max`: 4096 | `config.json` `batch_size` | Common choice; on the old code it was per MPI rank, so one update used 32 × 128 = 4096 samples, which `reward_max` now matches with `gradient_steps` = 1 (Annex A.4, point 2). |
| Learning starts | after `batch_size` transitions | `ddpg.py` check / `learning_starts` | Update as soon as one batch exists. |
| Exploration | Ornstein–Uhlenbeck, μ = 0, θ = 0.15, σ = 0.3, no decay | `utils.OUNoise` / `make_action_noise` | Temporally correlated noise gives smooth exploratory gripper paths; σ = 0.3 is 30% of the action range. |
| Gradient steps per env step | 1 | old loop / `train_freq=1, gradient_steps=1` | One update per transition. |
| Episodes × steps (train) | Agent<sub>p</sub>: 100 rounds × 32 envs × 300 steps; Agent<sub>o</sub>: 1920 × 100 (paper: 100 × 300 and 60 × 100 on each of 32 MPI ranks) | `env_train` | Limited by simulation cost. The old code ran 32 MPI ranks in parallel, so the config's value was per rank: see Annex A.4, point 7. |
| Steps (test) | 30 in simulation, 8 on the real robot | `env_test.n_steps` | Few steps on the real robot for safety and time. |
| Success threshold | 0.05 or 0.03 m (Agent<sub>p</sub>); 1–3° (Agent<sub>o</sub>) | `distance_threshold` | Test folders are named for it (`small_0_05` means small workspace, 5 cm). |
| Seed | 9527 (+ rank) | `random_seed` | Reproducibility. |

Not used: observation or reward normalisation, batch norm, prioritised replay, or HER. Observations are raw metres and m/s.

---

## 7. Config file reference

Paths are written as `section.key`.

| Key | Meaning |
|---|---|
| `env.pybullet_parameters.time_step`, `n_substeps`, `time_step_sleep` | Physics timing (sets `dt`). |
| `env.frite_parameters.E`, `NU` | Default tube material (the db overrides it at each reset). |
| `env.frite_parameters.id_frite_to_follow`, `under_id_frite_to_follow` | Mesh node pairs for the 4 tracked points and their normals. |
| `env.ur5e_parameters.orientation_gripper.index` | 0 from_initial, 1 from_db, **2 from_agent (MultiAC6)**. |
| `env.rotation_gripper_parameters` | Agent<sub>o</sub>'s env name, plus `num_states` and `num_actions`. Only the legacy loader used the last two. |
| `env.reward_parameters.reward_index`, `distance_threshold` | 0 mean, **1 max**, 2 dtw; success threshold. |
| `env.is_ros_version` | `true` = real robot (ROS) path; `false` = PyBullet. |
| `env.do_reset_env` | In test: reload the world at each episode. |
| `env.is_graphic_mode` | Draw the graphic boxes and run a thread that updates the tracked-point crosses. |
| `env.random_seed` | Seed. |
| `all_spaces.action_space.index` | 0 = 3D, 1 = 6D. |
| `all_spaces.goal_space`, `pose_space` (+ `_graphic`) | Workspace boxes (`x_up`, `x_down`, ... relative to the initial gripper position). The db's per-family boxes override them. |
| `all_spaces.observation_space.add_frite_parameters` | Append E and NU to the observation. |
| `env_train.n_episodes`, `n_steps` | Training budget. |
| `env_test.*` | Episodes, steps, GUI sleeps, `do_episode_hit_return`, `real.publish_init_pos_mesh`. |
| `ddpg.batch_size`, `max_memory_size`, `log_interval`, `load` | Used by sbx. `load: true` resumes from `model.zip`. |
| `ddpg.n_envs` | **New, optional (default 1).** Number of parallel simulations; replaces MPI ranks. With 1, `n_episodes` is the **total**, not per rank: see Annex A.4, point 7. |
| `ddpg.gradient_steps` | **New, optional (default 1).** Gradient updates per env step. |
| `crossq.early_stop` | **Branch `cross-q` only, optional (default false).** `true`: a training episode ends at the first success (`terminated=True`). `false`: it runs the full `n_steps`, as in the paper. Set to `true` in `train/Agent_o` and `train/Agent_p/reward_max`. Test mode is not affected. See Annex D.6. |
| `ddpg.checkpoint_interval` | **New, optional (default 0 = off).** Every N rounds, also saves the model to `checkpoints/model_round_XXX.zip` next to `model.zip`, never overwritten. `reward_max` uses 5 (20 files of about 3.4 MB). Whatever this value, the round with the best mean training reward is kept in `model_best.zip`. |
| `--n_envs N` (command line) | **New, optional.** Overrides `ddpg.n_envs` and sets `gradient_steps = N`, like `mpirun -n N` did: `n_episodes` rounds of N episodes, one update per transition. Prints a warning if `max_memory_size` cannot hold all `n_episodes × n_steps × N` transitions. Works for `main_json.py` and `main_rotation_gripper.py`. **Do not use it with `reward_max`'s current config**: it would set `gradient_steps = 32` on top of `batch_size = 4096` (A.4 point 2). |
| `ddpg.cuda` | **Ignored by sbx.** JAX picks the GPU if `jax[cuda]` is installed. |
| `database.name` | Usually `db.txt`. |
| `database.frite_parameters.parameters_array` | Families of deformations for `generate_db` (material, initial rotation, boxes, `nb_random_goal`). |
| `log.name` | Main log file name. |

### 7.1 `db.txt` format

For each family:
- **1 header line of 18 floats**: E, NU, time_step, factor_dt_factor, x_rot, y_rot, z_rot, the goal box (x_up, x_down, y_up, y_down, z_down), the pose box (same 5), nb_random_goal.
- Then **4 lines of 9 floats for each deformation**, one line per tracked point: mean point (3), normal-shifted point (3) which is the goal, and gripper position (3).

`generate_db` builds these by moving the simulated gripper to random points inside the goal box and recording the shape. Every target is therefore **reachable by construction**.

`db_selected_save.txt` (real mode) holds pairs of lines: 18 parameters, then 12 goal coordinates.

---

## 8. Run folders

`DDPG_GPU_MPI/trains_tests/` holds the paper's experiments. Every folder is a self-contained run (config, db, mesh, weights, logs). All shipped weights are PyTorch `.pth` files.

| Folder | What it is |
|---|---|
| `simulation/generate_db/{with,without}_orientation/{small,medium,large}` | Database generation configs and their output `generate_db.txt`, for 3 workspace sizes, with and without initial gripper rotation. |
| `simulation/train/Agent_o` | Agent<sub>o</sub> training (60 × 100, threshold 0.0524 rad). |
| `simulation/train/Agent_p/reward_{max,mean,dtw}` | Agent<sub>p</sub> training with each reward (3D, orientation from_db). |
| `simulation/train/AC3`, `AC6` | Single-agent baselines, 3-DOF and 6-DOF, no initial rotation. Same training settings as Agent<sub>p</sub> (100 × 32 episodes). |
| `simulation/test/MultiAC6/{small,medium,large}_{0_03,0_05}` | MultiAC6 test (Agent<sub>o</sub> + Agent<sub>p</sub>), by workspace size and threshold (3 or 5 cm). |
| `simulation/test/MultiAC6Star/reward_*/…` | Agent<sub>p</sub> with the **ground-truth** orientation from the db instead of Agent<sub>o</sub>; compares the 3 rewards. |
| `simulation/test/AC3`, `AC6` | Baseline tests. |
| `simulation/test/Agent_o/{size}_{threshold}_{steps}` | Agent<sub>o</sub> alone: thresholds 1°, 2°, 3°; 1 or 3 test steps. |
| `real/MultiAC6`, `MultiAC6Star`, `AC3`, `AC6` | Real-robot runs (`is_ros_version: true`, 8 steps). |
| `real/M_1_0_8`, `M_1_1_2`, `M_2` … `M_5` | Real-robot runs whose configs and mesh are identical to `real/MultiAC6`. The names probably encode the generalisation tests (other tube materials or lengths: 0.8 m, 1.2 m); the difference lives in the target files and the physical object. These folders add `db_selected_trajectory.txt` and `log_test_db_selected.txt`. |
| `real/db_trajectory.txt` | Shared trajectory file for the real tests. |

---

## 9. Known pitfalls

1. **`--gui` is `type=bool`.** Any non-empty string is `True`, including `--gui false`. To disable the GUI, leave the flag out.
2. **ROS imports are commented out** (the `"""` block at the top of `ur5e_frite_env_complete.py`). `test_real` and any config with `is_ros_version: true` fail with `NameError: rospy` until you uncomment them in a ROS environment.
3. **Old weights do not load.** sbx expects `env_panda/model.zip` and `env_rotation_gripper/model.zip`. Any config with orientation index 2 fails at env construction if Agent<sub>o</sub>'s `model.zip` is missing.
4. **`main_box.py` and `main_test_database_json.py` are not migrated.** They still need `torch`, `mpi4py` and `.pth` files.
5. **Start-up is slow** (SymPy IK set-up, then JAX JIT compilation on the first update). This is normal. With the UR5e, the SymPy set-up builds `IK_DH_UR5e` instead (about 5 s).
6. **Run from `DDPG_GPU_MPI/`**: the URDF search path is set from `environment.py`, but configs and logs use relative paths.
7. **With `n_envs` > 1**, each subprocess builds its own PyBullet, IK and (if index = 2) its own Agent<sub>o</sub> JAX model. Watch RAM and GPU memory; preallocation is disabled for that reason (Annex B.4).
8. **The ROS / real-robot path is still Panda-only.** It publishes in `panda_link0` and reads the Panda's joint states. Do not use `is_ros_version: true` with the UR5e simulation (Annex C.5).
9. **Weights trained with the Panda** were trained on different arm dynamics. Retrain Agent<sub>p</sub> before comparing UR5e results with the paper (Annex C.4).

---

# Annex A: from the hand-written DDPG to sbx

### A.1 What the old stack was

```mermaid
flowchart LR
  subgraph "mpirun -n 32 (32 identical processes)"
    R0[rank 0<br/>env + DDPGagent + Memory] --- R1[rank 1<br/>env + DDPGagent + Memory] --- RN[… rank 31]
  end
  R0 & R1 & RN -->|Allreduce SUM of gradients<br/>every update| SYNC((same weights<br/>on all ranks))
```

- `ddpg.DDPGagent` held the actor, critic, two target copies, two Adam optimisers and a deque replay buffer (`utils.Memory`).
- At start, `sync_networks` broadcast rank 0's weights so all ranks were identical.
- Every rank ran its own PyBullet env and its **own** replay buffer. For each env step it did one update, and before each optimiser step `sync_grads` **summed** the gradients over the 32 ranks with MPI `Allreduce`. Weights therefore stayed identical: in effect, data-parallel SGD with an effective batch of 32 × 128.
- The training loop in `main_*.py` was hand-written:
  1. reset the world;
  2. at each step, `get_action` + OU noise → `step_bullet` → `memory.push` → `update`;
  3. average episode rewards across ranks with `allreduce`;
  4. rank 0 logs and saves `actor.pth` and `critic.pth` every `log_interval` episodes.
- The critic's last layer had `output_size = num_actions` (3 outputs instead of 1), a quirk of the original code. The MSE was taken against a broadcast target, so it behaved like 3 critics trained identically.

### A.2 What changed, file by file

| File | Before | After |
|---|---|---|
| `requirements.txt` | torch, mpi4py, gym… | + `sbx-rl`, `jax`, `gymnasium` (torch and mpi4py kept for legacy scripts) |
| `sbx_utils.py` | — | **New.** Adapter, callback, model factory, load, save, predict (B.3) |
| `main_json.py` | MPI rank, `DDPGagent`, `OUNoise`, hand loop, MPI allreduce logging, `agent.save()` | `build_env` / `make_train_env` factories; `DummyVecEnv` or `SubprocVecEnv` of `BulletEnvAdapter`; `make_ddpg` / `load_ddpg`; `model.learn(callback=EpisodeLoggerCallback)`; `predict(model, state)` in test and test_real; JAX env var set before imports |
| `main_rotation_gripper.py` | same pattern, MPI | `DummyVecEnv` of adapters (no physics, so one process is enough); same sbx calls |
| `ur5e_frite_env_complete.py` | `from ddpg import DDPGagent`; Agent<sub>o</sub> always created and loaded from `.pth` | `from sbx import DDPG`; Agent<sub>o</sub> loaded with `DDPG.load(env_rotation_gripper/model.zip)` **only if** orientation index = 2; new `predict_gripper_orientation()` used in both the bullet and ROS reset paths |
| `ddpg.py`, `models.py`, `utils.py` | used | untouched, now legacy |

### A.3 Mapping the old loop to sbx

| Old hand-written piece | sbx / SB3 equivalent | Notes |
|---|---|---|
| `mpirun -n 32`, one env per rank | `SubprocVecEnv` with `n_envs` workers (`DummyVecEnv` if 1) | PyBullet uses one global client per process, so parallel sims need separate processes. `start_method="spawn"` gives each worker a clean interpreter, which is safe with JAX and threads. |
| `DDPGagent(...)` | `sbx.DDPG("MlpPolicy", vec_env, ...)` in `make_ddpg` | Same hyperparameters (6.3). |
| `utils.Memory` (deque, per rank) | `GoalDoneReplayBuffer`, a SB3 `ReplayBuffer` (NumPy ring buffer, **one shared** buffer for all envs) | `buffer_size = max_memory_size`. Stores `done` = goal reached, not "episode over" (A.4 point 1). |
| `OUNoise` + `noise.reset()` per episode | `OrnsteinUhlenbeckActionNoise(σ=0.3, θ=0.15, dt=1)`, wrapped in `VectorizedActionNoise` for n_envs > 1 | SB3 resets each env's noise when that env's episode ends. Noisy actions are clipped to [−1, 1], as before. |
| `if len(memory) > batch_size: agent.update(batch_size)` | `learning_starts=batch_size`, `train_freq=1`, `gradient_steps=1` | |
| `agent.update` (critic MSE, actor −Q, soft targets) | sbx's JIT-compiled TD3 update with `policy_delay=1`, no target smoothing, 1 critic (= DDPG) | Same maths; one Q output instead of the old 3. |
| `sync_grads` (MPI Allreduce) | none needed | A single learner owns the weights. The workers only step physics. |
| `get_action` (eval, no noise) | `model.predict(obs, deterministic=True)` (`sbx_utils.predict`) | |
| `env.reset_env_bullet()` at each episode | `BulletEnvAdapter(reset_env_each_episode=True)` | |
| Exploded: `break`, drop the transition, reuse the previous episode reward, reload the world | Adapter: `truncated=True`, obs and reward replaced by the last valid ones, world reloaded at the next reset. Callback: an exploded episode logs the env's previous episode reward. | One difference: a placeholder transition (s, a, r_prev, s) **is** stored, where the old code stored nothing. It is rare, but see A.6. |
| MPI `allreduce` mean/min/max reward over ranks, rank-0 logging | `EpisodeLoggerCallback`: collects `n_envs` finished episodes, then writes one line to `mean_rewards.txt`, `min_rewards.txt`, `max_rewards.txt` and the log | Same file formats, so old plotting scripts still work. |
| `agent.save()` every `log_interval` → `actor.pth`, `critic.pth` | `model.save(<run>/env_panda/model)` → `model.zip`; also `model_best.zip` (best mean reward) and, with `checkpoint_interval`, `checkpoints/model_round_XXX.zip` | Contains actor, critic, targets, optimiser states and hyperparameters. The replay buffer is **not** included. Like the old code, `model.zip` is overwritten at each save, so it is the *last* model, not the best; to test the best one, copy `model_best.zip` (or a checkpoint) as `model.zip` into the test folder. |
| `for episode in range(n_episodes)` | `model.learn(total_timesteps = n_episodes × n_steps × n_envs)` as an upper bound; the callback returns `False` after `n_episodes` logged rounds | |
| `torch.manual_seed(seed + rank)` | `DDPG(seed=seed)` seeds JAX, NumPy and the VecEnv (each env gets seed + index) | |
| `ddpg.cuda` | JAX device selection (automatic) | |

### A.4 Behavioural differences to keep in mind

These come from the switch itself. Check them before comparing new results with the paper.

1. **Episodes do not end on success, as in the old loop.** The old loop never broke on `done` during training: it pushed `done` into memory and kept stepping for the full 300 steps. The adapter now does the same: it always returns `terminated=False`, so an episode ends only at `n_steps` (or on an explosion); `done` is passed in `info['goal_reached']`.
   - **Why:** the first version returned `terminated=True` on success. Agent<sub>p</sub> (`reward_max`) then trained in about 2 h instead of the paper's 2.5 days: the callback stops after 3200 *episodes*, and those episodes were much shorter than 300 steps, so the run did far fewer steps, with no data about holding the shape.
   - **`done` in the buffer, as before:** in sbx, `terminated` both ends the episode and is the `done` stored in the buffer. With `terminated=False` alone, the buffer would never get `done=True`. The old code stored `done=True` at every step where the goal was reached (target `r`, no future value), while the episode went on. `GoalDoneReplayBuffer` (`sbx_utils.py`) restores that: its `add()` stores `info['goal_reached']` as `done`. It is set in `ddpg_kwargs` (so in `make_ddpg`) and in `load_ddpg`, with `handle_timeout_termination=False`, so the stored `done` is exactly the goal flag, also at step 300, like the old `memory.push(..., done)`.
   - Test mode is not affected: it calls `step_bullet` directly and still stops counting at `done`.
   - On branch `cross-q`, ending on success is back as an option, `crossq.early_stop` (Annex D.6).
2. **Update-to-data ratio and effective batch.**
   - Old: for each step of all 32 ranks, there was 1 synchronised update with gradients summed over 32 × 128 samples.
   - New: for each vec-env step (n_envs transitions), there is 1 update on 128 samples from the shared buffer.
   - With n_envs = 32, the new code does **32× fewer gradient samples per transition**. To compensate, raise `gradient_steps` (for example to `n_envs`) or `batch_size`. Because Adam normalises the gradient scale, the old SUM behaved roughly like a mean, so it is the sample count that differs, not the learning rate.
   - **What `gradient_steps = 32` matches, and what it does not** (checked in `ddpg.py` and `utils.py` on `main`: each rank called `agent.update(128)` once per step, and `sync_grads` summed the 32 gradients with `Allreduce(MPI.SUM)`, so every rank applied the same gradient):

     | Per vec-env step | Old (MPI, 32 ranks) | New (`gradient_steps = 32`) |
     |---|---|---|
     | Samples used | 32 × 128 = 4096 | 32 × 128 = 4096 ✓ |
     | Weight updates | 1 | **32** |
     | Target network soft updates (τ) | 1 | **32** (sbx updates the targets after every gradient step) |

     With τ = 0.01, 32 target updates per step move the targets by 1 − 0.99³² ≈ 27 % of the way per step, against 1 % in the old code.
   - **This choice failed on a long run.** With episodes running to 300 steps (commit `a287fdc`), the first full `reward_max` training stayed near −17 mean reward from round 5 to 82, then collapsed at round 83 (−54.5, then −114 to −130 until round 99), with no explosion and the gripper pushed out of its box almost every step. The old code reached 100 episodes and kept improving (paper, Table II: large unseen at 3 cm goes from 0.59 at 80 episodes to 0.89 at 100). Details: `UR5E_CHANGES_LOG.md`, benchmark section.
   - **Current choice for `reward_max`: `gradient_steps = 1`, `batch_size = 4096`.** One update and one target update per vec-env step, on 32 × 128 = 4096 samples: the old update rhythm. The only difference left is a mean instead of a sum over the 4096 samples, which Adam mostly cancels. Learning also starts after 4096 transitions, i.e. 128 steps of the 32 envs, as each old rank started after 128. Not yet validated by a full run. (DDPG, `sbx-work`. On `cross-q`, every 32-env config uses `batch_size` 256 and `gradient_steps` 32, Annex D.3.)
3. **One shared replay buffer** instead of 32 private buffers of 50k each. sbx keeps one buffer per model, and all envs write into it. The old ranks never filled their 50k (Agent<sub>p</sub>: 30,000 transitions per rank; Agent<sub>o</sub>: 6,000), so nothing was ever dropped. To keep that, the shared buffer must hold all the training's transitions: `max_memory_size` is **200,000** for Agent<sub>o</sub> (192,000 transitions) and **1,000,000** for Agent<sub>p</sub> (960,000). A 50k shared buffer would keep only the last ~5 rounds of Agent<sub>p</sub>. The scripts warn when the buffer is too small (point 7).
4. **Truncation is handled as before.** At the step limit, the stored `done` is the goal flag (point 1): `False` if the goal is not reached, so the target bootstraps from the last observation, as in the old code, which never set `done` at the step limit.
5. **One critic output** instead of 3 identical ones. This should not matter for learning.
6. **Learning starts** after `batch_size` transitions in the shared buffer (old: per rank).
7. **Amount of training data: 32× less with the old configs.**
   - Old: `mpirun -n 32` ran 32 ranks, each doing `n_episodes` of `env_train`. With gradients summed over the ranks, they trained one agent on all 32 ranks' data. So Agent<sub>o</sub>'s 60 episodes meant 60 × 32 = **1920 episodes** (up to 192,000 transitions), and Agent<sub>p</sub>'s 100 meant **3200**.
   - New, with the default `n_envs = 1`: `n_episodes` is the total. The same config gives 32× less data. Nothing fails: the only sign is a very short training (Agent<sub>o</sub>: 14 s for 60 episodes on kenobi).
   - Two ways to get the paper's amount of data back:

     | | `n_episodes` × 32, `n_envs = 1` | `n_envs = 32`, same `n_episodes` |
     |---|---|---|
     | Processes | 1 | 32 PyBullet copies (RAM, cores) |
     | Updates | 1 per transition, as each old rank did | 1 per 32 transitions unless `gradient_steps` is raised (point 2); `--n_envs 32` raises it for you |
     | Time | Sequential: about 4–5 min for Agent<sub>o</sub> | Parallel, if the cores are free |

   - **Choice for Agent<sub>o</sub>:** `n_episodes` 60 → **1920** with `n_envs = 1`. Why not `n_envs = 32`:
     - **No physics.** Its env is a few lines of numpy, so a step is almost free: 1920 episodes take about 4–5 min in one process (on kenobi: 4 min 17 s with episodes running to `n_steps`, 4 min 49 s with the earlier stop on success; Agent<sub>o</sub> rarely reaches the goal, so both run about 100 steps per episode). Agent<sub>p</sub> needs parallel envs because each PyBullet soft-body step is slow.
     - **No speedup possible.** `main_rotation_gripper.py` uses `DummyVecEnv`, which runs all envs **in one process, one after the other**. 32 envs would do the same work in the same time.
     - **No compensation needed.** With one env, sbx does 1 update per transition by default, as each old rank did. With 32 envs it needs `gradient_steps = 32` (point 2).
     - Both ways give almost the same training (same data, same number of updates, same buffer); only the order of the episodes differs (32 interleaved or one after another). The choice is for simplicity, not results.
     - **Do not add `--n_envs` for Agent<sub>o</sub>** with this config: 1920 is already the total, so `--n_envs 32` would give 1920 × 32 episodes. To use `--n_envs 32`, set `n_episodes` back to 60.
   - **Buffer:** raised `max_memory_size` from 50,000 to **200,000**. Each old rank kept its whole history (≤ 6,000 transitions in a 50k buffer). One 50k buffer for 192,000 transitions would drop the oldest ones; 200k keeps all of them, like the old code (point 3).
   - **Choice for Agent<sub>p</sub> (`train/Agent_p/reward_max`):** `n_envs` = **32**, `n_episodes` kept at **100**, `max_memory_size` = **1,000,000**. First `gradient_steps` = 32 with `batch_size` = 128 (the points below), now `gradient_steps` = **1** with `batch_size` = **4096** after the collapse of point 2.
     - The callback stops after `n_episodes` rounds of `n_envs` episodes, so 100 × 32 = **3200 episodes**, the paper's amount.
     - Why parallel here and not for Agent<sub>o</sub>: 3200 episodes × 300 steps of soft-body physics in one process would take about 32× longer. kenobi has 128 cores and about 113 GB free, and each env uses about 1.1 GB, so 32 envs (≈ 35 GB) fit and leave cores for other users.
     - `gradient_steps = n_envs` (first choice): one vec-env step brings 32 transitions; 32 updates of 128 samples restore the old sample count per transition, but not the number of updates (point 2). `batch_size = 4096` with `gradient_steps = 1` restores both.
     - Buffer: up to 3200 × 300 = 960,000 transitions; 1,000,000 keeps them all (old: 32 × 50,000 = 1.6M across the ranks, point 3).
     - `reward_mean`, `reward_dtw` and the baselines `AC3` and `AC6` still have `gradient_steps` 32 and `batch_size` 128: switch them to 1 and 4096 once a `reward_max` run validates it, so that the comparisons keep the same settings. Otherwise they use the same training settings (100 rounds × 32 envs, 1M buffer, `load: false`), so the paper's comparisons (reward functions in Table II, AC3/AC6 "under the same conditions") differ only in what is compared. On `main`, `reward_dtw`, `AC3` and `AC6` had `n_episodes: 25` with `load: true` (perhaps 4 resumed runs of 25); they now train the paper's 100 episodes in one run. `--n_envs N` overrides `n_envs` and `gradient_steps` for one run.
     - `--gui true` forces 1 env and `gradient_steps = 1`, so a GUI run still does 1 update per transition.
     - Check first with a short run (`n_episodes = 1` in a copy of the folder): it shows that the 32 envs start and how long one round takes; the full run takes about 100 × that.

### A.5 Reusing the shipped `.pth` weights

The sbx code cannot read them directly. There are two options:
- **Retrain** (the intended path on this branch).
- **Convert**: load `actor.pth` with `models.Actor`, then copy each `linear{1,2,3}.weight.T` and `.bias` into the matching Dense kernels and biases of the sbx actor (`model.policy.actor_state.params`), and do the same for the critic. The old critic's last layer has 3 outputs, so keep one row. Then `model.save(...)`. This script does not exist yet.

### A.6 Status of the migration (WIP)

- Done: Agent<sub>p</sub> train, test and test_real; Agent<sub>o</sub> train and test; frozen Agent<sub>o</sub> inside the env; parallel envs; logging files compatible with the old format.
- Not done: `main_test_database_json.py`, `main_box.py`, the `.pth` → `.zip` conversion, the README commands, and checkpoints of the replay buffer for resuming (`model.save_replay_buffer` exists in SB3 if needed).
- Decided: no early termination, episodes last `n_steps` as before (A.4.1); for `reward_max`, `gradient_steps = 1` with `batch_size = 4096`, the old update rhythm, after `gradient_steps = n_envs` collapsed (A.4.2).
- Worth deciding: exploded-step handling (skip storing it entirely, for example by raising and catching in a custom VecEnv, if you want the exact old behaviour).

---

# Annex B: how sbx works and what it needs

### B.1 What sbx is

**sbx** (Stable Baselines Jax, `pip install sbx-rl`) re-implements several Stable-Baselines3 algorithms (SAC, TD3, DDPG, TQC, DroQ/CrossQ, PPO, DQN) with **JAX + Flax + Optax** instead of PyTorch. It keeps SB3's whole outer framework:

| Layer | Comes from | Role here |
|---|---|---|
| `learn()` loop, `collect_rollouts`, `train_freq` logic | SB3 `OffPolicyAlgorithm` (sbx subclasses it) | Steps the VecEnv, adds noise, fills the buffer, calls `train()` |
| `ReplayBuffer` | SB3 (NumPy) | Stores transitions, samples batches |
| `VecEnv` (`DummyVecEnv`, `SubprocVecEnv`) | SB3 | Runs `n_envs` envs, auto-resets finished ones |
| Action noise | SB3 `common.noise` | OU noise |
| Callbacks | SB3 `BaseCallback` | `EpisodeLoggerCallback` |
| Save and load (`.zip`) | SB3 base class + sbx param serialisation | `model.zip` |
| **Networks and the gradient update** | **sbx (Flax modules, `jax.jit` train step)** | Actor and critic MLPs; the critic, actor and target updates are compiled into one XLA program |

So sbx = SB3's plumbing + a JAX learner. The JIT-compiled update is typically several times faster than SB3's PyTorch update. Here the bottleneck is the soft-body simulation, so the main gains are cleaner code, built-in parallel envs, and a maintained implementation, rather than raw speed.

### B.2 sbx's DDPG specifically

In sbx, `DDPG` is a thin subclass of `TD3` with the TD3 extras turned off:

| TD3 feature | DDPG setting |
|---|---|
| Twin critics (`n_critics=2`) | 1 critic |
| Delayed actor updates (`policy_delay=2`) | `policy_delay=1` (update the actor every step) |
| Target policy smoothing noise | 0 |

Its constructor accepts `learning_rate` (actor), `qf_learning_rate` (critic; defaults to `learning_rate`), `buffer_size`, `learning_starts`, `batch_size`, `tau`, `gamma`, `train_freq`, `gradient_steps`, `action_noise`, `policy_kwargs` (for example `net_arch`) and `seed`. The default policy MLP is [256, 256] with ReLU and a tanh-squashed actor output, the same as `models.py`. Check the exact signature against your installed version with `help(sbx.DDPG)`.

One `train()` call does the following, for `gradient_steps` iterations:
1. sample a batch (s, a, r, s′, done) from the buffer;
2. y = r + γ(1 − done) Q_target(s′, μ_target(s′));
3. take one Adam step on the critic for (Q(s,a) − y)²;
4. take one Adam step on the actor for −Q(s, μ(s));
5. Polyak-update both targets with τ.

All of this is one `jax.jit` function. It is compiled on the first call (a few seconds of delay) and reused afterwards.

### B.3 What sbx needs, and the piece of this repo that provides it

| sbx / SB3 requirement | Why | Provided by |
|---|---|---|
| A **`gymnasium.Env`** with `reset(seed, options) → (obs, info)` and `step(a) → (obs, r, terminated, truncated, info)` | SB3 ≥ 2 speaks only the Gymnasium API | `BulletEnvAdapter`: wraps the custom `reset_bullet()` and `step_bullet()` 4-tuple API of the old-`gym` envs |
| `observation_space` and `action_space` as **`gymnasium.spaces.Box`, float32** | Sizes the networks; SB3 checks the types | `to_gymnasium_box()` converts the old `gym.spaces.Box` |
| Actions in a **bounded** Box, ideally [−1, 1] | The actor's tanh output is rescaled to the bounds | The envs already use [−1, 1] |
| `terminated` vs `truncated` set correctly | Bootstrapping is correct only if time-limit cuts are `truncated` | Adapter: never terminated (success does not end the episode, as in the old loop); `n_steps` reached or exploded → truncated |
| Episode statistics, if you want them logged | SB3's `Monitor` is the usual tool | Adapter puts `episode_reward` and `episode_exploded` in `info` at episode end; `EpisodeLoggerCallback` reads `self.locals["infos"]` |
| A **VecEnv** | `learn()` always steps a vectorised env | `DummyVecEnv` (1 env, or the NumPy-only Agent<sub>o</sub> env) or `SubprocVecEnv(start_method="spawn")` (PyBullet, one process each) |
| **Picklable env factories** for `SubprocVecEnv` | Each worker builds its own env | `make_train_env(...)` / `make_rotation_env(...)` return `_init` closures; spawn re-imports the module in each worker |
| **Action noise** object (DDPG is deterministic) | Exploration | `make_action_noise()` → OU, vectorised for n_envs > 1 |
| A **stopping rule** | `learn()` needs `total_timesteps` | upper bound `n_episodes × n_steps × n_envs`, plus the callback returning `False` after `n_episodes` |
| **Save, load, inference** | Checkpoints and deployment | `save_model()` → `model.zip`; `load_ddpg()` (with `env=` to continue training, which also re-attaches the noise); `predict()` = `model.predict(deterministic=True)` |
| **Python packages**: `sbx-rl` (pulls `stable-baselines3`, `flax`, `optax`, `tensorflow-probability`), `jax` (+ `jax[cuda12]` for GPU), `gymnasium` | — | `requirements.txt` |
| **JAX memory settings set before JAX is imported** | By default JAX grabs 75% of the GPU at start-up; with several processes (workers each holding a frozen Agent<sub>o</sub>, plus the learner) that runs out of memory | `os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")` at the very top of both mains and in `ur5e_frite_env_complete.py`, before `import sbx` |

### B.4 Data flow during `model.learn()`

```mermaid
flowchart LR
  subgraph Learner process
    L[sbx DDPG<br/>JAX actor/critic] -->|"μ(s) + OU noise"| VE[SubprocVecEnv]
    VE -->|"obs, r, terminated, truncated, infos"| RB[(SB3 ReplayBuffer<br/>shared)]
    RB -->|batch 128| JIT["jit train step<br/>critic → actor → targets"]
    JIT --> L
    VE -->|infos| CB[EpisodeLoggerCallback<br/>files + save + stop]
  end
  VE <-->|pipes| W1[worker 1<br/>BulletEnvAdapter<br/>+ PyBullet + IK<br/>+ frozen Agent_o]
  VE <-->|pipes| W2[worker 2 …]
  VE <-->|pipes| WN[worker n_envs]
```

### B.5 Writing a new environment that sbx can train

1. Subclass `gymnasium.Env` (or adapt an existing env as `BulletEnvAdapter` does).
2. Define float32 `Box` spaces, with actions in [−1, 1].
3. In `reset` and `step`, return the Gymnasium tuples, and keep `terminated` (task over) separate from `truncated` (time limit or crash).
4. Run `stable_baselines3.common.env_checker.check_env(env)` once.
5. Wrap it in a VecEnv, then call `DDPG("MlpPolicy", vec_env, ...)` and `.learn(...)`.

### B.6 Switching algorithms

Thanks to the adapter, any sbx off-policy algorithm can be swapped in with the same environment code. In `sbx_utils.make_ddpg`:

```python
from sbx import TD3, SAC
model = TD3("MlpPolicy", vec_env, action_noise=..., **kw)  # twin critics, delayed actor
model = SAC("MlpPolicy", vec_env, **kw)                    # stochastic, no external noise needed
```

`qf_learning_rate` is accepted by these algorithms too. SAC ignores `action_noise`. `load_ddpg` would need the same class change.

The branch `cross-q` does this with CrossQ: see Annex D.

---

# Annex C: switching the simulated robot to the UR5e

The simulated Franka Panda was replaced by a **UR5e arm with a Robotiq Hand-E gripper**. The goal was to change the robot without changing the task: same tube, same tracked points, same observations, actions, rewards and target database.

Every problem met while testing the switch, with its cause, the tests that found it and the reasons for the fix, is logged in [`UR5E_CHANGES_LOG.md`](UR5E_CHANGES_LOG.md).

### C.1 What changed, file by file

| File | Change | Reason |
|---|---|---|
| `envs/urdf/ur5e/ur5e_gripper.urdf` | **New.** Copy of the UR5e + Hand-E URDF. Every `package://ur_description/meshes/` and `package://robotiq_description/meshes/` path was rewritten to `meshes/`. The Hand-E's three `<collision>` blocks (body and fingers) are commented out. | `package://` paths are a ROS convention; PyBullet cannot resolve them. Paths relative to the URDF file work without ROS. The Panda's hand and fingers have no collision shapes either; with them, the tube pressed on the Hand-E and never settled (C.5, point 5). |
| `envs/urdf/ur5e/meshes/ur5e/{visual,collision}/` | **New.** 14 arm meshes (`.dae` visual, `.stl` collision). | Referenced by the URDF. |
| `envs/urdf/ur5e/meshes/hande/` | **New.** 6 gripper meshes. | Referenced by the URDF. |
| `envs/ur5e_robot.py` (then `panda_robot.py`) | Rewritten for the UR5e (C.2), with the same methods and return values. The class kept the name `PandaArm` until it was renamed `UR5eArm` (Annex E). | The env, `main_box.py` and the database generator call the class directly; keeping its interface meant none of them had to change. |
| `envs/ur5e_frite_env_complete.py` | 1) The two `self._ik_dh.forward_K(q_values)` calls (in `go_to_cartesian_bullet` and `go_to_cartesian_ros`) became `self.ur5e_arm.forward_K(q_values)`. 2) The finger anchors of the tube use the finger link indices looked up by name instead of the Panda's hard-coded 10 and 11. | 1) `IK_DH.forward_K` is the Panda's kinematics and reshapes its input to 7 joints, so it crashes with 6. 2) Link indices depend on the URDF's structure; on another robot 10 and 11 can be any link. |
| `envs/urdf/franka_panda/`, `envs/ik_dh.py` | Unchanged, no longer used. | Kept so the Panda can be restored (C.6). |

### C.2 Inside `ur5e_robot.py`

| Part | Panda (before) | UR5e (now) | Reason |
|---|---|---|---|
| Joint indices | hard-coded `[0..6]`, end effector 9 | looked up by name from the URDF: `shoulder_pan_joint` … `wrist_3_joint`, fingers `hande_left/right_finger_joint`, end effector link `ee_link` | The UR5e URDF has fixed joints before and between the moving ones (base, flange, tool0), so its indices differ. Names are robust to that. |
| Initial joints | `[0, 0, 0, −π/2, 0, π/2, π/4]` | `HOME_ARM_Q = [−0.2428, −1.3596, 0.8855, −1.0968, −1.5712, −1.8136]` | See C.3. |
| Joint limits | Panda values typed in | read from the URDF (±2π, elbow ±π) | One source of truth; no copy to keep in sync. |
| Inverse kinematics | `IK_DH.incremental_ik` (Panda Craig DH, SymPy), then `q[6] += π/4` | `IK_DH_UR5e.incremental_ik` (`ik_dh_ur5e.py`): same method as the Panda (SymPy DH, 12-value pose, `q += pinv(J)·0.1·ΔA` from the home pose), UR5e DH + URDF fixed transforms, `atol` 1e-4, 100 steps max; no `+π/4` | The first version used PyBullet's `calculateInverseKinematics`. It was not precise for large orientation changes (the ±0.5 rad initial tilt drifted 5–17 cm), so about half of the moves were refused. See `UR5E_CHANGES_LOG.md`, problem 4. |
| `calculateInverseKinematics` return | `q, numSteps, maxDelta, is_inside_limits` | same 4 values (`numSteps`, `maxDelta` from `incremental_ik`) | Same interface for every caller. |
| Forward kinematics | `IK_DH.forward_K` (in `ik_dh.py`) | new `UR5eArm.forward_K(q)`: UR5e standard DH (d1 = 0.1625, a2 = −0.425, a3 = −0.3922, d4 = 0.1333, d5 = 0.0997, d6 = 0.0996) + 0.1365 m to `ee_link`, + the URDF's π rotation between `base_link` and the DH base, + the robot's world pose; truncated to 1 mm like the original | The env checks every IK solution by computing its FK independently. An analytic model does that without moving the simulated robot. |
| Gripper | `panda_finger_joint1/2`, open 0.04, "close" 0.025 | `hande_left/right_finger_joint`, `GRIPPER_OPEN` = 0.025, `GRIPPER_CLOSE` = 0.0, both fingers driven | PyBullet ignores the URDF's `<mimic>` tag, so the second finger must be commanded too. Open/close values are read from the joint axes and limits (C.5). |
| Motor gains and forces | 7 × (position gain 0.03, velocity gain 1, force 500) | 6 × the same values | Same behaviour as before; only the size changed. |
| Start-up check | — | prints `UR5e FK check: DH ee pos=…, bullet ee pos=…, error=…` | Confirms that the DH model matches the URDF (C.4). |

### C.3 Why the start pose matters

The env hard-codes the Panda's starting gripper pose: `initial_pos_gripper = [0.554, 0.0, 0.521]` and `initial_orien_gripper = [1, 0, 0, 0]` (tool pointing down). Many things are built from it:

- the pedestal cube and the tube are placed under the gripper's position at load time;
- `goal_space` and `pos_space` are boxes defined relative to `initial_pos_gripper`;
- the 6D action clips the orientation to ±0.5 rad around [−π, 0, 0], which is that same orientation;
- every target in `db.txt` was generated from that starting setup.

A "natural" UR5e home pose puts the end effector somewhere else (about [0.49, 0.13, 0.35]). The tube would then sit away from the boxes and the database targets. Instead, the UR5e joint angles were **solved** (numerically, with the DH model of C.2) so that `ee_link` lands at exactly that position and orientation. The robot changes, but the scene and the task stay the same.

### C.4 What did not need to change, and why

- **Observations**: gripper position, orientation and velocities, the 4 tracked points, and the goal. All of them are in world coordinates and none are joint angles, so the size (30 or 36, +2 with E/NU) is unchanged.
- **Rewards**: computed in the wrappers from distances between tracked points and goal points. No robot quantity is involved.
- **Actions**: Cartesian gripper displacements turned into joint targets by IK. Only the IK changed.
- **Agent<sub>o</sub>**: its env has no robot at all.
- **Trained weights**: the observation and action formats are the same, so Panda-trained sbx models *load*. They were trained with different arm dynamics and reachability, though, so retrain before comparing results.

### C.5 Known limits and open points

1. **Partly verified** (2026-12-14, on kenobi, without GUI): the URDF loads, the start pose and the DH model are correct, and `generate_db` runs with 0 refused moves. Not yet checked: the visual checks of C.7 (gripper, tube attachment), which need a screen. Details in `UR5E_CHANGES_LOG.md`.
2. **Finger anchor offsets** (`[0.025, ∓0.01, −0.02]`) were tuned for the Panda's finger frames. Measured on 2026-12-14: PyBullet ignores them for this deformable tube (nodes are glued where they are), so they have no effect; the tube is attached straight, centred, with no twist. See `UR5E_CHANGES_LOG.md`, problem 6.
3. **Gripper direction.** The first version had open = 0.025 and closed = 0.0, which was backwards: the robot started with its fingers closed on top of the tube. Checked in PyBullet: 0 = open, 0.025 = closed. Fixed (`UR5E_CHANGES_LOG.md`, problem 7).
4. **Motor force** is still 500 on every joint, inherited from the Panda code. The real UR5e is rated 150 N·m (shoulder, elbow) and 28 N·m (wrists).
5. **The tube rubbed on the Hand-E.** The UR5e's URDF gives the Hand-E body and fingers collision shapes; the Panda's hand and fingers have none. In some families (2, 5, 6, toward −y), the top of the tube pressed on them and kept turning `wrist_3`, so the tube never settled: steps waited 60 s, and since every step waits for the slowest env (4.4), the first Agent<sub>p</sub> training ran at about 45 s per step (≈15 days). The reach was suspected first but ruled out: the Panda code settles in about 1 s at the same points, and removing only the tube/Hand-E contact does the same on the UR5e. Fix: the Hand-E's `<collision>` blocks are commented out in `ur5e_gripper.urdf`; all 8 families now pass at their original box widths and tilts. Regenerate the databases and retrain. See `UR5E_CHANGES_LOG.md`, problem 9.
6. **ROS path** (`test_real`) is still written for the real Panda (`panda_link0`, Panda joint states).
7. **Two tilt families were out of reach** at the start pose (`y_rot = −0.5` with `x_rot = 0` or `0.5`); in the three `generate_db/with_orientation` configs they were reduced to `y_rot = −0.35`. See `UR5E_CHANGES_LOG.md`, problem 5.

### C.6 Switching back to the Panda

Check out commit `ef6f5c6`, from before the switch (the Panda versions were then `gym_panda_frite/envs/panda_robot.py` and `panda_frite_env_complete.py`). Since the package, files, classes, env IDs and the `"ur5e_parameters"` config key were renamed after the UR5e (Annex E), restoring two single files no longer works: take the whole commit. The UR5e URDF folder can stay; nothing loads it then.

### C.7 Verification checklist

Run from `DDPG_GPU_MPI/`, in the Python environment that has PyBullet.

**Loading**
- [ ] The URDF loads on its own without mesh warnings:
  `python -c "import pybullet as p; p.connect(p.DIRECT); r=p.loadURDF('gym_ur5e_frite/envs/urdf/ur5e/ur5e_gripper.urdf', useFixedBase=True); print(p.getNumJoints(r))"`
- [ ] Start a test with `--gui true`. The arm looks like a UR5e with a Hand-E, with no missing or misplaced parts.
- [ ] The log shows `UR5e arm has N joints` and no `KeyError` on a joint or link name.

**Kinematics**
- [ ] `UR5e FK check: … error=` is at most a few millimetres. A larger error means the DH model in `forward_K` does not match the URDF; fix it before training, or every action may be rejected.
- [ ] `*** UR5e Initial pos=` is about `[0.554, 0.0, 0.521]` and the orientation is about `[1, 0, 0, 0]` (or its opposite, `[−1, 0, 0, 0]`, the same rotation).
- [ ] In the GUI the gripper points straight down at start.
- [ ] `log_env_rank*.txt` has few or no `IK PRECISION`, `OUT OF LIMITS` or `OUT OF DISTANCE` lines during a short run. Many such lines mean actions are being skipped.

**Scene**
- [ ] The cube and the tube stand under the gripper, and the tube's top is attached to the gripper.
- [ ] The tube's top looks right where nodes 6 and 9 attach to the fingers (C.5.2). If it is twisted or pulled sideways, adjust the offsets in `create_anchor_ur5e()`.
- [ ] With `is_graphic_mode`, the blue `pos` box and red `goal` box sit around the gripper, as with the Panda.
- [ ] The fingers close in the right direction if `close_gripper()` is used (C.5.3).

**Behaviour**
- [ ] A few test episodes with random or trained actions: the gripper moves smoothly, stays in `pos_space`, and the tube settles (`wait_until_frite_deform_ended` does not hit its 60 s cap each step).
- [ ] No explosions (`exploded: True`) in the first episodes.
- [ ] Short training run (e.g. `n_episodes` = 2, `n_steps` = 10): it completes and `env_panda/model.zip` is written.
- [ ] Optionally, `generate_db` with the UR5e and compare the reachable targets with the shipped `db.txt`.

**Housekeeping**
- [ ] `git status` shows only the intended changes: `ur5e_robot.py`, `ur5e_frite_env_complete.py`, `urdf/ur5e/`, this guide.
- [ ] Commit once the checks above pass.

---

# Annex D: from sbx DDPG to sbx CrossQ (branch `cross-q`)

The branch `cross-q` was made from `sbx-work` at commit `03229c6`. It changes the learning algorithm (D.1 to D.5) and adds an early-stop option (D.6): the environments, the replay buffer and the logging callback are the same. `sbx-work` keeps the DDPG version for comparison.

### D.1 What CrossQ is

CrossQ (Bhatt et al., ICLR 2024) is built on SAC:
- **Stochastic policy with entropy bonus.** The actor outputs a Gaussian, squashed by tanh to [−1, 1]. Training samples actions from it, so exploration comes from the policy itself; no external noise is added. The entropy weight `ent_coef` is tuned automatically towards a target entropy of −dim(A) (−3 here).
- **2 critics**, and the target uses the smaller of the two Q values, which limits Q overestimation (DDPG has 1 critic).
- **No target network.** The critic is evaluated on (s, a) and (s′, a′) in the **same** forward pass, with the two batches concatenated, and the target value is taken from that pass with its gradient stopped.
- **Batch Renormalization** in the critic and the actor. Because (s, a) and (s′, a′) go through the network together, the normalisation statistics cover both, which is what lets CrossQ drop the target network. BatchRenorm acts as plain BatchNorm for its first `renorm_warmup_steps` (100,000) gradient steps.
- Adam with β<sub>1</sub> = 0.5 (instead of 0.9), as in the CrossQ paper.

Its paper reports SAC-level or better results with fewer gradient steps per transition. Whether it helps here is what this branch is for.

### D.2 What changed, file by file

| File | Change |
|---|---|
| `sbx_utils.py` | `from sbx import CrossQ` instead of `DDPG`. `make_ddpg`, `load_ddpg`, `ddpg_kwargs` become `make_crossq`, `load_crossq`, `crossq_kwargs`. `make_action_noise` (OU noise) is removed. |
| `main_json.py`, `main_rotation_gripper.py` | Call `make_crossq` / `load_crossq`; the parameter printout says "CrossQ (sbx) PARAMETERS". Nothing else. |
| `gym_ur5e_frite/envs/ur5e_frite_env_complete.py` | The frozen Agent<sub>o</sub> is loaded with `CrossQ.load(env_rotation_gripper/model.zip)`. |
| Config files | The section was still called `"ddpg"` then; it is now `"crossq"` (Annex E); `batch_size`, `max_memory_size`, `gradient_steps`, `n_envs`, `checkpoint_interval`, `log_interval` and `load` mean the same. One new key, `early_stop` (D.6). `batch_size` is 256 in every training config and `gradient_steps` 32 in every 32-env config (D.3). |

Unchanged on purpose: `BulletEnvAdapter`, `GoalDoneReplayBuffer` (stored `done` = goal reached, Annex A.4 point 1), `EpisodeLoggerCallback` (same log files, `model_best.zip`, checkpoints), `resolve_n_envs`, `predict`.

### D.3 Hyperparameters

Values from ManeuverNet (Deflesselle et al., arXiv 2602.14726, Table II, and its `hourglass_1_2.toml`), commit `61d1ae9`. Before that commit, CrossQ kept the DDPG values (D.5).

| Parameter | DDPG (`sbx-work`) | CrossQ (`cross-q`) | Note |
|---|---|---|---|
| Learning rate | actor 1e-4, critic 1e-3 | 1e-3 for both | ManeuverNet, CrossQ default. |
| Hidden layers | [256, 256], actor and critic | actor [256, 256], critics [1024, 1024] | ManeuverNet, CrossQ default (CrossQ paper: [2048, 2048]). |
| γ | 0.99 | 0.99 | Kept. |
| Batch | 128, or 4096 for `reward_max` | 256 | ManeuverNet. |
| Gradient steps | 32, or 1 for `reward_max` | 32 with 32 envs, 1 for Agent<sub>o</sub> | 1 update per transition, as ManeuverNet does with 1 env. Same `--n_envs` rule (Annex A.4). |
| Buffer | from `config.json` | from `config.json` | Kept. |
| Learning starts | `batch_size` | 100 | CrossQ default. |
| Actor update | every critic update | every 3 critic updates (`policy_delay=3`) | ManeuverNet, CrossQ default. |
| Entropy | — | `ent_coef` and `target_entropy` `auto` | ManeuverNet. |
| Stored `done` | goal reached | goal reached | Kept (`GoalDoneReplayBuffer`). |
| τ | 0.01 | none | CrossQ has no target network. |
| Exploration | OU noise, σ = 0.3, θ = 0.15 | sampled from the policy, `ent_coef="auto"` | CrossQ explores by itself. |
| Critics | 1 | 2 (min of the two) | CrossQ default. |
| Normalisation | none | BatchRenorm, momentum 0.99, warm-up 100,000 gradient steps | CrossQ default. |
| Adam β<sub>1</sub> | 0.9 | 0.5 | CrossQ default. |

Test mode (`predict`, `deterministic=True`) uses the policy's mode, the tanh of the Gaussian's mean, with no sampling: the same role as DDPG's actor output without noise.

**BatchRenorm warm-up versus the training length:** Agent<sub>p</sub> `reward_max` does 100 rounds × 300 steps = 30,000 vec-env steps, so 960,000 gradient steps with `gradient_steps` = 32. It passes the 100,000 warm-up steps after about 3,100 vec-env steps (about 10 rounds), and BatchRenorm then renormalises for the rest of the training. With `early_stop`, episodes are shorter, so it gets there later. Agent<sub>o</sub> (1920 × 100 = 192,000 steps) also goes past it. The warm-up is CrossQ's default, set in `policy_kwargs`.

**Why 32 updates per step should not collapse here as with DDPG (A.4, point 2):** DDPG collapsed because its target networks moved 32 times per step (≈ 27 % of the way per step with τ = 0.01). CrossQ has no target network. Watch the first rounds all the same.

### D.4 Before comparing with DDPG

1. **Retrain both agents.** The DDPG `model.zip` files of `sbx-work` and the `.pth` files of `main` do not load with CrossQ. Train Agent<sub>o</sub> first: with orientation index 2, the Agent<sub>p</sub> env loads Agent<sub>o</sub> with `CrossQ.load`, and copy it into the Agent<sub>p</sub> train and test folders as before.
2. **Check that sbx has CrossQ** where you train: `python -c "from sbx import CrossQ; import sbx; print(sbx.__version__)"`. The code was written against sbx 0.28.
3. **Short run first**: `n_episodes = 1` in a copy of the run folder, to check that training starts and how long a round takes.
4. **Same configs on both branches** for a fair comparison: train the same run folder with the same seed on `sbx-work` and on `cross-q`, then test both on the 6 MultiAC6 tests (small, medium, large × 5 cm, 3 cm).

### D.5 Status

The runs and results below used the DDPG-matched hyperparameters, before commit `61d1ae9`.

- Done: both agents train and load with CrossQ.
- Run: Agent<sub>o</sub>, full 100-step episodes (before `early_stop`), on kenobi on 17 Dec: 1920 episodes in 8 min 13 s (DDPG: 4–5 min). The last episodes are near −3 (mean error about 0.03 rad per step, with sampled actions), but some still fall to about −108 (the agent misses for the whole episode), up to episode 1916. Not tested yet.
- Run with early stop, on the UR5e databases (17 Dec): Agent<sub>o</sub> in 3 min 46 s, Agent<sub>p</sub> `reward_max` in 2 h 15 min with `batch_size` 128 and `gradient_steps` 32 (mean reward −48 at round 0, −0.29 at round 99, no collapse).
- **First result: CrossQ is below DDPG.** MultiAC6 tests (1000 episodes, same databases and test configs as the DDPG early-stop tests): equal on small at 5 cm (1000), close on small at 3 cm (952 against 964), then lower as the space grows, down to 459 against 644 on large at 3 cm; mean final error 0.25–0.6 cm higher. Full tables and limits: `UR5E_CHANGES_LOG.md`, "Benchmark: sbx DDPG vs sbx CrossQ".
- Not run yet: the CrossQ Agent<sub>o</sub> (UR5e) tested alone, to tell whether the gap comes from Agent<sub>o</sub> or Agent<sub>p</sub>; **CrossQ with ManeuverNet's hyperparameters (the current settings)**; full-episode CrossQ Agent<sub>p</sub>.

### D.6 Early stop (`crossq.early_stop`)

Before commit `a287fdc`, the adapter ended a training episode at the first success; since then episodes run the full `n_steps`, as in the paper (Annex A.4, point 1). The `sbx-work` early-stop models (benchmark in `UR5E_CHANGES_LOG.md`) were trained before that commit. On `cross-q`, both behaviours are kept behind one config key:

| `crossq.early_stop` | Training episode ends at | `terminated` | Stored `done` |
|---|---|---|---|
| `false` or missing | `n_steps` (or an explosion) | never | goal reached at this step |
| `true` | first success, `n_steps` or an explosion | `True` at the first success | goal reached at this step |

- The code: `BulletEnvAdapter(..., early_stop=...)` sets `terminated = early_stop and done`. `main_json.py` and `main_rotation_gripper.py` pass `config_data["crossq"].get("early_stop", False)`.
- The stored `done` is the same in both cases, since `GoalDoneReplayBuffer` stores `info['goal_reached']`. With early stop, the step that reaches the goal is the last of its episode.
- `EpisodeLoggerCallback` still stops after `n_episodes` rounds, so with early stop the same number of episodes holds far fewer steps, transitions and gradient updates. This is what made the first `reward_max` run take 1 h 08 min instead of about 26 h.
- **Agent<sub>o</sub>:** the DDPG Agent<sub>o</sub> already succeeded at step 1 in the tests, so most early-stop episodes will last 1 or a few steps: a few thousand transitions instead of 192,000.
- **`reward_max`:** the earlier early-stop DDPG run used `batch_size` 128 and `gradient_steps` 32. This config now has 256 and 32 (D.3): the same update rhythm, twice the batch.
- Test mode is not affected: it calls `step_bullet` directly.

---

*Unverified points: the sbx DDPG internals in B.2 are written from the library's documented design. sbx is not installed in this workspace, so they could not be checked against the source. The meaning of the `real/M_*` folder names is inferred. The UR5e changes in Annex C were not run (PyBullet is not installed in this workspace); the home joint angles were checked only against the DH model, not against the URDF in PyBullet.*

---

# Annex E: names after the robot and the algorithm

Once the UR5e and CrossQ trainings were done, the code was renamed after what it runs: the UR5e (Annex C) and CrossQ (Annex D). Nothing else changed: same behaviour, same config values, and the same weight files.

| Before | Now |
|---|---|
| package `gym_panda_frite/` | `gym_ur5e_frite/` |
| `envs/panda_frite_env_complete.py`, `..._rotation_gripper.py`, `..._wrapper_reward_{max,mean,dtw}.py` | `envs/ur5e_frite_env_*.py` |
| `envs/panda_robot.py`, class `PandaArm` | `envs/ur5e_robot.py`, class `UR5eArm` |
| `PandaFriteEnvComplete`, `PandaFriteEnvRotationGripper`, `PandaFriteEnvWrapperReward{Max,Mean,DTW}` | `UR5eFriteEnv...` |
| env IDs `PandaFriteEnvComplete-v0`, `PandaFriteEnvRotationGripper-v0` (config `"name"`) | `UR5eFriteEnvComplete-v0`, `UR5eFriteEnvRotationGripper-v0` |
| env attributes `panda_arm`, `panda_id`, `panda_end_eff_idx`; methods `load_panda`, `set_panda_initial_joints_positions`, `create_anchor_panda` | `ur5e_arm`, `ur5e_id`, `ur5e_end_eff_idx`; `load_ur5e`, `set_ur5e_initial_joints_positions`, `create_anchor_ur5e` |
| config section `"env": {"panda_parameters"}` | `"env": {"ur5e_parameters"}` |
| config section `"ddpg"` | `"crossq"` |
| `ddpg_config`, `ddpg_n_envs`, ... in `main_json.py`, `main_rotation_gripper.py`, `sbx_utils.py`; the `ddpg_...` lines of `log_main_json.txt` | `crossq_config`, `crossq_n_envs`, ...; `crossq_...` log lines |

Kept on purpose:

- **The weight folders** `env_panda/` and `env_rotation_gripper/`, so the trained `model.zip` files stay where they are.
- **The real-robot (ROS) code**: frame `panda_link0` and the Panda joint-state topics name the real setup, which is still the Panda (section 9, point 8).
- **What is really DDPG**: `ddpg.py` (`DDPGagent`) and the scripts that still use it, `main_box.py` and `main_test_database_json.py` (the latter now reads its settings from the `"crossq"` section, which holds the same keys). The folder `DDPG_GPU_MPI/` keeps its name.
- **The Panda files** `urdf/franka_panda/` and `ik_dh.py` (C.6).
- **`check_family_reach.py`** still runs on the Panda code of commit `ef6f5c6`: it imports `gym_ur5e_frite` or, failing that, `gym_panda_frite`, and reads the arm through `arm(env)` / `robot_id(env)`, which take `ur5e_arm` or `panda_arm`.

A config from `sbx-work`, from the paper's code, or from before this rename must have its `"panda_parameters"`, `"ddpg"` and `PandaFriteEnv...` names updated, or it stops with a `KeyError` or an unknown env ID.
