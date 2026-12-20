# UR5e switch: problems, causes and fixes

This log records every problem met while moving the simulation from the Franka Panda to the UR5e + Robotiq Hand-E (branch `sbx-work`). For each one it gives what we saw, the tests that found the cause, the fix, and why that fix was chosen over the others. The guide (`MultiAC6_GUIDE.md`, Annex C) describes the switch itself.

All tests were run on kenobi, from `DDPG_GPU_MPI/`, without a screen (over SSH).

File, class and function names below are the current ones: after the trainings, `gym_panda_frite`, `panda_robot.py`, `PandaArm`, `panda_frite_env_*.py` and `create_anchor_panda` were renamed `gym_ur5e_frite`, `ur5e_robot.py`, `UR5eArm`, `ur5e_frite_env_*.py` and `create_anchor_ur5e` (see `MultiAC6_GUIDE.md`, Annex E).

## Summary

| # | Problem | Cause | Fix | Status |
|---|---|---|---|---|
| 1 | Does the database need to be regenerated? | Targets depend on the robot (reach, grip) | Regenerate with `generate_db`. No code change in `database_frite.py` | To do once everything is checked |
| 2 | `cannot connect to X server` | `--gui` opens a window and an SSH session has no screen | Run without `--gui` | Workaround |
| 3 | `No inertial data for link` warnings | 5 links without mass get 1 kg each from PyBullet | None: measured, no effect | Kept as is |
| 4 | About half of the moves refused (`IK PRECISION`, `OUT OF BOX`, `OUT OF DISTANCE`) | PyBullet's IK is not precise for large orientation changes | New IK `IK_DH_UR5e`, same method as the Panda's `IK_DH` | Fixed (commit `53e80a3`) |
| 5 | Tube never settles (60 s waits) in one tilt family | 2 starting tilts are out of the UR5e's reach | Tilt reduced from −0.5 to −0.35 in the 2 families | Fixed (commit `d8f4d15`), checked on kenobi |
| 6 | Are the tube's finger anchors (tuned for the Panda) right for the Hand-E? | PyBullet ignores the anchor offset for this tube: each node is glued where it already is | None needed | Checked with pictures and measurements |
| 7 | The tube is not between the fingers: they sit on top of it | The fingers started **closed**: in this URDF 0 = open and 0.025 = closed, the opposite of what the code assumed | `GRIPPER_OPEN` and `GRIPPER_CLOSE` swapped in `ur5e_robot.py` | Fixed (commit `adab3ce`), checked on kenobi |
| 8 | The tilt step ran the IK result without checking it | Pre-existing gap (also in the Panda code); with the UR5e an unreachable tilt swung the arm and tube (problem 5) | Same 1 cm + joint-limit check as normal moves; the tilt is refused and logged as `TILT REFUSED` | Fixed (commit `4c71656`), checked on kenobi |
| 9 | Agent<sub>p</sub> training about 15× too slow (≈45 s per step) | The top of the tube pressed on the Hand-E's collision shapes and kept turning `wrist_3`, so the tube never settled (60 s waits) in some families; the 32 envs wait for the slowest. Not the reach (first reading, wrong) | Hand-E collision shapes commented out in `ur5e_gripper.urdf`, as on the Panda hand; tilts and boxes unchanged | Fixed (commit `3ebc250`), checked on kenobi with `check_family_reach.py`; training speed to check |

Open points are at the end.

---

## 1. Does the database need to be regenerated?

**Question.** The robot changed. Is regenerating `db.txt` enough, and does the generator need changes?

**Answer.**
- `database_frite.py` needs **no change**. It only stores world positions (the 4 tracked tube points and the gripper target) and moves the robot through the `UR5eArm` interface, which kept the same methods.
- Regenerating is still **needed**. The shapes in the database depend on the robot: what it can reach, and how its gripper holds the tube. Targets generated with the Panda can be out of reach for the UR5e, or made with a different grip.

**How:**
```
python main_json.py --mode generate_db --config_file <folder>/config.json
```
It writes `generate_db.txt` next to the config; copy it as `db.txt` where it is needed. The script needs an existing `db.txt` to start (the env loads it in its constructor); the old Panda file works for that.

**Check after generating:**
```
grep -c "OUT OF\|IK PRECISION" <folder>/log_env_rank0.txt
grep -c "TILT REFUSED" <folder>/log_env_rank0.txt
```
The first must be 0 or close to 0: each line is a move the robot refused (problem 4). The second must be 0: each line is a family whose starting tilt was refused, so its shapes were recorded without the tilt (problem 8).

**Do it last**, after every other check passes. Otherwise the database is built on a robot that still has problems.

---

## 2. `cannot connect to X server`

**Symptom.** With `--gui true`, the program stops right after `X11 functions dynamically loaded ... OK!` with `cannot connect to X server`.

**Cause.** `--gui` opens PyBullet's 3D window. On Linux, windows are drawn by the X server (the graphical display). An SSH session has no display, so there is nowhere to draw the window. Nothing is wrong with the code or the robot.

**Fix.** Run without `--gui`. PyBullet then simulates without a window, and every text check still works.

**Warning.** Don't write `--gui false`: `main_json.py` declares the option with `type=bool`, and Python reads any non-empty text, even `False`, as true. Leave the option out instead.

**Still needed:** the visual checks (gripper shape, tube attachment) need a window. Run on kenobi's own screen, or over `ssh -X`.

---

## 3. `No inertial data for link` warnings

**Symptom.** At every robot load:
```
No inertial data for link, using mass=1 ... base_link / base / flange / tool0 / ee_link
```

**Cause.** These 5 links are reference frames with no physical body, so the URDF gives them no mass. PyBullet then gives each one a default mass of 1 kg and a large inertia. For `base_link` and `base` it doesn't matter, because the base is fixed. `flange`, `tool0` and `ee_link` add about 3 kg of fake mass at the wrist.

**Test.** `/tmp/env_check.py` (test "5d") builds the real env with the tube, sends the robot to targets, and compares the real joints with the commanded joints after each move:
- joint gap: 0.001 to 0.008 rad;
- gripper position, real vs commanded: 0.001 m.

**Decision.** No change. The robot follows its commands exactly, so the fake masses have no effect we can measure. If the robot ever moves badly, this is the first thing to fix: add a small `<inertial>` block to those 3 links in `ur5e_gripper.urdf`.

---

## 4. About half of the moves refused

### Symptom

In a `generate_db` test run (8 families × 3 goals = 24 goals), `log_env_rank0.txt` held 28 problem lines:

| Line | Count | Meaning |
|---|---|---|
| `IK PRECISION` | 14 | The IK's answer is more than 1 cm from the target |
| `OUT OF BOX` | 10 | That wrong answer is also outside the allowed box, so the move is refused |
| `OUT OF DISTANCE` | 4 | The answer is inside the box but too far from the target, so the move is refused |

That is about **14 refused moves out of 24**, with errors of **10 to 20 cm**, even for targets 3 cm from the start, which the UR5e reaches easily. A refused move writes nothing in the terminal; it only shows in this log. Another hint was a goal "reached" in 0.03 s instead of a few seconds: the arm hadn't moved at all.

No `OUT OF LIMITS` line appeared, so the joint limits were not the problem.

### Investigation

Each test removed one possible cause. The scripts were in `/tmp` and were never part of the project.

| Test | What it did | Result | Conclusion |
|---|---|---|---|
| 5b `ik_check.py` | Robot alone, gripper straight down. 4 failed targets, 3 ways of calling PyBullet's IK. Error measured with our DH model and with PyBullet itself | 0.000 to 0.001 m everywhere | The IK works when the gripper is not tilted. The DH model is right |
| 5c `ik_check2.py` | Same, but copies the env's sequence: tilt the gripper first (±0.5 rad), then move | The tilt itself drifts **5.5 to 17.5 cm** and misses the angle by **5.6 to 11.4°**. 3 of 32 moves refused afterwards | **The tilt is the problem.** PyBullet's IK can't make a large rotation precisely |
| 5d `env_check.py` | Same sequence inside the real env with the tube | Joint gap ≤ 0.008 rad. IK errors up to 16 cm, different from 5c for almost the same start | Motors and masses ruled out. The IK doesn't converge: its result depends on tiny differences in the start pose |
| 5e `ik_check3.py` | Tests whether the "rest pose" setting (which pulls the solution back toward home) was the cause | Same errors with or without it | Ruled out |
| 5f `ik_check4.py` | Checks that the DH model is also right for **orientation**, on 20 random poses | 1.4 mm, 0.28° | The DH model can serve as the base of a new IK |

### Cause

PyBullet's `calculateInverseKinematics` is **not precise for large orientation changes**. Its internal iterations (100, tolerance 1e-4) don't fix this. With the Panda, the project never used it: the original authors wrote their own IK, `IK_DH` (`ik_dh.py`), which iterates until the error is truly small. The first UR5e version replaced `IK_DH` with PyBullet's IK, because `IK_DH` is built from the Panda's geometry.

### Fix

New file `gym_ur5e_frite/envs/ik_dh_ur5e.py`, class `IK_DH_UR5e`, a copy of `IK_DH` adapted to the UR5e:
- the robot's kinematics are built symbolically with SymPy, from the UR5e's standard DH parameters;
- the fixed transforms from the URDF are included: the base rotation of π, and the 0.1365 m from `tool0` to `ee_link` (the point between the fingers);
- the pose is the same 12-value vector (rotation matrix + position) that `UR5eArm.calculate_RT` already produces;
- the symbolic Jacobian and the kinematics are compiled with numba;
- `incremental_ik` runs the same loop as the Panda: start from the home pose, apply `q += pinv(J) · 0.1 · (A_final − A)`, stop when every value is within `atol`;
- the Panda's `q[6] += π/4` is gone; it was a Panda flange offset.

Other changes:
- `ur5e_robot.py`: `calculateInverseKinematics` calls `incremental_ik` with `atol=1e-4` and at most 100 steps. Return values are unchanged, so no caller had to change.
- `ur5e_frite_env_complete.py`: `create_IK_DH()` builds `IK_DH_UR5e` once, where it used to build the Panda's `IK_DH`.

### Why this fix

- **It is the method this project already used and validated with the Panda.** Same algorithm, same pose format, same parameters, only the geometry changes.
- **It never touches the simulation.** It works on the maths model only. The env runs the physics in a background thread all the time (`environment.py`, `do_step_simulation`). An IK that moves the simulated robot, even briefly, could yank the tube at that moment.
- **It is deterministic.** It always starts from the home pose, like the Panda's, so the same target always gives the same joints.
- `atol` is `1e-4`, 10 times stricter than the Panda's `1e-3`. It costs nothing, because the IK converges in about 20 iterations.

Alternatives rejected:

| Option | Why not |
|---|---|
| Keep PyBullet's IK with other settings (no rest pose, rest pose = current pose) | Test 5e: same errors |
| Call PyBullet's IK repeatedly, moving the robot between calls | It moves the simulated robot while the physics thread runs, so the tube could be yanked |

### Result

- Offline, on the DH model: every reachable pose converges in 19 to 20 iterations with **0.0000 m** error, about 1.5 ms per call.
- On kenobi, same `generate_db` test: **0 refused moves** (was 28). IK startup takes 4.8 s; the Panda's took 7.9 s.

---

## 5. Two tilt families out of reach

### What a family is

Each entry of `database.frite_parameters.parameters_array` is a **family**: a starting gripper tilt (`x_rot`, `y_rot`), boxes for goals and positions, and a number of goals. `generate_db` tilts the gripper, moves it to random positions, and saves the tube shapes. The 8 families cover 8 tilt directions of 0.5 rad (29°): ±x, ±y and the 4 diagonals. That gives tube shapes in every direction.

Both agents learn from these families:
- **Agent<sub>o</sub>** learns which starting tilt to choose for a target shape. It can only learn tilts that exist in the database.
- **Agent<sub>p</sub>** learns to reach the shapes in the database.

### Symptom

In the `generate_db` run after fix 4, family `x_rot=0, y_rot=−0.5` hit the **60 s cap twice**. `wait_until_frite_deform_ended` stops waiting after 60 s, so the tube never stopped moving. Every other family settled in 1 to 17 s.

### Cause

**At the start pose, the UR5e can't reach these two tilts:**

| Tilt | UR5e |
|---|---|
| `x_rot=0, y_rot=−0.5` | out of reach: the IK misses by 50 cm, with the elbow at about 0 rad (arm fully stretched) |
| `x_rot=0.5, y_rot=−0.5` | out of reach: misses by 3.5 cm |
| the other 6 | reached, 0.0000 m |

The tilt step (`go_to_gripper_orientation_bullet`) **runs the IK result without checking it**; the Panda code didn't check it either. So the arm went to a wrong pose holding the tube, and the tube kept oscillating. The database entries of that family were recorded with the wrong gripper orientation.

**The Panda reaches all 8.** Test: the Panda's own IK (original `ik_dh.py`, with the Panda's joint limits), asked for the same 8 tilts from the same start `[0.554, 0, 0.521]`, gives 0.0000 m with every joint in its limits.

**This is not a size difference.** Maximum reach is about 85.5 cm for the Panda and 85 cm for the UR5e. The **shape** of the arm differs:
- the Panda has 7 joints and the UR5e has 6, so the Panda has more ways to place its arm for the same gripper pose;
- the shoulder is 33 cm above the base on the Panda and 16 cm on the UR5e, so the UR5e has to reach higher above its shoulder for a start at 52 cm;
- the UR5e's wrist has three offset segments, plus the Hand-E gripper.

### Options considered

| Option | Directions kept | Change | Same as the paper |
|---|---|---|---|
| Remove the 2 families | 6 of 8 | configs | no: no shapes toward −y, and Agent<sub>o</sub> never learns that tilt |
| **Reduce their tilt** (chosen) | 8 of 8, with −y less tilted | configs only | almost |
| Move the robot base 10 to 15 cm toward the tube, with new home joints | 8 of 8, full tilt | `ur5e_robot.py` | yes |

### Fix

In the three generation configs `trains_tests/simulation/generate_db/with_orientation/{small,medium,large}/config.json`:
- family `x_rot=0`: `y_rot` from **−0.5 to −0.35**;
- family `x_rot=0.5`: `y_rot` from **−0.5 to −0.35**.

Nothing else changed (boxes, number of goals, the other 6 families).

### Why −0.35

The largest tilt the UR5e reaches toward −y, from the start pose (tested every 0.05 rad):

| Family | −0.50 | −0.45 | −0.40 | −0.35 | −0.30 |
|---|---|---|---|---|---|
| `x_rot=0` | ✗ | ✗ | ✗ | ✓ | ✓ |
| `x_rot=0.5` | ✗ | ✗ | ✓ | ✓ | ✓ |

- −0.35 is the largest value that works for **both** families, so the two −y families stay alike.
- For `x_rot=0.5`, −0.40 would work, but it sits right at the limit. −0.35 leaves a margin.
- It keeps all 8 directions with no code change.

### Result

Same `generate_db` test on kenobi (8 families × 3 goals), with the new configs:

| | Before (−0.5) | After (−0.35) |
|---|---|---|
| Refused moves | 0 | **0** |
| Waits at the 60 s cap | 2, in family `x_rot=0, y_rot=−0.5` | **none**; the longest wait was 11.6 s |
| Family `x_rot=0, y_rot=−0.35` | – | 10.4 s, 5.8 s, 2.5 s |
| Family `x_rot=0.5, y_rot=−0.35` | – | 3.3 s, 1.4 s, 1.6 s |
| Total time | 4 min 24 s | **2 min 07 s** |

### Consequences

- The −y direction is tilted **20° instead of 29°**. The shapes toward −y will be a bit less pronounced than in the paper. Mention this when comparing UR5e results with the paper.
- Only the generation configs changed. In every other config, `parameters_array` is **not read**: those modes read the tilt from the `db.txt` header (`database_frite.py`, `load`). The new tilts reach them through the regenerated `db.txt` files.
- On kenobi, the test copy `ur5e_check` was made before this change and still has −0.5. Recreate it from the updated `small` config.

---

## 6. Tube attachment to the Hand-E

### Question

The top of the tube is attached at 3 points (`create_anchor_ur5e`): node 1 to `ee_link`, node 6 to the left finger with offset `[0.025, −0.01, −0.02]`, node 9 to the right finger with `[0.025, 0.01, −0.02]`. The offsets were tuned for the Panda's fingers. With the wrong offsets, the top of the tube would be twisted or stretched, and every database shape would inherit that.

### How it was checked (no screen)

kenobi is only reachable over SSH, and X forwarding (`ssh -X`) didn't work (`$DISPLAY` empty). Instead, the script `/tmp/anchor_check.py`:
1. builds the scene like `reset_env_bullet`, but stops before attaching the tube, and measures how far each top node is from its attachment point;
2. attaches the tube, lets it settle, and measures how much the nodes really moved;
3. saves pictures with PyBullet's software renderer (`getCameraImage` with `ER_TINY_RENDERER`), which needs no display. They were copied to Windows with `scp`.

### Result

| Node | Distance to its attachment point (predicted pull) | Real movement after attaching |
|---|---|---|
| 1 → `ee_link` | 0.023 m | 0.000 m |
| 6 → left finger | 0.028 m | 0.000 m |
| 9 → right finger | 0.028 m | 0.000 m |

The whole tube moved by 3 mm at most (gravity). The pictures before and after attaching are identical. The gripper points straight down and the tube stands straight on the cube under the gripper, with no twist.

**Correction.** This first reading of the pictures said the top of the tube sat between the fingers. It didn't: zoomed in, the fingers sat **on top** of the tube, because they were closed. That is problem 7.

### Cause

For this kind of tube (a deformable soft body loaded with `useNeoHookean`), PyBullet **ignores the offset** passed to `createSoftBodyAnchor`: each node is glued where it already is relative to the link. This comes from the measurement above, not from PyBullet's documentation.

### Decision

No change to the offsets. They have no effect, so they can't be wrong. The tube is attached as loaded, centred under the gripper, with its top 2.3 cm above `ee_link`. That is the same height as with the Panda, because the tube's placement depends only on the cube and the gripper position, which didn't change.

The tube is glued wherever the fingers are when it gets attached, so the fingers must be **open** at that moment. See problem 7.

---

## 7. The tube is not between the fingers

### Symptom

In the zoomed pictures of problem 6, the top of the tube ended **right under** the fingers. The fingers touched only its top face instead of surrounding it, and from the front they looked like one merged block. With the Panda, the fingers started open (`panda_finger_joint1 = 0.04`, so 8 cm apart), and the tube's top sat between them.

### Test

Script `/tmp/gripper_check.py` (kenobi, no screen). It measures the size and position of the hand, the 2 fingers and the tube in PyBullet (`getAABB`, tube mesh nodes), puts both fingers at 0 and then at 0.025, and saves pictures of each.

| | Result |
|---|---|
| Finger value at start | **0.025** on both fingers (the code's `GRIPPER_OPEN`) |
| Pictures at **q = 0** | one finger on **each side** of the tube, with the tube between them: **open** |
| Pictures at **q = 0.025** | fingers merged into one block **on top** of the tube: **closed** |
| Finger movement | along world x; from 0 to 0.025 the left finger moves −0.025 m and the right one +0.025 m, so both move toward the centre |
| Width of the tube's top | **5.0 cm** (x and y) |
| Heights | fingers go down to z = 0.509; tube top at z = 0.545, so open fingers surround the top 3.6 cm of the tube |

### Cause

In this Hand-E URDF, the finger joints have axes `−1 0 0` (left) and `1 0 0` (right): a larger value moves each finger **toward the centre**. So **0 = open** and **0.025 = closed**. The first UR5e version assumed the opposite (`GRIPPER_OPEN = 0.025`) and started with the fingers closed. Annex C.5 of the guide had already flagged this possibility.

An earlier version of this log said the tube was 7 cm wide and could not fit in the Hand-E (5 cm). That was wrong: the measured width of the tube's top is 5.0 cm, and the q = 0 pictures show it between the open fingers.

### Fix

`ur5e_robot.py`: `GRIPPER_OPEN = 0.0` and `GRIPPER_CLOSE = 0.025` (were 0.025 and 0.0). `set_initial_joints_positions` puts the fingers at `GRIPPER_OPEN`, so the robot now starts with them open, and the tube is attached between them, like with the Panda. `close_gripper()` uses `GRIPPER_CLOSE`, and the env doesn't call it.

### Why this fix

It reproduces the Panda's setup (fingers open around the tube) with a two-constant change. Nothing else in the code depends on the values.

### Result (kenobi)

- `/tmp/anchor_check.py`: the finger attachment points are now 0.057 m apart (0.036 m with the fingers closed), just wider than the 5.0 cm tube. The front picture shows one finger on each side of the tube's top, as with the Panda. The tube moves 4 mm at most after being attached.
- `generate_db` test (8 families × 3 goals): **0 refused moves**, **no 60 s wait** (longest: 16.5 s), total time 2 min 36 s.

---

## 8. Safety check on the tilt

### Problem

At the start of each family, `go_to_gripper_orientation_bullet` tilts the gripper (`x_rot`, `y_rot`). It ran the IK result **without checking it**. The Panda code had the same gap. Normal moves are protected: `go_to_cartesian_bullet` refuses a result that is more than 1 cm from the target or outside the joint limits. With the UR5e, an out-of-reach tilt made the arm swing to a wrong pose holding the tube (problem 5). Problem 5 removed the unreachable tilts from the configs, but nothing prevented it from happening again with another config.

### Test (offline, on the DH model)

What the IK gives for the tilt, from the start pose:

| Tilt (`x_rot`, `y_rot`) | Steps | Gripper drift | Orientation error |
|---|---|---|---|
| The 8 tilts in use (including −0.35) | 19–20 | 0.0000 m | ≤ 0.01° |
| (0, −0.40), at the limit | 101 (cap) | 0.0006 m | 0.00° |
| (0.5, −0.45), at the limit | 101 (cap) | 0.008 m | 0.00° |
| (0.5, −0.50), out of reach | 101 (cap) | 0.035 m | 0.00° |
| (0, −0.50), out of reach | 101 (cap) | 0.499 m | 0.00° |

When a tilt is out of reach, the IK still reaches the **orientation**, but the gripper **drifts away from its position**. So the gripper's position is the right thing to check.

### Fix

`ur5e_frite_env_complete.py`, `go_to_gripper_orientation_bullet`, before executing the IK result:
- compute where the result would put the gripper (`ur5e_arm.forward_K`);
- if that is more than **1 cm** from the gripper's current position, or a joint is outside its limits, **don't move**: print `*** ... TILT REFUSED ... -> gripper NOT tilted !` and write a `TILT REFUSED` line to `log_env_rank*.txt`;
- the function now returns `True` when the tilt was done and `False` when it was refused. No caller uses the value yet.

### Why this fix

- It is the **same rule** as normal moves (1 cm + joint limits), so both kinds of moves behave the same way.
- 1 cm accepts every tilt in use (drift 0.0000 m) and the ones right at the limit (≤ 8 mm), and refuses the ones that are really out of reach (3.5 cm and 50 cm).
- Not moving is safe: the arm stays where it is, and the tube is not dragged.

### Result (kenobi)

`generate_db` test (8 families × 3 goals) with the check in place: **0 `TILT REFUSED`** and **0 refused moves**. The check does not get in the way of the tilts in use.

### Limit

If a tilt is refused during `generate_db`, the database still writes that family's header with the requested tilt, but the shapes are recorded **without** the tilt. After generating, check:
```
grep -c "TILT REFUSED" <folder>/log_env_rank0.txt
```
It must be 0. If it isn't, reduce that family's tilt in the config (as in problem 5) and generate again.

---

## 9. Slow training: the tube rubbing on the Hand-E

### What a family's box is

Each family (problem 5) has a tilt **and** a position box. At the start of an episode the gripper tilts; then, with that tilt held (Agent<sub>p</sub> moves in x, y, z only), the agent may move the gripper anywhere in the box. The boxes are relative to the start pose `[0.554, 0, 0.521]`, go down 0.31 m, and are **asymmetric**: each one is long on the side its tilt sends the tube (for example family `x_rot=0.5, y_rot=0`: from −0.24 to **+0.50** m sideways), to get large deformations. The tilts were changed in problem 5; **the boxes are unchanged from the Panda configs** (`git show main:` gives the same values).

### Symptom

First Agent<sub>p</sub> training (`reward_max`, 32 envs) on kenobi: no round finished after 50 min. From `/tmp/agent_p_max.txt`, after about 1 h:

| | Value |
|---|---|
| Env steps done (all envs) | 2356, about 74 per env: **≈45 s per step** |
| Waits under 2 s / 2–10 s / 10–59 s / at the 60 s cap | 1835 / 395 / 67 / **59** |
| Errors, explosions | 0 |
| Envs with most 60 s waits | 28 (18), 31 (12), 13 (11), 25 (8) |

At that speed, 100 rounds × 300 steps would take about 15 days (the paper: about 2.5 days).

### Why a few slow envs slow everything

`wait_until_frite_deform_ended` waits until the tube stops moving, with a 60 s cap. The 32 envs step **together**: sbx sends 32 actions and waits for all 32 results. So one env at the cap holds the other 31 for 60 s. Only 2.5% of env-steps hit the cap, but almost every shared step contains one.

The old MPI code did the same: after each step every rank called `agent.update()`, whose `sync_grads` is a blocking MPI `Allreduce` (`utils.py`), so the ranks waited for each other at every step too. The slowdown is not caused by sbx; with the Panda, long waits must have been rare.

### Investigation

1. **Env logs** (`log_env_rank*.txt`): no `TILT REFUSED`; `OUT OF BOX` as frequent in fast envs as in slow ones. The box limits logged at each episode (`UPDATE ENV BOX POS SPACE`) show that the 2 slowest envs (28, 31) had family `x_rot=−0.5, y_rot=0`, whose box goes to **−0.48 m** sideways, while the reduced family `x_rot=0, y_rot=−0.35` ran on rank 0 without any 60 s wait. So the problem-5 families are not the cause.
2. **First lead, the reach (wrong, see below).** `check_family_reach.py` (new, offline, 1 core): for each family, start an episode as in training, tilt, then move toward each corner of the box in training-sized steps with the training's IK and checks, and time the tube's settling. Result on the 64 corners (first run, `--mode corners`, 28 min):

| Corner | Distance from the shoulder (0.16 m above the base) | Longest wait |
|---|---|---|
| family 1, front, low | 0.64 m | 5 s |
| families 5, 6, far side, low | 0.73 m | 4–8 s |
| family 8, far side, top | 0.79 m | 29 s |
| family 5, far side, top | 0.81 m | 47.5 s |
| family 6, far side, top | 0.81 m | **60 s** |
| family 2, far side, top | 0.84 m | **60 s** |

   - All 8 tilts applied without trouble.
   - The slowest corners (47.5–60 s) are all **far to the side (0.40–0.48 m) and high**: 0.79–0.84 m from the shoulder, for about 0.85 m of reach. The arm gets there (no refusal), almost straight, and the tube keeps moving.
   - Waits of 20–32 s also appeared at 3 low corners (families 7 and 8), but in that run the gripper was stopped at the box edge before reaching them (see the last point): to check again.
   - Corners as far sideways but low stay fast: it is the 3D distance from the shoulder that matters.
   - A few corners are really out of reach (IK error 6.6 cm and 34 cm): those moves are refused by the safety check and cost no time.
   - In that first run, points exactly on the box edge were refused by the box check (the IK lands about 1 mm outside) and the script stopped short of them; points now sit 1 cm inside the box.

### Why the reach was the wrong lead

The corners result suggested that the far high corners were at the UR5e's reach limit, and the search (`--mode search`) was written to narrow the boxes. But it contradicted that reading:
- families 1, 3, 4, 7, 8 passed at their original widths, family 5 lost 5 cm on −y, and **families 2 and 6 failed on −y at every width, even at 0.30 m** (0.57 m from the shoulder, well within reach): 60 s waits close in.
- **The Panda code** (commit `ef6f5c6`, run with the same script in a separate worktree) passed families 2 and 6 at their original widths, with waits of 1.1–1.6 s.

So the cause is specific to the UR5e + Hand-E, not to the distance.

### Probe: watching one point for 60 s

`check_family_reach.py --mode probe` moves to one point, then samples every 0.5 s the tube and gripper motion, the joint speeds and the tube's contacts. Same point for all runs: `[0.414, −0.29, 0.511]`, a corner of family 2 that waited 60 s.

| Run | Tracked nodes move per 0.5 s, at the end | Fastest joint speed | Gripper drift | Tube touches the robot |
|---|---|---|---|---|
| UR5e, family 2 (−0.5, 0) | 1.6 mm, up to 11.6 mm: **never settles** | **0.73** | 0.06 mm | Hand-E body and right finger, every sample |
| UR5e, family 3 (0, −0.35) | 0.22 mm | 0.10 | — | Hand-E, every sample |
| UR5e, family 8 (−0.5, −0.5) | 0.12 mm | 0.07 | — | Hand-E, every sample |
| Panda, family 2 | 0.10 mm | 0.017 | 0.06 mm | none (only the cube) |

The arm holds its position, so it is not the reach. The tube touches the Hand-E in families 3 and 8 too, and settles there: the contact alone did not explain family 2 at this point. The clear difference was a joint moving 10× faster.

### Diagnose: one change at a time

`check_family_reach.py --mode diagnose` runs the same family 2 point several times from a fresh reset, with one change each time:

| Variant | Longest training wait | Tube at the end | Fastest joint | Touches the Hand-E |
|---|---|---|---|---|
| baseline | **60 s** | 3.0 mm | `wrist_3_joint` 0.70 | 75/75 samples |
| fingers free (no motor) | 1.7 s | 0.36 mm | `wrist_3_joint` 0.11 | 76/76 |
| fingers held open (force 130) | **60 s** | 2.8 mm | `wrist_3_joint` 0.68 | 75/75 |
| fingers locked (force 2000) | 10.1 s | 0.84 mm | `wrist_3_joint` 0.51 | 76/76 |
| **no collision tube / Hand-E** | **1.4 s** | **0.105 mm** | `wrist_3_joint` **0.014** | **0/77** |
| arm motors ×10 (5000) | 36.9 s | 2.9 mm | `wrist_3_joint` 0.57 | 75/75 |
| x tilt −0.45 | 20.9 s | 0.46 mm | `wrist_3_joint` 0.34 | 77/77 |
| x tilt −0.40 | 2.0 s | 0.35 mm | `wrist_3_joint` 1.06 | 78/78 |
| x tilt −0.35 | 1.7 s | 0.25 mm | `wrist_3_joint` 0.30 | 77/77 |

Only the variant without the contact gives the Panda's numbers (0.10 mm, joint speed 0.017). The fastest joint is always `wrist_3_joint`, not a finger: the earlier idea that the light, uncommanded fingers shook was wrong. Freeing the fingers or tilting less helps because it changes how the tube pushes on the gripper, but it does not remove the cause. Stronger arm motors don't help: the motor force is only a maximum, and the wrist's stiffness comes from its position gain (0.03).

The run was also watched in the PyBullet window over VNC (`--gui`, `--variant`): the top of the tube presses on the Hand-E and the gripper turns back and forth around its own axis.

### Cause

The UR5e's URDF gives the Hand-E body and fingers collision meshes (`hand-e-collision.dae`, `finger_1-collision.dae`, `finger_2-collision.dae`). The top of the tube is anchored to the fingers and, with some tilts and positions (families 2, 5, 6 toward −y), it presses on these shapes. The push turns `wrist_3` (the joint that spins the gripper around its axis, so the gripper's position barely changes), which moves the tube, which pushes again: the tube never comes under the 0.1 mm threshold and the step waits 60 s.

**The Panda never had this contact.** In `franka_panda/panda.urdf`, the collision shapes of `panda_link8` and `panda_hand` are commented out and the fingers have none: the tube passed through the Panda's gripper. The contact came with the Hand-E's URDF.

### Fix

The three Hand-E `<collision>` blocks are commented out in `urdf/ur5e/ur5e_gripper.urdf`, as on the Panda (commit `3ebc250`). The visual meshes and masses are kept, and the tube still collides with the rest of the arm, the cube and the floor. The anchors still hold the tube: on the Panda they were also on fingers without collision shapes.

### Why this fix

| Option | Same as the paper | Removes the cause |
|---|---|---|
| **Remove the Hand-E collision shapes** (chosen) | yes: same as the Panda's URDF, tilts and boxes unchanged | yes |
| Filter only the tube / Hand-E pair in the code (`setCollisionFilterPair` in `create_anchor_ur5e`, the tested variant) | yes | yes, and keeps the Hand-E's collision with the cube. Not chosen, to match the Panda's URDF |
| Reduce the x tilt of families 2 and 6 to −0.40 | no | no: 20 s waits remain near −0.45 |
| Narrow the boxes (the first plan) | no | no: families 2 and 6 failed even at 0.30 m |

### Result (kenobi)

- Probe at the same family 2 point: about 1 min 13 s, as on the Panda (2 min 20 s before).
- Search on families 2 and 6: every side at its original width, in 1 min 16 s.
- **Search on all 8 families: every side at its original width** (families 2 and 6 at −0.48 / −0.40 m, family 5 at −0.40 m), in 4 min (the corners run took 28 min before).

No change in the generation configs. The tilts of problem 5 (−0.35 in 2 families) are kept: that was a different problem, tilts refused by the IK.

**To fill in:** the new Agent<sub>p</sub> training speed (`grep -c 'elapsed=0:01:0' /tmp/agent_p_max.txt` must stay near 0).

### Consequences

The three databases were generated with the contact, so the tube shapes near the Hand-E may differ: regenerate them, retrain Agent<sub>o</sub>, then train Agent<sub>p</sub>.

### Limits

One run per point, timed in real seconds; the search tests only the top corners of each long side. The training logs are the final check.

---

## Benchmark: old code vs new code (first training)

### What is compared

| | Old code | New code |
|---|---|---|
| Robot | Franka Panda | UR5e + Hand-E (after the fix of problem 9) |
| Learning | PyTorch DDPG over 32 MPI ranks | sbx DDPG, 32 parallel envs |
| Models | Weights shipped with the paper | Agent<sub>o</sub> trained on 15 Dec (model of 17:51); Agent<sub>p</sub> `reward_max` trained on 15 Dec in 1 h 08 min, code at commit `c7decef` (before `a287fdc`) |
| Results | `log_main_json.txt` shipped in `trains_tests/simulation/test/` | Same files, on kenobi (`~/kenza/update/MultiAC6`) |

Both sides parsed the same way: an episode succeeds when it ends with `done` before 30 steps; the error is the last `distance_error` of each episode.

### MultiAC6 (Agent<sub>o</sub> + Agent<sub>p</sub>), small space, 1000 episodes

| Test | Code | Success | Mean final error | Std | Max | Steps to success | Test time |
|---|---|---|---|---|---|---|---|
| 5 cm | old | 1000/1000 (100 %) | 3.02 cm | 1.07 | 5.00 | 3.39 | 14 h 32 |
| | new | 1000/1000 (100 %) | 3.02 cm | 1.09 | 4.99 | 3.21 | 3 h 16 |
| 3 cm | old | 991/1000 (99.1 %) | 2.01 cm | 0.62 | 4.50 | 4.36 | 15 h 36 |
| | new | **964/1000 (96.4 %)** | 2.00 cm | 0.71 | 4.09 | 4.11 | 3 h 40 |

- 5 cm: the same results; the new code succeeds a little sooner.
- 3 cm: the new code fails 36 episodes against 9. Same mean error but a wider spread: more episodes end just above 3 cm. This is the only real gap.
- Test time: 4.5× shorter. The old logs do not say how many tests ran at the same time, so this is only a rough figure.

### Agent<sub>o</sub> alone, small space, 1000 episodes

| Threshold | Old success | New success | Old mean error | New mean error |
|---|---|---|---|---|
| 0.0175 rad (1°) | 56.8 % | 100 % | 0.0188 | 0.0041 |
| 0.0349 rad (2°) | 89.6 % | 100 % | 0.0188 | 0.0041 |
| 0.0524 rad (3°) | 99.0 % | 100 % | 0.0188 | 0.0041 |

1-step tests. The 3-step tests give the same results, since every episode already succeeds at step 1. The test script ends with `EOFError` on `input("hit return to exit !")` (no input over SSH), after writing its results.

### MultiAC6 on the three spaces, compared with the paper and the old code

New code, same early-stop models as above (Agent<sub>o</sub> of 17:51, Agent<sub>p</sub> at commit `c7decef`), trained on small only. Tested on 16 Dec in `test/MultiAC6_early_stop/`, a copy of `test/MultiAC6/` where every `db.txt` is the new database of its size (generated after the fix of problem 9). 1000 episodes of at most 30 steps, the 6 tests run at the same time (about 1 h 45 each for medium and large). The small results are the same as in the table above (964 and 1000), so the test is reproducible.

References, from the paper (arXiv 2312.04308v2, Section VI) and the repo. The paper's test seen, unseen and large unseen datasets are the small (15×40×25 cm³, also the training space), medium (20×50×25 cm³) and large (20×65×30 cm³) workspaces, so they are the small, medium and large test folders.
- **Paper, 100 episodes**: Table III, MultiAC6 (Agent<sub>o</sub> + Agent<sub>p</sub>, maximum error reward). This is the paper's final result: Agent<sub>p</sub> "was trained with 32 parallel agents for 100 episodes of 300 steps".
- **Paper, 80 episodes**: Table II, left column. It is MultiAC6\*: Agent<sub>p</sub> alone, started from the hand-crafted tip orientation instead of Agent<sub>o</sub>. Its 100-episode column gives almost the same numbers as Table III. `Additional_results/Table_I.png` and `Table_II.png` in the repo show only this 80-episode column.
- **Old code**: the `log_main_json.txt` shipped in `test/MultiAC6/*` (committed 2023-07-26), the same source as the small table above. They give **exactly** the paper's Table III, so the shipped weights are the paper's 100-episode models.

Success rate (SR):

| Space | δ<sub>p</sub> | Paper, 80 ep. (MultiAC6\*) | Paper, 100 ep. (Table III) | Old code, shipped logs | New code (UR5e, early stop) |
|---|---|---|---|---|---|
| small (seen) | 5 cm | 1.00 | 1.00 | 1.000 (1000) | **1.000** (1000) |
| small (seen) | 3 cm | 0.98 | 0.99 | 0.991 (991) | **0.964** (964) |
| medium (unseen) | 5 cm | 0.99 | 1.00 | 0.999 (999) | **0.985** (985) |
| medium (unseen) | 3 cm | 0.89 | 0.97 | 0.972 (972) | **0.891** (891) |
| large (large unseen) | 5 cm | 0.88 | 0.96 | 0.963 (963) | **0.914** (914) |
| large (large unseen) | 3 cm | 0.59 | 0.89 | 0.893 (893) | **0.644** (644) |

Mean final error (AE, cm):

| Space | δ<sub>p</sub> | Paper, 80 ep. | Paper, 100 ep. (Table III) | Old code | New code |
|---|---|---|---|---|---|
| small | 5 cm | 3.38 ± 0.96 | 3.02 ± 1.07 | 3.02 | 3.02 ± 1.09 |
| small | 3 cm | 2.34 ± 0.57 | 2.01 ± 0.62 | 2.01 | 2.00 ± 0.71 |
| medium | 5 cm | 3.61 ± 0.90 | 3.23 ± 1.02 | 3.23 | to fill in |
| medium | 3 cm | 2.55 ± 0.78 | 2.09 ± 0.71 | 2.09 | to fill in |
| large | 5 cm | 4.62 ± 3.79 | 3.99 ± 3.86 | 3.99 | to fill in |
| large | 3 cm | 3.91 ± 3.98 | 2.95 ± 3.98 | 2.95 | to fill in |

- **The reference is the paper's 100-episode result** (Table III = the old code's shipped logs). Against it, the new code is lower everywhere except small at 5 cm, and the gap grows with the space and the strictness: −8 pts on medium at 3 cm, −5 pts on large at 5 cm, **−25 pts on large at 3 cm**.
- **The new code is at the level of the paper's 80-episode result**: within 2 points on small and medium, a little higher on large.
- **The old code kept improving from 80 to 100 episodes** (large at 3 cm: 0.59 → 0.89). Nothing in the paper suggests that its training degraded after 80 episodes.
- Large at 3 cm is the hardest case everywhere; it is where a better Agent<sub>p</sub> has the most room.
- These are early-stop models. The test also stops at success, so it measures what early stop trains: reaching the threshold once.
- The paper gives no training reward curve, and `main` ships no training logs (`mean_rewards.txt` and so on), so the old code's training rewards cannot be compared with the new ones.
- **To fill in:** the new AE for medium and large (`grep '^mean distance error'` and `std error episode` in each `log_main_json.txt`, × 100 for cm).

### Limits

- **Two changes at once**: the robot and the learning code changed together, so a gap cannot be put down to one of them.
- **Different test databases**: they were regenerated for the UR5e (with the −0.35 tilts of problem 5), so the goals are not the same. The Agent<sub>o</sub> gain may come partly from smaller tilts.
- **Not covered**: Agent<sub>o</sub> alone on medium and large (the logs on kenobi were made with the old databases; the new ones were copied into `test/Agent_o/medium_*` and `large_*` on 16 Dec, to run again); `reward_mean`, `reward_dtw`, AC3 and AC6 (not trained yet).
- **Already outdated**: Agent<sub>o</sub> was retrained at 23:47. Agent<sub>p</sub> was retrained with commit `a287fdc` (episodes run to `n_steps`, ≈15.6 min per round against ≈40 s, 100 rounds), but its training collapsed at round 83: mean reward stable near −17 from round 5 to 82, then −54.5 at round 83 and −114 to −130 after, with no explosion and the gripper pushed out of the box (4913 `OUT OF BOX` in env 0, against 20 in the early-stop run). Each save overwrote `env_panda/model.zip`, so only the collapsed model is left; it is not tested. The old code reached 100 episodes without such a collapse; the main difference is the number of updates (`gradient_steps = 32`: 32 weight and target updates per step, against 1; guide A.4 point 2). The run that replaced it, with 1 update per step (config C), did not collapse: see the next benchmark.

---

## Benchmark: early stop vs full episodes (sbx DDPG, config C)

### What is compared

| | Early stop (benchmark above) | Config C |
|---|---|---|
| Branch | `sbx-work`, commit `c7decef` (before `a287fdc`) | `sbx-work`, after `a287fdc` |
| Training episodes | end at the first success | full 300 steps, as in the paper; stored `done` = goal reached (`GoalDoneReplayBuffer`) |
| Agent<sub>p</sub> updates | 32 envs, `batch_size` 128, `gradient_steps` 32 | 32 envs, **`batch_size` 4096, `gradient_steps` 1** (one update per vec-env step, the old code's rhythm) |
| Agent<sub>p</sub> `reward_max` training | 15 Dec, 1 h 08 min | 17–18 Dec, **25 h 12 min**, 100 rounds, on kenobi |
| Agent<sub>o</sub> | model of 15 Dec, 17:51 | the same |
| Test | `test/MultiAC6_early_stop/`, 1000 episodes, ≤ 30 steps | `test/MultiAC6/` in the `sbx-work` worktree, the same databases and seed; final `model.zip` (round 99) |

Config C is the run that replaces the collapsed one (Limits above): the same full episodes, but 1 update per step instead of 32.

### Agent<sub>p</sub> training

- **No collapse**: the mean reward reaches a plateau near −17 from about round 52 and stays there to round 99. The collapsed run (`gradient_steps` 32) was also near −17 before it fell to −54.5 at round 83.
- Best round: 86 (mean reward −15.2), saved as `model_best.zip`. The tests below use the last model (round 99), not the best one.
- These rewards are not comparable with the early-stop ones (−0.29 at the end in the CrossQ benchmark below): a full episode adds the reward of all 300 steps, an early-stop episode ends at the first success.

### MultiAC6 (Agent<sub>o</sub> + Agent<sub>p</sub>), 1000 episodes

Success (out of 1000):

| Space | δ<sub>p</sub> | Old code (paper, Table III) | Early stop | Config C | C − early stop |
|---|---|---|---|---|---|
| small | 5 cm | 1000 | 1000 | 1000 | 0 |
| small | 3 cm | 991 | 964 | 963 | −1 |
| medium | 5 cm | 999 | 985 | 980 | −5 |
| medium | 3 cm | 972 | 891 | 877 | −14 |
| large | 5 cm | 963 | 914 | 933 | +19 |
| large | 3 cm | 893 | 644 | **570** | **−74** |

Final error (cm), mean ± std:

| Space | δ<sub>p</sub> | Old code (paper, Table III) | Early stop | Config C |
|---|---|---|---|---|
| small | 5 cm | 3.02 ± 1.07 | 3.03 ± 1.09 | 3.26 ± 1.00 |
| small | 3 cm | 2.01 ± 0.62 | 2.00 ± 0.71 | 2.24 ± 0.68 |
| medium | 5 cm | 3.23 ± 1.02 | 3.32 ± 1.12 | 3.48 ± 0.99 |
| medium | 3 cm | 2.09 ± 0.71 | 2.40 ± 1.01 | 2.58 ± 0.92 |
| large | 5 cm | 3.99 ± 3.86 | 4.03 ± 2.08 | 4.01 ± 1.19 |
| large | 3 cm | 2.95 ± 3.98 | 3.36 ± 2.21 | 3.35 ± 1.37 |

- **Full episodes did not close the gap with the paper.** Config C is at the early-stop level: within 14 successes on small and medium, +19 on large at 5 cm, but **−74 on large at 3 cm** (570, against 644 with early stop and 893 in the paper).
- The mean final error is 0.15 to 0.25 cm higher on small and medium, the same on large. The spread on large is smaller (std 1.19 and 1.37, against 2.08 and 2.21): fewer episodes end far from the goal, but more end just above 3 cm.
- 25 h of training against 1 h 08 min for about the same result. With these settings, early stop is the cheaper choice.

### Limits

- **One run, one seed**, and the last model, not the best round (86). Testing `model_best.zip` is the next check.
- **Two changes at once** against the early-stop run: full episodes, and 1 update per step on 4096 samples instead of 32 on 128.
- The robot change and the learning-code change of the first benchmark still apply: the gap with the paper cannot yet be put down to one of them.

---

## Benchmark: sbx DDPG vs sbx CrossQ (early stop, branch `cross-q`)

### What is compared

| | DDPG (`sbx-work`) | CrossQ (`cross-q`) |
|---|---|---|
| Algorithm | sbx DDPG, OU noise | sbx CrossQ (guide, Annex D) |
| Hyperparameters | the paper's DDPG: actor lr 1e-4, critic lr 1e-3, [256, 256], γ 0.99, τ 0.01 | the same where CrossQ has them; no τ, no OU noise; `policy_delay` 1 |
| Episodes | early stop (before `a287fdc`) | early stop (`"early_stop": true`, commit `78f1a16`) |
| Agent<sub>o</sub> | trained 15 Dec (model of 17:51), 1920 episodes | trained 17 Dec 12:19–12:23 (3 min 46 s), 1920 episodes |
| Agent<sub>p</sub> `reward_max` | trained 15 Dec, commit `c7decef`, 1 h 08 min, alone on kenobi | trained 17 Dec 14:05–16:20, **2 h 15 min**, with a DDPG training running at the same time |
| Agent<sub>p</sub> updates | 32 envs, `batch_size` 128, `gradient_steps` 32 | the same |
| Databases | UR5e (train `5aa863b4`; test small `5aa863b4`, medium `d1086719`, large `ba64ef09`) | **identical files** |
| Test | `test/MultiAC6_early_stop/`, 1000 episodes, ≤ 30 steps | `test/MultiAC6/` in the cross-q worktree, **identical configs** (same seed) |

Both systems are compared as a whole: each test uses its own Agent<sub>o</sub> and its own Agent<sub>p</sub>.

### CrossQ Agent<sub>p</sub> training

Mean reward per round of 32 episodes (with early stop, an episode ends at the first success):

| Round | 0 | 2 | 4 | 6 | 10 | 20 | 40 | 60 | 80 | 99 |
|---|---|---|---|---|---|---|---|---|---|---|
| Reward | −48.2 | −25.1 | −5.9 | −2.0 | −1.09 | −0.66 | −0.50 | −0.48 | −0.36 | −0.29 |

- Steady improvement, no collapse; round 99 is the best round, so `model_best.zip` is the last model.
- A first CrossQ run with `batch_size` 4096 and `gradient_steps` 1 (the `reward_max` config of `sbx-work`) ran at about 24 min per round, its episodes still lasting close to 300 steps after 3 rounds. It was stopped and restarted with 128 and 32.
- Time per step at the start of the run, measured on rank 0: 5.3 s per vec-env step (tube settling 0.80 s), against 3.1 s (settling 0.12 s) for the DDPG full-episode training running at the same time. CrossQ's sampled actions are larger at the start of training, so the tube takes longer to settle, and early stop reloads the world more often. The CPU was not saturated (load about 63–68 on 64 physical cores).

### MultiAC6 (Agent<sub>o</sub> + Agent<sub>p</sub>), 1000 episodes

Success (out of 1000):

| Space | δ<sub>p</sub> | DDPG | CrossQ | Difference |
|---|---|---|---|---|
| small | 5 cm | 1000 | 1000 | 0 |
| small | 3 cm | 964 | 952 | −12 |
| medium | 5 cm | 985 | 977 | −8 |
| medium | 3 cm | 891 | 807 | −84 |
| large | 5 cm | 914 | 840 | −74 |
| large | 3 cm | 644 | 459 | −185 |

Final error (cm), mean ± std (max):

| Space | δ<sub>p</sub> | DDPG | CrossQ |
|---|---|---|---|
| small | 5 cm | 3.03 ± 1.09 (4.99) | 3.37 ± 0.96 (5.00) |
| small | 3 cm | 2.00 ± 0.71 (4.09) | 2.25 ± 0.76 (13.63) |
| medium | 5 cm | 3.32 ± 1.12 (9.60) | 3.78 ± 1.03 (13.47) |
| medium | 3 cm | 2.40 ± 1.01 (9.60) | 2.78 ± 1.14 (13.52) |
| large | 5 cm | 4.03 ± 2.08 (29.36) | 4.58 ± 1.82 (35.31) |
| large | 3 cm | 3.36 ± 2.21 (29.37) | 3.96 ± 2.34 (35.24) |

Test time, the 6 tests at the same time: 3 h 26 (small 5 cm) to 5 h 59 (large 3 cm) for CrossQ, 3 h 34 to 5 h 36 for DDPG.

- **CrossQ is below DDPG on every test except small at 5 cm.** On the training space the gap is small (−12 at 3 cm); it grows with the space and the strictness, up to −185 on large at 3 cm. CrossQ generalises less well outside the training space.
- The mean final error is 0.25 to 0.6 cm higher everywhere.
- These are the DDPG early-stop numbers of the benchmark above (small: 1000 and 964; large at 3 cm: 644), so the comparison with the paper given there also holds: CrossQ is further from the paper's 100-episode result.

### Limits

- **Both agents differ**, and only the whole system is tested. The CrossQ Agent<sub>o</sub> trained on the UR5e database has not been tested alone yet (18 Agent<sub>o</sub> tests, about 1 min). A first CrossQ Agent<sub>o</sub>, trained and tested on the old Panda databases by mistake, was well below the paper's DDPG (small at 1°: 228 against 568 successes; mean error 0.0279 against 0.0188 rad); that model is no longer used.
- **CrossQ ran with the paper's DDPG hyperparameters**, not its own defaults (actor lr 1e-3, critics [1024, 1024], `policy_delay` 3). It may do better with them.
- **One run each**, one seed: the gap on small (−12) is within what a second seed could change; the gaps on medium and large are larger.
- **Training conditions differ**: CrossQ shared kenobi with another training, DDPG did not. This affects the time, not the results.

---

## Open points

| Point | Why it matters | Suggested fix |
|---|---|---|
| **The generator saves goals even when the move was refused** (`database_frite.py`, `write_floats_with_gripper_pos`) | It would save a target next to the tube shape from wherever the arm actually is. With 0 refusals now, it no longer happens in tests, but nothing prevents it | Skip the goal, or save the real `ee_pose`, when the move is refused |
| **Regenerate every `db.txt`, then retrain Agent<sub>o</sub> and Agent<sub>p</sub>** | Every shipped database and every trained model comes from the Panda | After the points above |
| **Motor force** hard-coded at 500 in `ur5e_robot.py`; `joint_motor_control_force` in the configs is read but never used | No effect measured (problem 3) | Use the config value if the motors are ever tuned |
| **Orientation drift during a move**: up to 9.3° at a family 6 corner (−y side, 0.40 m) in the search with the fix, against 1.8° for family 2 | The move keeps the orientation, so the gripper should not turn; does not block (point reached, 1.6 s wait) | Check the `max_drift_deg` column of `family_reach_search.csv` per family |
| **ROS path** (`test_real`) is still written for the real Panda (`panda_link0`) | Only used with the real robot | Leave until a real UR5e is used |
| `ik_dh.py` (Panda) is still in the repo, unused | Only useful to switch back to the Panda | Keep |
