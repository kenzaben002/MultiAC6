<br>The paper **"Multi Actor-Critic DDPG for Robot Action Space Decomposition: A Framework to Control Large 3D Deformation of Soft Linear Objects"**, written by Mélodie Daniel<a href="#note1" id="note1ref"><sup>1</sup></a>, Aly Magassouba<a href="#note2" id="note2ref"><sup>2</sup></a>, Miguel Aranda<a href="#note3" id="note3ref"><sup>3</sup></a>, Laurent Lequièvre<a href="#note2" id="note2ref"><sup>2</sup></a>, Juan Antonio Corrales Ramón<a href="#note4" id="note4ref"><sup>4</sup></a>, Roberto Iglesias Rodriguez<a href="#note4" id="note4ref"><sup>4</sup></a>, and Youcef Mezouar<a href="#note2" id="note2ref"><sup>2</sup></a>, has been accepted for publication in RA-L<a href="#note5" id="note5ref"><sup>5</sup></a>.

## Abstract

<p align="center">
 <img src="Images/MultiAC6_framework.jpg" width=600>
 <br> 
    <em>Title : MultiAC6 framework</em>
<p align="center">

Robotic manipulation of deformable linear objects (DLO) has great potential for applications in diverse fields such as agriculture or industry. However, a major challenge lies in acquiring accurate deformation models that describe the relationship between robot motion and DLO deformations. Such models are difficult to calculate analytically and vary among DLOs. Consequently, manipulating DLOs poses significant challenges, particularly in achieving large deformations that require highly accurate global models. To address these challenges, this paper presents MultiAC6: a new multi Actor-Critic framework for robot action space decomposition to control large 3D deformations of DLOs. In our approach, two deep reinforcement learning (DRL) agents orient and position a robot gripper to deform a DLO into the desired shape. Unlike previous DRL-based studies, MultiAC6 is able to solve the sim-to-real gap, achieving large 3D deformations up to 40 cm in real-world settings. Experimental results also show that MultiAC6 has a 66\% higher success rate than a single-agent approach. Further experimental studies demonstrate that MultiAC6 generalizes well, without retraining, to DLOs with different lengths or materials. 

## Video summary with demos

<a href="https://youtu.be/CWyCozJEiQk">
<p align="center">
 <img src="Images/cover_page.png" width=600>
    <br> 
    <em>Title : Video summary with demos</em>
</p>
</a>


## Additional demos

<a href="https://drive.google.com/drive/folders/1QA5LIckCGPSYDqCitc6a2zXo_HS1pCXU?usp=sharing">
<p align="center">
 <img src="Images/MultiAC6.png" width=600>
    <br> 
    <em>Title : Additional demos</em>
</p>
</a>

## How to install virtualenv on ubuntu 20.04

virtualenv is a tool to create lightweight “virtual environments” with their own site directories isolated from system site directories.
Each "virtual environment" has its own Python binary (which matches the version of the binary that was used to create this environment) 
and can have its own independent set of installed Python packages in its site directories.

```
sudo apt install python3-pip
pip3 install virtualenv
```

## How to create a virtualenv named 've_rl' and activate it

```
sudo apt install python3-virtualenv
virtualenv ve_rl --python=python3
source ve_rl/bin/activate
```

## Then necessary python3 packages can be installed into that virtualenv

```
pip install --upgrade pip

pip install -r requirements.txt
```
## Details of 'main_json.py' parameters

<br>gui : boolean to show or not the gui (False by default).
<br>mode : string that enable the main file to be launched into a particular mode (train by default). Modes values are train, test, test_real, generate_db.
<br>config_file : string that contains a path (directory) concatenate to the name of the config file (config.json).
<br>example of config_file : './trains_tests/simulation/test/MultiAC6Star/reward_max/small_0_05/config.json'

## Details of config folder

<br>The configuration folder must constain :
<br>3 files at its root :
<br>A file named 'db.txt' containing a database of deformations to be reached by the deformable object.
<br>A file named 'frite.vtk' containing the 3D graphical structure of the deformable object.
<br>A file named 'config.json' containing the parameters necessary for the 'Gym' environment.
<br>2 subfolders :
<br>'env_panda' containing actor/critic neural weights (of Agent<sub>p</sub>) necessary to achieve a deformation.
<br>'env_rotation_gripper' containing actor/critic neural weights (of Agent<sub>o</sub>) necessary to achieve initial gripper orientation.
<br>Note that, the actor and critic files are named 'actor.pth' and 'critic.pth'.
<br>On this branch (`cross-q`) each subfolder holds instead one sbx CrossQ model, 'model.zip'. The 'actor.pth' / 'critic.pth' shipped with the paper, and the sbx DDPG 'model.zip' files of the `sbx-work` branch, cannot be loaded here: both agents must be retrained.

## Some useful parameters to adapt in the config file 'config.json'

<br>By changing some parameters, you can define different behavior during training and testing mode. 
<br>The initial rotation gripper :
<br>'env'/'ur5e_parameters'/'orientation_gripper'/'index' : 0 = 'from_initial' (set the initial orientation), 1 = 'from db' (set the orientation value contained in db file), 2 = 'from_agent' (set the orientation given by Agent<sub>o</sub>).
<br>Early stop in training (branch `cross-q` only) :
<br>'crossq'/'early_stop' : true = a training episode ends at the first success, false or missing = it runs the full 'n_steps', as in the paper. The train configs of Agent<sub>o</sub> and of Agent<sub>p</sub> `reward_max` set it to true. Test mode is not affected.
<br>The reward calculation method :
<br>'env'/'reward_parameters'/'reward_index' : 0 = 'mean' (mean distance error), 1 = 'max' (max distance error), 2 = 'dtw' (sum distance error).
<br>The action space :
<br>'env'/'all_spaces'/'action_space'/'index' : 0 = '3d' (3 DOF movement of the gripper), 1 = '6d' (6 DOF movement of the gripper).
<br>Set number of episodes and steps per episode
<br>'env'/'env_test'/'n_episodes' or 'env'/'env_train'/'n_episodes'
<br>'env'/'env_test'/'n_steps' or 'env'/'env_train'/'n_steps'
<br>The name of the log file :
<br>'env'/'log'/'name' : by default the name is 'log_main_json.txt'.

## How to generate a database of deformations

```
cd DDPG_GPU_MPI
python main_json.py --mode generate_db --config_file './trains_tests/simulation/generate_db/with_orientation/small/config.json'
```

The generation of the db takes into account the parameters included in 'config.json' (array specified in the key 'env'/'database'/'frite_parameters'/'parameters_array').
Each element of this array contains the pose and goal space dimensions as well as the number of deformations to generate.
The database will be created in a file named 'generate_db.txt'.
If you want to use this generated new db, you will have to copy this file into a config folder and rename it as 'db.txt'. 

### Database sizes: small, medium, large

The configs in './trains_tests/simulation/generate_db/with_orientation/' come in 3 workspace sizes: how far the gripper may move from its start position to deform the tube. Each one generates 1000 deformations (8 families of initial gripper rotation).

| Size | Goal box around the start position (approx.) | Used for |
|---|---|---|
| small | up to ~25 cm | **training** Agent<sub>o</sub> and Agent<sub>p</sub>, and testing |
| medium | up to ~30 cm | testing only (generalisation to a larger space) |
| large | up to ~40 cm, and lower | testing only (generalisation to a larger space) |

Only **small** is needed to train and to run the test example below. Medium and large are only needed for the tests on larger spaces (folders `test/.../medium_*` and `test/.../large_*`).

Each generation takes about 1.5 to 3 hours. The script waits for the Enter key at the start and at the end.

### Option 1: generate only the small database

```
cd DDPG_GPU_MPI
python main_json.py --mode generate_db --config_file './trains_tests/simulation/generate_db/with_orientation/small/config.json'
```

To keep it running if the SSH connection drops, run it in the background instead (`printf '\n\n'` presses Enter for you, `-u` writes the output at once):

```
cd DDPG_GPU_MPI
d=trains_tests/simulation/generate_db/with_orientation/small
rm -f $d/log_*.txt $d/generate_db.txt
printf '\n\n' | nohup python -u main_json.py --mode generate_db --config_file ./$d/config.json > /tmp/gen_small.txt 2>&1 &
```

### Option 2: generate the 3 databases in parallel

The code generates one database per command. This starts the 3 commands at the same time, in the background. Each one uses one CPU core, so the total time is about that of the slowest one (medium) instead of the sum. The results are the same as running them one after the other: each run has its own folder, log and output file.

```
cd DDPG_GPU_MPI
for s in small medium large; do
  d=trains_tests/simulation/generate_db/with_orientation/$s
  rm -f $d/log_*.txt $d/generate_db.txt
  printf '\n\n' | nohup python -u main_json.py --mode generate_db --config_file ./$d/config.json > /tmp/gen_$s.txt 2>&1 &
done
```

To keep only small after starting all 3, stop the other two with `kill <process number>` (the numbers printed at start, or found with `ps aux | grep generate_db`).

### Follow the progress

```
grep -c "Save meshes" /tmp/gen_small.txt /tmp/gen_medium.txt /tmp/gen_large.txt
tail -n 2 /tmp/gen_small.txt /tmp/gen_medium.txt /tmp/gen_large.txt
```

Each count goes up to 1000. A run is finished when its output ends with `End generate db`.

### Check a generated database

```
cd DDPG_GPU_MPI
for s in small medium large; do
  d=trains_tests/simulation/generate_db/with_orientation/$s
  echo "== $s: goals=$(( $(awk 'NF==9' $d/generate_db.txt | wc -l) / 4 ))  refused=$(grep -c 'OUT OF\|IK PRECISION' $d/log_env_rank0.txt)  tilt_refused=$(grep -c 'TILT REFUSED' $d/log_env_rank0.txt)  waits_60s=$(grep -c '0:01:00' /tmp/gen_$s.txt)"
done
```

Expected for each size: `goals=1000 refused=0 tilt_refused=0 waits_60s=0`, or very close.
- `refused`: moves the robot could not make (the target was saved anyway).
- `tilt_refused`: families whose initial gripper rotation was out of reach (their deformations were saved without the rotation).
- `waits_60s`: moves after which the tube never stopped moving.

See 'UR5E_CHANGES_LOG.md' for what these mean and what to do if they are not 0.

### Copy the databases into the config folders

Only after the check above. Small goes to the training folders and the small test folders; medium and large go to their test folders:

```
cd DDPG_GPU_MPI
G=trains_tests/simulation/generate_db/with_orientation
S=trains_tests/simulation
for f in $S/train/Agent_o $S/train/Agent_p/reward_*; do cp $G/small/generate_db.txt $f/db.txt; done
for s in small medium large; do
  for f in $S/test/Agent_o/${s}_* $S/test/MultiAC6/${s}_* $S/test/MultiAC6Star/*/${s}_*; do cp $G/$s/generate_db.txt $f/db.txt; done
done
```

With only small generated (option 1), run the first `for` line, then the second loop with `for s in small`.

The `AC3` and `AC6` folders use the databases without initial rotation ('generate_db/without_orientation/'), and the `real/` folders are for the real robot; these commands don't touch them.

## Learning algorithm on this branch: CrossQ

<br>The paper trains both agents with DDPG, and the `sbx-work` branch with the DDPG of sbx (Stable Baselines Jax). This branch (`cross-q`) trains and loads both agents with <b>CrossQ</b>, also from sbx (`from sbx import CrossQ`, sbx ≥ 0.28 checked), to compare the two.
<br>It uses the hyperparameters of ManeuverNet (Deflesselle et al., arXiv 2602.14726, Table II), which are also sbx CrossQ's defaults: learning rate 1e-3 for actor and critic, actor [256, 256], critics [1024, 1024], γ = 0.99, batch size 256, learning after 100 transitions, the actor updated once every 3 critic updates (`policy_delay` = 3), and Batch Renormalization with momentum 0.99 and a 100 000-step warm-up. ManeuverNet trains 1 env with one update per transition; with 32 envs, `gradient_steps` = 32 keeps that ratio. The config's `max_memory_size` sets the buffer.
<br>What differs: no Ornstein–Uhlenbeck noise (CrossQ explores with its stochastic policy and an automatically tuned entropy bonus), no target network (so no τ), and CrossQ's own parts: Batch Renormalization in the networks, 2 critics, Adam with β<sub>1</sub> = 0.5. Details: 'MultiAC6_GUIDE.md', Annex D.
<br>The config section is called `"crossq"` (it was `"ddpg"`, as on `sbx-work`): rename it in a config copied from `sbx-work` or from the paper's code.
<br>Names follow the robot, the UR5e: the Gym package is `gym_ur5e_frite` (was `gym_panda_frite`), the envs are `UR5eFriteEnvComplete-v0` and `UR5eFriteEnvRotationGripper-v0` (were `PandaFriteEnv...`), the arm class is `UR5eArm` in `ur5e_robot.py`, and the config section `"panda_parameters"` is `"ur5e_parameters"`. The weight folders keep their names (`env_panda`, `env_rotation_gripper`), and so do the ROS frames of the real-robot code.
<br>Train Agent<sub>o</sub> first: with orientation index 2, the Agent<sub>p</sub> env loads Agent<sub>o</sub>'s 'model.zip' as a CrossQ model.

## How to train Agent<sub>o</sub>

```
cd DDPG_GPU_MPI
python main_rotation_gripper.py --mode train --config_file './trains_tests/simulation/train/Agent_o/config.json'
```

<br>The original code ran `mpirun -n 32`: 32 processes ("ranks"), each doing `n_episodes` episodes, all training the same agent. This branch has no MPI: `n_episodes` is the <b>total</b> unless several envs run in parallel.
<br>Agent<sub>o</sub> runs in one env with `n_episodes` = 1920 (= 60 × 32, the paper's amount, about 4–5 min on kenobi). Its env has no physics and runs in a single process, so parallel envs would not make it faster. <b>Do not add `--n_envs`</b> here: it would multiply the 1920 episodes by N. See 'MultiAC6_GUIDE.md', Annex A.4, point 7.
<br>With CrossQ and full 100-step episodes, it took 8 min 13 s on kenobi (17 Dec). Its config now sets `"early_stop": true`: an episode ends at the first success, often after 1 or a few steps, so the 1920 episodes give far fewer transitions and updates than 1920 × 100 (see 'MultiAC6_GUIDE.md', Annex D.6).

<br>The database used is a file named 'db.txt' in the directory './trains_tests/simulation/train/Agent_o'
<br>The neural network weights of the Agent<sub>o</sub> will be saved in the directory './trains_tests/simulation/train/Agent_o/env_rotation_gripper'

## How to train Agent<sub>p</sub>

```
cd DDPG_GPU_MPI
python main_json.py --mode train --config_file './trains_tests/simulation/train/Agent_p/reward_max/config.json'
```

<br>Agent<sub>p</sub> runs 32 PyBullet simulations in parallel, like the 32 MPI ranks: `reward_max/config.json` sets `"crossq": {"n_envs": 32, "batch_size": 256, "gradient_steps": 32, "max_memory_size": 1000000}`, so its 100 `n_episodes` give 100 × 32 = 3200 episodes, with one update per transition on 256 samples, as in ManeuverNet. It needs about 35 GB of RAM and 32 free cores, and took about 26 h on kenobi with DDPG and full 300-step episodes (not yet measured with CrossQ).
<br>On this branch `reward_max/config.json` also sets `"early_stop": true`: an episode ends at the first success, so a run is much shorter than with full episodes (about 1 h 08 min with DDPG, before commit `a287fdc`). Remove the key, or set it to false, to train with full 300-step episodes as in the paper.
<br>Besides `env_panda/model.zip` (the last save), training keeps `env_panda/model_best.zip` (the round with the best mean reward) and, every 5 rounds (`"checkpoint_interval": 5`), `env_panda/checkpoints/model_round_XXX.zip`. To test one of them, copy it as `model.zip` into the test folder.
<br>`--n_envs N` on the command line replaces `mpirun -n N`: it overrides the config's `n_envs` and sets `gradient_steps` to N (`n_episodes` is then per env, as it was per rank). All Agent<sub>p</sub> configs and the `AC3` and `AC6` baselines now use `"batch_size": 256, "gradient_steps": 32`. With DDPG, 32 updates per step collapsed for `reward_max` (see 'MultiAC6_GUIDE.md', Annex A.4, point 2); CrossQ is designed for one update per transition, but watch the first rounds. For example, on a machine with fewer cores (the script prints a warning if the buffer cannot hold all the transitions):
<br>Training logs the mean / min / max reward of each round to W&B (Weights & Biases, project `multiac6`). Add `--no_wandb` to `main_json.py` or `main_rotation_gripper.py` to train without it, for example on a machine with no W&B login; the reward `.txt` files and the log file are written either way.
```
python main_json.py --mode train --n_envs 16 --config_file './trains_tests/simulation/train/Agent_p/reward_mean/config.json'
```
<br>`--gui true` forces 1 env (and `gradient_steps` = 1).

<br>The database used is a file named 'db.txt' in the directory './trains_tests/simulation/train/Agent_p/reward_max'
<br>The neural network weights will be saved in the directory './trains_tests/simulation/train/Agent_p/reward_max/env_panda'
<br>The neural network weights of the Agent<sub>o</sub> should be copied from the train folder (e.g., './trains_tests/simulation/train/Agent_o/env_rotation_gripper') and saved in the directory './trains_tests/simulation/train/Agent_p/reward_max/env_rotation_gripper'

## How to test in simulation MultiAC6

```
cd DDPG_GPU_MPI
python main_json.py --mode test --config_file './trains_tests/simulation/test/MultiAC6/small_0_05/config.json' --gui true
```

<br>The database used is a file named 'db.txt' in the directory './trains_tests/simulation/test/MultiAC6/small_0_05'
<br>The neural network weights should be copied from the train folder (e.g., './trains_tests/simulation/train/Agent_p/reward_max/env_panda') and saved in the directory './trains_tests/simulation/test/MultiAC6/small_0_05/env_panda'
<br>The neural network weights of the Agent<sub>o</sub> should be copied from the train folder (e.g., './trains_tests/simulation/train/Agent_o/env_rotation_gripper') and saved in the directory './trains_tests/simulation/test/MultiAC6/small_0_05/env_rotation_gripper'

## How to test MultiAC6 with a real robot

```
cd DDPG_GPU_MPI
<br>python main_json.py --mode test_real --config_file './trains_tests/real/MultiAC6/config.json' --gui true
```

<br>The deformations to reach are contained in a file named "db_selected_save.txt".
<br> Note that, these instructions assume that ROS Noetic is already installed as well as the Panda robot controller (e.g., [https://github.com/lequievre/panda_controllers/tree/main](https://github.com/lequievre/panda_controllers/tree/main)).


<be>
<br><a id="note1" href="#note1ref"><sup>1</sup></a> Univ. Bordeaux, CNRS, Bordeaux INP, LaBRI, UMR 5800, F-33400 Talence, France.
<br><a id="note2" href="#note2ref"><sup>2</sup></a> CNRS, Clermont Auvergne INP, Institut Pascal,  Université Clermont Auvergne, Clermont-Ferrand, France.
<br><a id="note3" href="#note3ref"><sup>3</sup></a> Instituto de Investigación en Ingeniería de Aragón, Universidad de Zaragoza, Zaragoza, Spain.
<br><a id="note4" href="#note4ref"><sup>4</sup></a> Centro Singular de Investigación en Tecnoloxías Intelixentes (CiTIUS),  Universidade de Santiago de Compostela, Santiago de Compostela, Spain.
<br><a id="note5" href="#note5ref"><sup>5</sup></a> <strong>Citation reference:</strong> M. Daniel, A. Magassouba, M. Aranda, L. Lequièvre, J. A. Corrales Ramón, R. Iglesias Rodriguez, and Y. Mezouar, "Multi Actor-Critic DDPG for Robot Action Space Decomposition: A Framework to Control Large 3D Deformation of Soft Linear Objects," in <i>IEEE Robotics and Automation Letters</i>, vol. 9, no. 2, pp. 1318-1325, Feb. 2024, doi: 10.1109/LRA.2023.3342672.
