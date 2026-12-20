"""
Helpers to train / run the agents with the CrossQ of sbx (Stable Baselines Jax).

- BulletEnvAdapter : turns a gym_ur5e_frite env (reset_bullet / step_bullet API)
  into a standard gymnasium.Env usable by sbx.
- EpisodeLoggerCallback : writes mean/min/max rewards files, log file,
  periodic saves, and stops after a given number of episodes.
- make_crossq / load_crossq : create or load an sbx CrossQ with the hyperparameters
  of the old hand-written PyTorch DDPG, where CrossQ has the same ones.

IMPORTANT : this module imports JAX (through sbx). The JAX GPU memory env
variables must be set BEFORE importing it (see top of main_*.py).
"""

import os
import subprocess
from datetime import datetime
import numpy as np
import wandb
import gymnasium
from gymnasium import spaces as gym_spaces

from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from sbx import CrossQ


def to_gymnasium_box(space):
	return gym_spaces.Box(low=np.asarray(space.low, dtype=np.float32), high=np.asarray(space.high, dtype=np.float32), dtype=np.float32)


class BulletEnvAdapter(gymnasium.Env):
	"""
	Wrap a gym_ur5e_frite env so sbx can drive it.

	reset() : optionally reset_env_bullet() (reload the whole pybullet world), then reset_bullet().
	step()  : step_bullet(), episode ends when :
	            - n_steps reached                        -> truncated
	              (by default reaching the goal does NOT end the episode, as in
	              the old MPI loop; done is passed in info['goal_reached'])
	            - early_stop=True and goal reached       -> terminated
	              ("crossq": {"early_stop": true} in config.json)
	            - simulation exploded (info['exploded']) -> truncated, and the
	              world is reloaded at the next reset. The exploded transition is
	              replaced by the last valid observation (reward of the previous step)
	              so that no garbage state goes into the replay buffer.
	"""

	metadata = {"render_modes": []}

	def __init__(self, env, n_steps, reset_env_each_episode=False, rank=0, gui=False, early_stop=False):
		super().__init__()
		self.env = env
		self.n_steps = n_steps
		self.early_stop = early_stop
		self.reset_env_each_episode = reset_env_each_episode
		self.rank = rank
		self.gui = gui

		self.observation_space = to_gymnasium_box(env.observation_space)
		self.action_space = to_gymnasium_box(env.action_space)

		self.episode = -1
		self.step_count = 0
		self.episode_reward = 0.0
		self.need_reset_env = False
		self.last_obs = None
		self.last_reward = 0.0

	def reset(self, *, seed=None, options=None):
		super().reset(seed=seed)
		if seed is not None:
			self.env.seed(seed)

		if self.reset_env_each_episode or self.need_reset_env:
			self.env.reset_env_bullet()
		self.need_reset_env = False

		out = self.env.reset_bullet()
		info = {}
		# UR5eFriteEnvWrapperReward* return (obs, initial_error), rotation gripper env returns obs only
		if isinstance(out, tuple):
			obs, initial_error = out
			info['initial_error'] = initial_error
		else:
			obs = out

		if self.gui:
			self.env.draw_env_box()
			self.env.draw_frite_parameters()

		self.episode += 1
		self.step_count = 0
		self.episode_reward = 0.0
		self.last_reward = 0.0
		self.last_obs = np.asarray(obs, dtype=np.float32)
		return self.last_obs, info

	def step(self, action):
		obs, reward, done, info = self.env.step_bullet(np.asarray(action), self.rank, self.episode, self.step_count)
		self.step_count += 1
		info = dict(info)

		exploded = bool(info.get('exploded', False))
		if exploded:
			print('*** Exploded detected, rank is: {}, episode is: {}, step is: {}'.format(self.rank, self.episode, self.step_count))
			self.need_reset_env = True
			obs = self.last_obs
			reward = self.last_reward
			terminated = False
			truncated = True
		else:
			obs = np.asarray(obs, dtype=np.float32)
			reward = float(reward)
			# By default keep stepping after success, as the old MPI loop did: an
			# episode lasts n_steps (or ends on an explosion). With early_stop,
			# the episode ends at the first success.
			terminated = self.early_stop and bool(done)
			truncated = self.step_count >= self.n_steps
			info['goal_reached'] = bool(done)

		self.last_obs = obs
		self.last_reward = reward
		self.episode_reward += reward

		if terminated or truncated:
			info['episode_reward'] = self.episode_reward
			info['episode_exploded'] = exploded

		return obs, reward, terminated, truncated, info


class GoalDoneReplayBuffer(ReplayBuffer):
	"""
	Replay buffer that stores done = "goal reached at this step", as the old
	MPI loop did (agent.memory.push(..., done) at every step, without ending
	the episode).

	By default the adapter never sets terminated (episodes last n_steps), so the
	done that sbx passes here is only "episode over". It is replaced by
	info['goal_reached'] from BulletEnvAdapter.step(). Use it with
	handle_timeout_termination=False: the done stored is then exactly the
	goal flag, also at the last step, like the old code.
	"""

	def add(self, obs, next_obs, action, reward, done, infos):
		goal_done = np.array([bool(info.get('goal_reached', False)) for info in infos], dtype=np.float32)
		super().add(obs, next_obs, action, reward, goal_done, infos)


class EpisodeLoggerCallback(BaseCallback):
	"""
	Replaces the logging of the old MPI training loop.
	Every n_envs finished episodes (= one "episode" of the old N MPI ranks) it writes
	the mean / min / max episode reward in mean_rewards.txt, min_rewards.txt, max_rewards.txt.
	Saves the model every log_interval of those episodes, and stops training after n_episodes.
	An exploded episode takes the reward of the previous episode of the same env (as before).

	Each save overwrites save_path (model.zip), so two more copies are kept, so that a
	good model is not lost if training later degrades:
	  - <save_path>_best.zip : the model of the round with the highest mean reward so far;
	  - checkpoints/model_round_XXX.zip next to save_path, every checkpoint_interval
	    rounds (0 = none, the default).
	"""

	def __init__(self, n_envs, n_episodes, log_interval, save_path, log_dir, file_log, checkpoint_interval=0, verbose=0):
		super().__init__(verbose)
		self.n_envs = n_envs
		self.n_episodes = n_episodes
		self.log_interval = log_interval
		self.save_path = save_path
		self.best_path = save_path + "_best"
		self.best_mean_reward = -np.inf
		self.checkpoint_interval = checkpoint_interval
		self.checkpoint_dir = os.path.join(os.path.dirname(save_path), "checkpoints")
		self.file_log = file_log
		self.f_mean_rewards = open(os.path.join(log_dir, "mean_rewards.txt"), "w+")
		self.f_max_rewards = open(os.path.join(log_dir, "max_rewards.txt"), "w+")
		self.f_min_rewards = open(os.path.join(log_dir, "min_rewards.txt"), "w+")
		self.previous_rewards = [-300.0] * n_envs
		self.pending_rewards = []
		self.episode = 0

	def _on_step(self):
		for i, info in enumerate(self.locals["infos"]):
			if 'episode_reward' not in info:
				continue
			if info.get('episode_exploded', False):
				episode_reward = self.previous_rewards[i]
			else:
				episode_reward = info['episode_reward']
				self.previous_rewards[i] = episode_reward
			self.pending_rewards.append(episode_reward)

			if len(self.pending_rewards) >= self.n_envs:
				self._log_episode()
				if self.episode >= self.n_episodes:
					return False
		return True

	def _log_episode(self):
		rewards = np.array(self.pending_rewards)
		self.pending_rewards = []
		mean_reward, min_reward, max_reward = rewards.mean(), rewards.min(), rewards.max()

		if wandb.run is not None:
			wandb.log({"episode": self.episode, "reward/mean": mean_reward, "reward/min": min_reward, "reward/max": max_reward})

		self.f_mean_rewards.write("{} {:.3f}\n".format(self.episode, mean_reward))
		self.f_min_rewards.write("{} {:.3f}\n".format(self.episode, min_reward))
		self.f_max_rewards.write("{} {:.3f}\n".format(self.episode, max_reward))
		for f in (self.f_mean_rewards, self.f_min_rewards, self.f_max_rewards):
			f.flush()

		print('=> episode is: {}, eval success rate is: {:.3f}'.format(self.episode, mean_reward))
		self.file_log.write('=> episode is: {}, eval success rate is: {:.3f}\n'.format(self.episode, mean_reward))
		self.file_log.flush()

		if self.episode % self.log_interval == 0:
			save_model(self.model, self.save_path)

		# best round so far (training reward, with exploration noise)
		if mean_reward > self.best_mean_reward:
			self.best_mean_reward = mean_reward
			self.model.save(self.best_path)
			self.file_log.write('=> best model so far: episode {}, mean reward {:.3f}, saved to {}.zip\n'.format(self.episode, mean_reward, self.best_path))
			self.file_log.flush()

		# one file per checkpoint, never overwritten
		if self.checkpoint_interval > 0 and (self.episode + 1) % self.checkpoint_interval == 0:
			os.makedirs(self.checkpoint_dir, exist_ok=True)
			checkpoint_path = os.path.join(self.checkpoint_dir, "model_round_{:03d}".format(self.episode))
			self.model.save(checkpoint_path)
			self.file_log.write('=> checkpoint: episode {}, mean reward {:.3f}, saved to {}.zip\n'.format(self.episode, mean_reward, checkpoint_path))
			self.file_log.flush()

		self.episode += 1

	def _on_training_end(self):
		for f in (self.f_mean_rewards, self.f_min_rewards, self.f_max_rewards):
			f.close()


def resolve_n_envs(crossq_config, cli_n_envs, gui=False):
	"""Number of parallel envs: --n_envs N from the command line wins over "crossq": {"n_envs"}.

	--n_envs N works like the old `mpirun -n N`: n_episodes is then per env, and
	gradient_steps is set to N so each transition still gets one update (Annex A.4, point 2).
	The GUI shows one simulation, so it forces 1 env, and then 1 update per transition.
	"""
	n_envs = cli_n_envs if cli_n_envs is not None else crossq_config.get("n_envs", 1)
	if gui and n_envs > 1:
		print("GUI mode : force crossq_n_envs = 1 and crossq_gradient_steps = 1")
		n_envs = 1
		crossq_config["gradient_steps"] = 1
	elif cli_n_envs is not None:
		crossq_config["gradient_steps"] = n_envs
	crossq_config["n_envs"] = n_envs
	return n_envs


def init_wandb(config_file, config_data, n_envs):
	"""Start a W&B run with a name that says which training it is, e.g.
	"Agent_p/reward_max | cross-q | 32 envs, grad 32, batch 256, early stop | 12-18 11:25".
	Runs of the same config share a group, and the curves are plotted against the round."""
	crossq_config = config_data["crossq"]
	parts = os.path.normpath(config_file).split(os.sep)
	agent = "/".join(parts[parts.index("train") + 1:-1]) if "train" in parts else os.path.dirname(config_file)
	try:
		branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)), stderr=subprocess.DEVNULL, text=True).strip()
	except (OSError, subprocess.CalledProcessError):
		branch = "no-git"
	episodes = "early stop" if crossq_config.get("early_stop", False) else "full episodes"
	settings = "{} env{}, grad {}, batch {}, {}".format(n_envs, "s" if n_envs > 1 else "", crossq_config.get("gradient_steps", 1), crossq_config["batch_size"], episodes)
	name = "{} | {} | {} | {}".format(agent, branch, settings, datetime.now().strftime("%m-%d %H:%M"))
	wandb.init(project="multiac6", name=name, group=agent, tags=[branch, agent, episodes], config=config_data)
	wandb.define_metric("episode")
	wandb.define_metric("reward/*", step_metric="episode")


def warn_if_buffer_too_small(crossq_config, n_episodes, n_steps, n_envs):
	# the old ranks never dropped a transition, so the shared buffer should hold them all (Annex A.4, point 3)
	n_transitions = n_episodes * n_steps * n_envs
	if crossq_config["max_memory_size"] < n_transitions:
		print("WARNING : max_memory_size = {} < {} transitions of this training, the oldest will be dropped".format(crossq_config["max_memory_size"], n_transitions))


def crossq_kwargs(crossq_config):
	# Same hyperparameters as ManeuverNet (Deflesselle et al., arXiv 2602.14726, Table II and its
	# config hourglass_1_2.toml), which are also sbx CrossQ's defaults.
	# ManeuverNet trains 1 env with 1 update per transition. With n_envs parallel envs,
	# gradient_steps = n_envs keeps that ratio (set by resolve_n_envs / the configs).
	# CrossQ has no target network (so no tau) and explores with its own stochastic
	# policy and entropy bonus (ent_coef="auto"), so no OU noise is added.
	# CrossQ's own internals are kept: BatchRenorm in actor and critic, 2 critics,
	# Adam with beta1 = 0.5.
	return dict(
		learning_rate=1e-3,                 # actor and critic (ManeuverNet: alpha_A = alpha_C = 1e-3)
		buffer_size=crossq_config["max_memory_size"],
		replay_buffer_class=GoalDoneReplayBuffer,   # done = goal reached, as in the old memory.push
		replay_buffer_kwargs=dict(handle_timeout_termination=False),
		learning_starts=100,                # sbx CrossQ default, not set in ManeuverNet's config
		batch_size=crossq_config["batch_size"],   # 256 in every training config, as in ManeuverNet
		gamma=0.99,
		train_freq=1,
		gradient_steps=crossq_config.get("gradient_steps", 1),
		policy_delay=3,                     # actor updated once every 3 critic updates
		ent_coef="auto",
		target_entropy="auto",
		policy_kwargs=dict(
			net_arch=dict(pi=[256, 256], qf=[1024, 1024]),   # actor [256, 256], critics [1024, 1024]
			batch_norm_momentum=0.99,
			renorm_warmup_steps=100_000,
		),
	)


def make_crossq(vec_env, crossq_config, n_envs, seed):
	return CrossQ("MlpPolicy", vec_env, seed=seed, verbose=0, **crossq_kwargs(crossq_config))


def load_crossq(path, vec_env=None, crossq_config=None, n_envs=1):
	"""Load a saved sbx CrossQ (path with or without .zip). Give vec_env + crossq_config to continue training."""
	if vec_env is None:
		model = CrossQ.load(path)
	else:
		model = CrossQ.load(path, env=vec_env, replay_buffer_class=GoalDoneReplayBuffer, replay_buffer_kwargs=dict(handle_timeout_termination=False))
	print("====================================")
	print("model has been loaded from {}".format(path))
	print("====================================")
	return model


def save_model(model, path):
	os.makedirs(os.path.dirname(path), exist_ok=True)
	model.save(path)
	print("====================================")
	print("Model has been saved to {}".format(path))
	print("====================================")


def predict(model, state):
	"""Deterministic action (mode of the policy, no sampling), same role as the old DDPGagent.get_action()."""
	action, _ = model.predict(np.asarray(state, dtype=np.float32), deterministic=True)
	return action
