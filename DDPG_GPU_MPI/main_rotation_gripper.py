"""
Laurent LEQUIEVRE
Research Engineer, CNRS (France)
ISPR - MACCS Team
Institut Pascal UMR6602
laurent.lequievre@uca.fr

Melodie DANIEL
Post-doctorate
ISPR - MACCS Team
Institut Pascal UMR6602
melodie.daniel@sigma-clermont.fr
"""

import os

# JAX GPU memory : must be set BEFORE jax / sbx is imported.
# By default JAX preallocates 75% of the GPU memory at startup -> disabled here.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".75"  # uncomment to cap JAX to 75% of the GPU instead

import sys
import gym
import numpy as np
import random

import argparse
import time
from datetime import datetime
import wandb

from stable_baselines3.common.vec_env import DummyVecEnv
from sbx_utils import BulletEnvAdapter, EpisodeLoggerCallback, make_crossq, load_crossq, save_model, predict, resolve_n_envs, warn_if_buffer_too_small, init_wandb

import gym_ur5e_frite
from database_frite import Database_Frite

from json_decoder import JsonDecoder

parser = argparse.ArgumentParser()
parser.add_argument('--mode', default='train', type=str) # mode = 'train' or 'test' or 'debug_cartesian' or 'debug_articular'
parser.add_argument('--config_file', default='./configs/default/default.json', type=str)
parser.add_argument('--n_envs', default=None, type=int) # parallel envs for training, like mpirun -n N (overrides "crossq": {"n_envs"}, sets gradient_steps = N)
parser.add_argument('--no_wandb', action='store_true') # train without logging to W&B (the reward .txt files and the "log" file are still written)

args = parser.parse_args()


def make_rotation_env(json_decoder, env_name, n_steps, rank):
	def _init():
		db = Database_Frite(json_decoder=json_decoder)
		env = gym.make(env_name, database=db, json_decoder=json_decoder, env_rank=rank)
		return BulletEnvAdapter(env, n_steps=n_steps, reset_env_each_episode=False, rank=rank, early_stop=json_decoder.config_data["crossq"].get("early_stop", False))
	return _init


def main():

	if not os.path.isfile(args.config_file):
			raise RuntimeError("=> Config file JSON to load does not exit : " + args.config_file)
			return

	json_decoder = JsonDecoder(args.config_file)

	os.environ['OMP_NUM_THREADS'] = '1'
	os.environ['MKL_NUM_THREADS'] = '1'

	env_name = json_decoder.config_data["env"]["rotation_gripper_parameters"]["name"]
	env_random_seed = json_decoder.config_data["env"]["random_seed"]

	print("** ENV PARAMETERS **")
	print("env_name = {}".format(env_name))
	print("env_random_seed = {}".format(env_random_seed))

	crossq_config = json_decoder.config_data["crossq"]
	crossq_max_memory_size = crossq_config["max_memory_size"]
	crossq_batch_size = crossq_config["batch_size"]
	crossq_log_interval = crossq_config["log_interval"]
	# number of envs trained in parallel (replaces the MPI ranks) : --n_envs, else config, else 1
	crossq_n_envs = resolve_n_envs(crossq_config, args.n_envs)

	print("** CrossQ (sbx) PARAMETERS **")
	print("crossq_batch_size = {}".format(crossq_batch_size))
	print("crossq_max_memory_size = {}".format(crossq_max_memory_size))
	print("crossq_log_interval = {}".format(crossq_log_interval))
	print("crossq_n_envs = {}".format(crossq_n_envs))
	print("crossq_gradient_steps = {}".format(crossq_config.get("gradient_steps", 1)))

	log_name = json_decoder.config_data["log"]["name"]
	database_name = json_decoder.config_data["database"]["name"]

	print("** LOG PARAMETERS **")
	print("log_name = {}".format(log_name))

	if not os.path.isfile(json_decoder.config_dir_name  + database_name):
		raise RuntimeError("=> Database file to load does not exit : " + json_decoder.config_dir_name  + database_name)
		return

	file_log = open(json_decoder.config_dir_name + log_name, "w+")

	# sbx model saved as <config_dir>/env_rotation_gripper/model.zip
	model_path = json_decoder.config_dir_name + 'env_rotation_gripper/model'

	if args.mode == 'test':
		print("TEST MODE !")

		start=datetime.now()

		file_log.write("mode test !\n")

		db = Database_Frite(json_decoder=json_decoder)
		env = gym.make(env_name, database=db, json_decoder = json_decoder, env_rank=0)
		env.seed(env_random_seed)

		model = load_crossq(model_path)
		n_episodes = json_decoder.config_data["env_test"]["n_episodes"]
		n_steps = json_decoder.config_data["env_test"]["n_steps"]


		file_log.write("** ENV MODE TEST **\n")
		file_log.write("config_file = {}\n".format(args.config_file))
		file_log.write("n_episodes = {}\n".format(n_episodes))
		file_log.write("n_steps = {}\n".format(n_steps))
		file_log.flush()

		print("** ENV MODE TEST **")
		print("n_episodes = {}".format(n_episodes))
		print("n_steps = {}".format(n_steps))

		nb_dones = 0
		sum_distance_error = 0
		list_episode_error = []
		for episode in range(n_episodes):
			print("Episode : {}".format(episode))
			file_log.write("Episode : {}\n".format(episode))

			print("RESET !")
			file_log.write("RESET !\n")
			state = env.reset_bullet()

			current_distance_error = 0

			for step in range(n_steps):
				action = predict(model, state)

				print("action={}".format(action))
				file_log.write("action = {}\n".format(action))
				file_log.flush()

				new_state, reward, done, info = env.step_bullet(action, rank=0, episode=episode, step=step)
				current_distance_error = info['distance_error']

				print("step={}, distance_error={}\n".format(step,info['distance_error']))
				file_log.write("step={}, distance_error={}\n".format(step,info['distance_error']))
				file_log.flush()

				#print("step={}, action={}, reward={}, done={}, info={}".format(step,action,reward, done, info))
				state = new_state

				if done:
				   print("done with step={}  !".format(step))
				   file_log.write("done with step={}  !\n".format(step))

				   nb_dones+=1
				   break

			sum_distance_error += current_distance_error
			list_episode_error.append(current_distance_error)

		print("nb dones = {}".format(nb_dones))
		print("mean distance error = {}".format(sum_distance_error/n_episodes))
		print("sum distance error = {}".format(sum_distance_error))
		print("std error episode = {}, min error episode = {}, max error episode = {}".format(np.std(np.array(list_episode_error)),min(list_episode_error),max(list_episode_error)))
		print("time elapsed = {}".format(datetime.now()-start))

		file_log.write("nb dones = {}\n".format(nb_dones))
		file_log.write("mean distance error = {}\n".format(sum_distance_error/n_episodes))
		file_log.write("sum distance error = {}\n".format(sum_distance_error))
		file_log.write("std error episode = {}, min error episode = {}, max error episode = {}".format(np.std(np.array(list_episode_error)),min(list_episode_error),max(list_episode_error)))
		file_log.write("time elapsed = {}\n".format(datetime.now()-start))
		file_log.flush()

		file_log.close()

		input("hit return to exit !")

	elif args.mode == 'train':
		print("TRAIN MODE !")
		start=datetime.now()

		n_episodes = json_decoder.config_data["env_train"]["n_episodes"]
		n_steps = json_decoder.config_data["env_train"]["n_steps"]
		crossq_load = crossq_config["load"]

		print("** ENV MODE TRAIN OPTIONS **")
		print("n_episodes = {}".format(n_episodes))
		print("n_steps = {}".format(n_steps))
		print("crossq_load = {}".format(crossq_load))

		file_log.write("** ENV MODE TRAIN OPTIONS **\n")
		file_log.write("config_file = {}\n".format(args.config_file))
		file_log.write("n_episodes = {}\n".format(n_episodes))
		file_log.write("n_steps = {}\n".format(n_steps))
		file_log.write("crossq_load = {}\n".format(crossq_load))
		file_log.write("crossq_n_envs = {}\n".format(crossq_n_envs))
		file_log.write("crossq_gradient_steps = {}\n".format(crossq_config.get("gradient_steps", 1)))
		file_log.flush()
		warn_if_buffer_too_small(crossq_config, n_episodes, n_steps, crossq_n_envs)

		# rotation gripper env is pure numpy (no pybullet) -> all envs can live in this process
		vec_env = DummyVecEnv([make_rotation_env(json_decoder, env_name, n_steps, rank) for rank in range(crossq_n_envs)])

		if crossq_load:
			model = load_crossq(model_path, vec_env=vec_env, crossq_config=crossq_config, n_envs=crossq_n_envs)
		else:
			model = make_crossq(vec_env, crossq_config, crossq_n_envs, seed=env_random_seed)

		callback = EpisodeLoggerCallback(n_envs=crossq_n_envs, n_episodes=n_episodes, log_interval=crossq_log_interval, save_path=model_path, log_dir=json_decoder.config_dir_name, file_log=file_log, checkpoint_interval=crossq_config.get("checkpoint_interval", 0))

		if args.no_wandb:
			print("W&B off (--no_wandb)")
		else:
			init_wandb(args.config_file, json_decoder.config_data, crossq_n_envs)

		# upper bound : the callback stops training after n_episodes (x n_envs) episodes
		model.learn(total_timesteps=n_episodes * n_steps * crossq_n_envs, callback=callback, reset_num_timesteps=not crossq_load)

		save_model(model, model_path)
		vec_env.close()
		if not args.no_wandb:
			wandb.finish()
		print("end mode train !")
		print("time elapsed = {}".format(datetime.now()-start))
		file_log.write("end mode train !\n")
		file_log.write("time elapsed = {}\n".format(datetime.now()-start))
		file_log.flush()
		file_log.close()

	elif args.mode == 'simple_test':
		print("SIMPLE TEST MODE !")
		input("hit return to exit !")

	else:
		raise NameError("mode wrong!!!")

if __name__ == '__main__':
	main()
