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
# By default JAX preallocates 75% of the GPU memory at startup -> disabled here
# (needed when several training processes share the same GPU, see crossq "n_envs").
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".75"  # uncomment to cap JAX to 75% of the GPU instead

import sys
import gym
import numpy as np
import random

import argparse
import time
from datetime import datetime

import pybullet as p

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from sbx_utils import BulletEnvAdapter, EpisodeLoggerCallback, make_crossq, load_crossq, save_model, predict, resolve_n_envs, warn_if_buffer_too_small, init_wandb

import gym_ur5e_frite
from database_frite import Database_Frite

from gym_ur5e_frite.envs.environment import Environment
from gym_ur5e_frite.envs.ur5e_frite_env_wrapper_reward_max import UR5eFriteEnvWrapperRewardMax
from gym_ur5e_frite.envs.ur5e_frite_env_wrapper_reward_mean import UR5eFriteEnvWrapperRewardMean
from gym_ur5e_frite.envs.ur5e_frite_env_wrapper_reward_dtw import UR5eFriteEnvWrapperRewardDTW

from json_decoder import JsonDecoder
import wandb

parser = argparse.ArgumentParser()
parser.add_argument('--mode', default='train', type=str) # mode = 'train' or 'test' or 'test_real' or 'generate_db'
parser.add_argument('--gui', default=False, type=bool) # use gui to see graphic results
parser.add_argument('--config_file', default='./configs/default/default.json', type=str)
parser.add_argument('--n_envs', default=None, type=int) # parallel envs for training, like mpirun -n N (overrides "crossq": {"n_envs"}, sets gradient_steps = N)
parser.add_argument('--no_wandb', action='store_true') # train without logging to W&B (the reward .txt files and the "log" file are still written)

args = parser.parse_args()


def build_env(json_decoder, gui, rank, db=None):
	"""Create one pybullet simulation + UR5eFriteEnvComplete + reward wrapper (one per process : pybullet uses a global client)."""
	env_name = json_decoder.config_data["env"]["name"]
	env_reward_type = json_decoder.config_data["env"]["reward_parameters"]["reward_index"]

	env_pybullet = Environment(json_decoder=json_decoder, gui=gui)
	env_pybullet.startThread()

	if db is None:
		db = Database_Frite(json_decoder=json_decoder)

	# what kind of reward ? ( 0 = Mean, 1 = Max, 2 = DTW)
	if env_reward_type == 0:
			env = UR5eFriteEnvWrapperRewardMean(gym.make(env_name, database=db, json_decoder = json_decoder, env_pybullet=env_pybullet, gui=gui, env_rank=rank))
	elif env_reward_type == 1:
			env = UR5eFriteEnvWrapperRewardMax(gym.make(env_name, database=db, json_decoder = json_decoder, env_pybullet=env_pybullet, gui=gui, env_rank=rank))
	elif env_reward_type == 2:
			env = UR5eFriteEnvWrapperRewardDTW(gym.make(env_name, database=db, json_decoder = json_decoder, env_pybullet=env_pybullet, gui=gui, env_rank=rank))
	else:
			raise RuntimeError("=> NO REWARD TYPE SPECIFIED INTO CONFIG FILE !!!!")

	env.seed(json_decoder.config_data["env"]["random_seed"] + rank)
	return env


def make_train_env(json_decoder, gui, rank, n_steps):
	def _init():
		env = build_env(json_decoder, gui, rank)
		# old training loop called reset_env_bullet() at every episode
		return BulletEnvAdapter(env, n_steps=n_steps, reset_env_each_episode=True, rank=rank, gui=gui, early_stop=json_decoder.config_data["crossq"].get("early_stop", False))
	return _init


def main():
	
	if not os.path.isfile(args.config_file):
			raise RuntimeError("=> Config file JSON to load does not exit : " + args.config_file)
			return

	json_decoder = JsonDecoder(args.config_file)

	os.environ['OMP_NUM_THREADS'] = '1'
	os.environ['MKL_NUM_THREADS'] = '1'

	env_name = json_decoder.config_data["env"]["name"]
	env_random_seed = json_decoder.config_data["env"]["random_seed"]
	env_time_set_action = json_decoder.config_data["env"]["time_set_action"]
	env_reward_type = json_decoder.config_data["env"]["reward_parameters"]["reward_index"]
	
	print("** ENV PARAMETERS **")
	print("env_name = {}".format(env_name))
	print("env_random_seed = {}".format(env_random_seed))
	print("env_time_set_action = {}".format(env_time_set_action))
	
	crossq_config = json_decoder.config_data["crossq"]
	crossq_max_memory_size = crossq_config["max_memory_size"]
	crossq_batch_size = crossq_config["batch_size"]
	crossq_log_interval = crossq_config["log_interval"]
	# number of simulations trained in parallel (replaces the MPI ranks) : --n_envs, else config, else 1
	crossq_n_envs = resolve_n_envs(crossq_config, args.n_envs, gui=args.gui)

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

	rank = 0

	if not os.path.isfile(json_decoder.config_dir_name  + database_name):
		raise RuntimeError("=> Database file to load does not exit : " + json_decoder.config_dir_name  + database_name)
		return

	file_log = open(json_decoder.config_dir_name + log_name, "w+")

	# sbx model saved as <config_dir>/env_panda/model.zip
	model_path = json_decoder.config_dir_name + 'env_panda/model'

	# in train mode the simulations are created inside the vectorized env (one per process)
	if args.mode != 'train':
		db = Database_Frite(json_decoder=json_decoder)
		env = build_env(json_decoder, args.gui, rank, db=db)

	if args.mode == 'test':
		print("TEST MODE !")
		
		start=datetime.now()
		
		file_log.write("mode test !\n")
		
		model = load_crossq(model_path)
		n_episodes = json_decoder.config_data["env_test"]["n_episodes"]
		n_steps = json_decoder.config_data["env_test"]["n_steps"]
		do_reset_env = json_decoder.config_data["env"]["do_reset_env"]
		wait_time_sleep_after_draw_env_box = json_decoder.config_data["env_test"]["wait_time_sleep_after_draw_env_box"]
		wait_time_sleep_end_episode = json_decoder.config_data["env_test"]["wait_time_sleep_end_episode"]
		do_episode_hit_return = json_decoder.config_data["env_test"]["do_episode_hit_return"]
		
		file_log.write("** ENV MODE TEST **\n")
		file_log.write("config_file = {}\n".format(args.config_file))
		file_log.write("n_episodes = {}\n".format(n_episodes))
		file_log.write("n_steps = {}\n".format(n_steps))
		file_log.write("do_reset_env = {}\n".format(do_reset_env))
		file_log.write("wait_time_sleep_after_draw_env_box = {}\n".format(wait_time_sleep_after_draw_env_box))
		file_log.write("wait_time_sleep_end_episode = {}\n".format(wait_time_sleep_end_episode))
		file_log.write("do_episode_hit_return = {}\n".format(do_episode_hit_return))
		
		print("** ENV MODE TEST **")
		print("n_episodes = {}".format(n_episodes))
		print("n_steps = {}".format(n_steps))
		print("do_reset_env = {}".format(do_reset_env))
		print("wait_time_sleep_after_draw_env_box = {}".format(wait_time_sleep_after_draw_env_box))
		print("wait_time_sleep_end_episode = {}".format(wait_time_sleep_end_episode))
		print("do_episode_hit_return = {}".format(do_episode_hit_return))
				
		nb_dones = 0
		sum_distance_error = 0
		list_episode_error = []
		
		# initial error
		initial_error = 0
		sum_initial_error = 0
		list_initial_error = []
		
		for episode in range(n_episodes):
			print("Episode : {}".format(episode))
			file_log.write("Episode : {}\n".format(episode))
			file_log.flush()
		   
			if do_reset_env:
				print("RESET ENV !")
				file_log.write("RESET ENV !\n")
				file_log.flush()
				env.reset_env_bullet()
							
			state, initial_error = env.reset_bullet()
			file_log.write("initial distance error = {}\n".format(initial_error))
			file_log.flush()
			list_initial_error.append(initial_error)
			sum_initial_error+=initial_error
				
			if (args.gui):
				env.draw_env_box()
				env.draw_frite_parameters()
				time.sleep(wait_time_sleep_after_draw_env_box)
			   
			current_distance_error = 0
			
			for step in range(n_steps):
				action = predict(model, state)
				
				print("action={}".format(action))
				file_log.write("action = {}\n".format(action))
				file_log.flush()
			   
				new_state, reward, done, info = env.step_bullet(action, rank=rank, episode=episode, step=step)
				current_distance_error = info['distance_error']
				if (args.gui) and env.is_graphic_mode == False:
					env.draw_id_to_follow()
				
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
				   
			if (args.gui):
				if do_episode_hit_return:
					input("hit return to continue !")
				else:
					time.sleep(wait_time_sleep_end_episode)
			
		   
			sum_distance_error += current_distance_error
			list_episode_error.append(current_distance_error)
		print("time_set_action = {}".format(env_time_set_action))
		print("nb dones = {}".format(nb_dones))
		print("mean distance error = {}".format(sum_distance_error/n_episodes))
		print("sum distance error = {}".format(sum_distance_error))
		print("std error episode = {}, min error episode = {}, max error episode = {}".format(np.std(np.array(list_episode_error)),min(list_episode_error),max(list_episode_error)))
		# initial error
		print("mean initial distance error = {}".format(sum_initial_error/n_episodes))
		print("max initial distance error = {}".format(max(list_initial_error)))
		print("min initial distance error = {}".format(min(list_initial_error)))
		print("time elapsed = {}".format(datetime.now()-start))
		
		file_log.write("time_set_action = {}\n".format(env_time_set_action))
		file_log.write("nb dones = {}\n".format(nb_dones))
		file_log.write("mean distance error = {}\n".format(sum_distance_error/n_episodes))
		file_log.write("sum distance error = {}\n".format(sum_distance_error))
		file_log.write("std error episode = {}, min error episode = {}, max error episode = {}\n".format(np.std(np.array(list_episode_error)),min(list_episode_error),max(list_episode_error)))
		# initial error
		file_log.write("mean initial distance error = {}\n".format(sum_initial_error/n_episodes))
		file_log.write("max initial distance error = {}\n".format(max(list_initial_error)))
		file_log.write("min initial distance error = {}\n".format(min(list_initial_error)))
		file_log.write("time elapsed = {}\n".format(datetime.now()-start))
		file_log.flush()
		file_log.close()
		
		input("hit return to exit !")
		
	elif args.mode == 'generate_db':
		print("GENERATE DB MODE !")
		db.print_config_db()
		input("hit return to start generate db !")
		db.generate()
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

		# One pybullet simulation per env. pybullet uses a global client per process,
		# so with several envs each one must run in its own process (SubprocVecEnv).
		env_fns = [make_train_env(json_decoder, args.gui, env_rank, n_steps) for env_rank in range(crossq_n_envs)]
		if crossq_n_envs == 1:
			vec_env = DummyVecEnv(env_fns)
		else:
			vec_env = SubprocVecEnv(env_fns, start_method="spawn")

		if crossq_load:
			model = load_crossq(model_path, vec_env=vec_env, crossq_config=crossq_config, n_envs=crossq_n_envs)
		else:
			model = make_crossq(vec_env, crossq_config, crossq_n_envs, seed=env_random_seed)

		# writes mean/min/max_rewards.txt, saves every log_interval episodes, stops after n_episodes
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
		file_log.close()
	
	elif args.mode == 'test_real':
		print("TEST REAL MODE !")

		model = load_crossq(model_path)

		file_log.write("mode test real !\n")

		# Display in rviz a time count
		for cpt_timer in range(10):
			env.env.publish_deformation_status_text("{}".format(cpt_timer))
			time.sleep(1)
			
		env.env.publish_deformation_status_text("")

		n_steps = json_decoder.config_data["env_test"]["n_steps"]

		parameters_array = np.empty([18])
		goal_array = np.empty([4,3])

		db_real = open(json_decoder.config_dir_name + "db_selected_save.txt", "r")

		line = db_real.readline()

		nb_line_parameters = 1
		num_episode = 1
		
		while line:
			line_split_parameters = line.split()
			nb_line_parameters+=1

			env.env.debug_gui.draw_text("nb_line_parameters", a_text=str(nb_line_parameters), a_pos=[1,1,1], a_size=1.0)

			for param in range(len(line_split_parameters)):
				parameters_array[param] = float(line_split_parameters[param])

			# set new env frite parameters
			env.env.set_env_with_frite_parameters(parameters_array)

			line = db_real.readline()
			line_meshes = line.split()

			for id_g in range(4):
				for id_pos in range(3):
					goal_array[id_g][id_pos] = line_meshes[id_g*3+id_pos]

			# set new env goal
			env.env.set_goal(goal_array)
				
			print("EPISODE INFOS :")
			print("num_episode = {}".format(num_episode))
			print("goal = {}, frite parameters = {}".format(goal_array, parameters_array))
			print("n_steps = {}".format(n_steps))

			print("Move robot to home position with initial orientation !")

			# Need to do env.reset_ros() but WITHOUT SAMPLE A NEW GOAL
			# SO : 
			# 1-> MOVE TO HOME POSITION WITH GOOD ORIENTATION
			# 2-> GET FIRST OBSERVATION

			# move robot to home position and set initial orientation
			env.env.update_gripper_orientation_ros()

			# get the first observation
			state = env.env.get_obs_ros()

			# calculate initial error
			nb_mesh_to_follow = len(env.env.position_mesh_to_follow)

			max_d = 0
			initial_error = 0

			for i in range(nb_mesh_to_follow):
				current_pos_mesh = state[(env.env.pos_of_mesh_in_obs+(i*3)):(env.env.pos_of_mesh_in_obs+(i*3)+3)]
				goal_pos_id_frite = env.env.goal[i]
				d =  np.linalg.norm(current_pos_mesh - goal_pos_id_frite, axis=-1)
					
				if (d > max_d):
					max_d = d
						
			max_d = np.float32(max_d)

			initial_error = -max_d

			print("episode={}, initial error={}".format(num_episode,initial_error))
			file_log.write("episode={}, initial error={}\n".format(num_episode,initial_error))
			file_log.flush()

			# EXECUTE RL

			start=datetime.now()
			
			file_log.write("Execute RL !\n")
			file_log.flush()

			print("Execute RL !")

			current_distance_error = 0

			for step in range(n_steps):
				action = predict(model, state)

				print("action={}".format(action))
				file_log.write("action = {}\n".format(action))
				file_log.flush()

				new_state, reward, done, info = env.step_ros(action)
				current_distance_error = info['distance_error']

				print("step={}, distance_error={}\n".format(step,info['distance_error']))
				file_log.write("step={}, distance_error={}\n".format(step,info['distance_error']))
				file_log.flush()

				state = new_state
			   
				if done:
					# Show text 'DONE' on RVIZ
					env.env.publish_deformation_status_text("DONE")
					print("DONE episode={}, step={}  !".format(num_episode,step))
					file_log.write("DONE episode={}, step={}  !\n".format(num_episode,step))
					file_log.flush()

					time.sleep(2.0)
					env.env.publish_deformation_status_text("")
					break
			
			if not done:
				print("FAILED episode={} !".format(num_episode))
				file_log.write("FAILED episode={} !\n".format(num_episode))
				file_log.flush()

				# Show text 'FAILED' on RVIZ
				env.env.publish_deformation_status_text("FAILED")
				time.sleep(2.0)
				env.env.publish_deformation_status_text("")
							
			file_log.write("time elapsed = {}\n".format(datetime.now()-start))
			file_log.flush()
					
			# read a new episode
			line = db_real.readline()
			num_episode+=1
				
		db_real.close()
		file_log.flush()
		file_log.close()

		input("hit return to exit !")
				
	else:
		raise NameError("mode wrong!!!")
   
        
if __name__ == '__main__':
	main()


