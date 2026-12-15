"""
Offline check: can the UR5e reach the edges of each family's position box while it
keeps the family's tilt, and does the tube settle there?

Why: during Agent_p training some envs hit the 60 s cap of wait_until_frite_deform_ended
on many steps (the tube never stops moving). The 32 envs step together, so one slow env
holds all of them. The slow envs seemed to share wide position boxes, near the UR5e's reach.

What it does, for each family of the config's db.txt (the 8 tilt families):
  1. reset the simulation and apply the family (tilt, goal and position boxes), as at the
     start of a training episode;
  2. tilt the gripper (same function and same safety check as training);
  3. for each corner of the family's position box, starting again from step 1, move the
     gripper toward the corner in training-sized steps (max_vel * dt per axis, orientation
     kept, same IK and same go_to_cartesian_bullet as training), and record for every step
     the IK error, refused moves, the gripper's orientation drift and the tube settle time.

Nothing is trained and no config or database is changed. The env writes its log to
log_env_rank99.txt in the config folder (rank 99, so the training's rank logs are untouched).

Run from DDPG_GPU_MPI (1 CPU core, about 5 min per family with --grid 2):
  python check_family_reach.py
  python check_family_reach.py --families 1 2 --grid 3
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import csv
import math
import time
from datetime import datetime
from itertools import product

import gym
import numpy as np

import gym_panda_frite
from database_frite import Database_Frite
from gym_panda_frite.envs.environment import Environment
from json_decoder import JsonDecoder

parser = argparse.ArgumentParser()
parser.add_argument('--config_file', default='./trains_tests/simulation/train/Agent_p/reward_max/config.json', type=str)
parser.add_argument('--families', nargs='*', type=int, default=None, help='family numbers to test (1..8, order of db.txt); default all')
parser.add_argument('--grid', default=2, type=int, help='points per axis of the position box: 2 = the 8 corners, 3 = 27 points')
parser.add_argument('--max_steps', default=40, type=int, help='max moves toward one point')
parser.add_argument('--out', default='./family_reach_check.csv', type=str)
args = parser.parse_args()

RANK = 99
REACHED = 0.005       # m: point reached
CAP = 59.0            # s: wait considered at the 60 s cap


def read_families(db_path):
	"""Family header lines of a db.txt (18 values: E NU time_step factor x_rot y_rot z_rot goal box (5) pos box (5) nb_goals)."""
	families = []
	with open(db_path) as f:
		for line in f:
			v = line.split()
			if len(v) > 9:
				families.append([float(x) for x in v])
	return families


def quat_angle_deg(q0, q1):
	dot = abs(float(np.dot(q0, q1)))
	return math.degrees(2.0 * math.acos(min(1.0, dot)))


def apply_family(env, fam):
	# same order as a training episode: reset the scene at the start pose, then apply the family
	# (set once before the reset for E / NU / time step, once after it for the boxes at the start pose)
	env.set_env_with_frite_parameters(fam)
	env.reset_env_bullet()
	env.set_env_with_frite_parameters(fam)
	t0 = time.time()
	tilt_ok = env.go_to_gripper_orientation_bullet()
	return tilt_ok, time.time() - t0


def move_step(env, target):
	"""One training-sized move toward target, as set_action_bullet does (3D action, orientation kept)."""
	cur_pos, cur_orien = env.panda_arm.ee_pose(to_euler=False)
	step = env.max_vel * env.dt
	action = np.clip((target - cur_pos) / step, -1.0, 1.0)
	new_pos = np.clip(cur_pos + action * step, env.pos_space.low, env.pos_space.high)

	# same checks as go_to_cartesian_bullet, to know whether it will move
	pos_t = env.truncate_array(new_pos, 3)
	q, _, _, inside_limits = env.panda_arm.calculateInverseKinematics(pos_t, cur_orien)
	pos_fk = env.panda_arm.forward_K(q)
	ik_err = float(np.linalg.norm(pos_t - pos_fk))
	if not inside_limits:
		status = 'limits'
	elif not env.is_inside_pos_space(pos_fk):
		status = 'box'
	elif ik_err > 0.01:
		status = 'ik'
	else:
		status = 'ok'

	env.go_to_cartesian_bullet(new_pos, cur_orien)
	_, elapsed = env.wait_until_frite_deform_ended()
	return status, ik_err, elapsed.total_seconds()


def box_points(env, n):
	low, high = np.array(env.pos_space.low, dtype=float), np.array(env.pos_space.high, dtype=float)
	axes = [np.linspace(low[i], high[i], n) for i in range(3)]
	return [np.array(pt) for pt in product(*axes)]


def main():
	json_decoder = JsonDecoder(args.config_file)
	families = read_families(json_decoder.config_dir_name + json_decoder.config_data["database"]["name"])
	selected = args.families or list(range(1, len(families) + 1))

	env_pybullet = Environment(json_decoder=json_decoder, gui=False)
	env_pybullet.startThread()
	db = Database_Frite(json_decoder=json_decoder)
	env = gym.make(json_decoder.config_data["env"]["name"], database=db, json_decoder=json_decoder,
				   env_pybullet=env_pybullet, gui=False, env_rank=RANK).unwrapped

	print("{} families in db, testing {}, grid {} ({} points each), step = {:.3f} m".format(
		len(families), selected, args.grid, args.grid ** 3, env.max_vel * env.dt))

	rows = []
	start = datetime.now()
	for k in selected:
		fam = families[k - 1]
		x_rot, y_rot = fam[4], fam[5]
		tilt_ok, tilt_time = apply_family(env, fam)
		print("\n=== family {}: tilt x_rot={:+.2f} y_rot={:+.2f}  tilt {} ({:.1f} s)  pos box low={} high={}".format(
			k, x_rot, y_rot, "OK" if tilt_ok else "REFUSED", tilt_time, env.pos_space.low, env.pos_space.high))

		for i, target in enumerate(box_points(env, args.grid)):
			if i > 0:
				tilt_ok, tilt_time = apply_family(env, fam)
			_, q0 = env.panda_arm.ee_pose(to_euler=False)

			statuses, ik_errs, waits, drift = [], [], [], 0.0
			for _ in range(args.max_steps):
				cur, _ = env.panda_arm.ee_pose(to_euler=False)
				if np.linalg.norm(target - cur) < REACHED:
					break
				status, ik_err, wait = move_step(env, target)
				statuses.append(status)
				ik_errs.append(ik_err)
				waits.append(wait)
				_, q = env.panda_arm.ee_pose(to_euler=False)
				drift = max(drift, quat_angle_deg(q0, q))
				if len(statuses) >= 3 and all(s != 'ok' for s in statuses[-3:]):
					break   # stuck: 3 refused moves in a row

			cur, _ = env.panda_arm.ee_pose(to_euler=False)
			row = dict(
				family=k, x_rot=x_rot, y_rot=y_rot, tilt_ok=tilt_ok,
				target_x=round(target[0], 3), target_y=round(target[1], 3), target_z=round(target[2], 3),
				steps=len(statuses), final_dist_cm=round(100 * float(np.linalg.norm(target - cur)), 1),
				refused=sum(s != 'ok' for s in statuses),
				refused_kinds=" ".join(sorted(set(s for s in statuses if s != 'ok'))),
				max_ik_err_cm=round(100 * max(ik_errs, default=0.0), 2),
				max_drift_deg=round(drift, 1),
				max_wait_s=round(max(waits, default=0.0), 1),
				mean_wait_s=round(float(np.mean(waits)) if waits else 0.0, 1),
				waits_at_cap=sum(w >= CAP for w in waits),
			)
			rows.append(row)
			print("  target [{:.3f} {:+.3f} {:.3f}]  steps={:2d} final_dist={:5.1f} cm  refused={:2d} {:12s} max_ik_err={:5.2f} cm  drift={:4.1f} deg  wait max={:4.1f} s mean={:4.1f} s  at_cap={}".format(
				target[0], target[1], target[2], row['steps'], row['final_dist_cm'], row['refused'], row['refused_kinds'],
				row['max_ik_err_cm'], row['max_drift_deg'], row['max_wait_s'], row['mean_wait_s'], row['waits_at_cap']))

	with open(args.out, 'w', newline='') as f:
		w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		w.writeheader()
		w.writerows(rows)

	print("\n=== SUMMARY per family (points = box corners/grid points)")
	print("family  tilt (x,y)     tilt  points  not_reached  with_refused  with_cap_wait  max_wait_s  mean_wait_s  max_drift_deg")
	for k in selected:
		r = [row for row in rows if row['family'] == k]
		print("{:6d}  ({:+.2f},{:+.2f})  {:5s}  {:6d}  {:11d}  {:12d}  {:13d}  {:10.1f}  {:11.1f}  {:13.1f}".format(
			k, r[0]['x_rot'], r[0]['y_rot'], "ok" if all(x['tilt_ok'] for x in r) else "REF",
			len(r), sum(x['final_dist_cm'] >= 100 * REACHED for x in r), sum(x['refused'] > 0 for x in r),
			sum(x['waits_at_cap'] > 0 for x in r), max(x['max_wait_s'] for x in r),
			float(np.mean([x['mean_wait_s'] for x in r])), max(x['max_drift_deg'] for x in r)))
	print("\nper-point results: {}   time: {}".format(os.path.abspath(args.out), datetime.now() - start))


if __name__ == "__main__":
	main()
