"""
Offline check: can the UR5e reach the edges of each family's position box while it
keeps the family's tilt, and does the tube settle there?

Why: during Agent_p training some envs hit the 60 s cap of wait_until_frite_deform_ended
on many steps (the tube never stops moving). The 32 envs step together, so one slow env
holds all of them. A first run of this script showed that the slow points are the far,
high corners of the wide boxes, where the UR5e is almost fully stretched (0.79 to 0.84 m
from the shoulder for 0.85 m of reach). The boxes come unchanged from the Panda configs.

Two modes. Both start every point like a training episode: reset the scene, apply the family
(tilt, goal and position boxes), tilt the gripper (same function and safety check as training),
then move toward the point in training-sized steps (max_vel * dt per axis, orientation kept,
same IK and same go_to_cartesian_bullet as training). For every point it records refused moves,
IK error, orientation drift and the tube settle times.

  --mode corners (default): the corners of each family's box (--grid 2), or a 3x3x3 grid
      (--grid 3). Points are moved --margin (1 cm) inside the box: a point exactly on the
      edge is refused by the box check because the IK lands about 1 mm outside.

  --mode search: for each long side of each box (lateral extent over --min_side), try the
      side at its original extent, then 0.45, 0.40, 0.35, 0.30 m. At each extent, test the
      two top corners of that side (front and back, where the arm is most stretched).
      An extent passes if both corners are reached with no ik / joint-limit refusal and
      every wait stays under --ok_wait seconds. The widest passing extent is the proposal.

  --mode probe: move to one point (--family, --target), then watch for --probe_time seconds:
      gripper and tube motion, joint speeds, what the tube touches (contacts and nodes within
      1 cm of each robot link), with snapshots every 10 s (rendered without a screen) in
      --images (default ./probe_f<family>_<robot>/). To see why the tube does not settle.

  --x_rot / --y_rot (any mode): replace the tilt of the tested families, to try another tilt
      (for example --families 2 6 --x_rot -0.35). The box is kept.

Works on the UR5e code and on the Panda code before the switch (commit ef6f5c6), to compare both robots.

Nothing is trained and no config or database is changed. The env writes its log to
log_env_rank99.txt in the config folder (rank 99, so the training's rank logs are untouched).

Run from DDPG_GPU_MPI (1 CPU core):
  python check_family_reach.py                      # corners, about 30 min
  python check_family_reach.py --mode search        # proposal per family, about 1 to 2 h
  python check_family_reach.py --mode search --families 2 5 6
  python check_family_reach.py --mode search --families 2 6 --x_rot -0.35
  python check_family_reach.py --mode probe --family 2 --target 0.414 -0.29 0.511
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
import pybullet as p

import gym_panda_frite
from database_frite import Database_Frite
from gym_panda_frite.envs.environment import Environment
from json_decoder import JsonDecoder

parser = argparse.ArgumentParser()
parser.add_argument('--config_file', default='./trains_tests/simulation/train/Agent_p/reward_max/config.json', type=str)
parser.add_argument('--mode', default='corners', choices=['corners', 'search', 'probe'])
parser.add_argument('--families', nargs='*', type=int, default=None, help='family numbers to test (1..8, order of db.txt); default all')
parser.add_argument('--grid', default=2, type=int, help='corners mode: points per axis, 2 = the 8 corners, 3 = 27 points')
parser.add_argument('--margin', default=0.01, type=float, help='m: points are moved this far inside the box')
parser.add_argument('--extents', nargs='*', type=float, default=[0.45, 0.40, 0.35, 0.30], help='search mode: lateral extents to try after the original one (m)')
parser.add_argument('--min_side', default=0.30, type=float, help='search mode: sides at or under this lateral extent are not searched (m)')
parser.add_argument('--ok_wait', default=15.0, type=float, help='search mode: an extent passes if every wait is under this (s)')
parser.add_argument('--max_steps', default=40, type=int, help='max moves toward one point')
parser.add_argument('--x_rot', default=None, type=float, help='replace the x tilt of the tested families (rad)')
parser.add_argument('--y_rot', default=None, type=float, help='replace the y tilt of the tested families (rad)')
parser.add_argument('--family', default=2, type=int, help='probe mode: family number')
parser.add_argument('--target', nargs=3, type=float, default=None, help='probe mode: world point x y z (default: back top corner of the -y side, 1 cm inside)')
parser.add_argument('--probe_time', default=60.0, type=float, help='probe mode: seconds to watch after arriving')
parser.add_argument('--images', default=None, type=str, help='probe mode: folder for the snapshots')
parser.add_argument('--out', default=None, type=str, help='csv file (default ./family_reach_<mode>.csv)')
args = parser.parse_args()

RANK = 99
REACHED = 0.005       # m: point reached
CAP = 59.0            # s: wait considered at the 60 s cap
SHOULDER_Z = 0.1625   # m: UR5e shoulder height above the base (base at the world origin)
X, Y, Z = 0, 1, 2
# db header: 12..16 = pos box x_up, x_down, y_up, y_down, z_down (relative to the start pose)
I_Y_UP, I_Y_DOWN = 14, 15


def read_families(db_path):
	"""Family header lines of a db.txt (18 values: E NU time_step factor x_rot y_rot z_rot goal box (5) pos box (5) nb_goals)."""
	families = []
	with open(db_path) as f:
		for line in f:
			v = line.split()
			if len(v) > 9:
				fam = [float(x) for x in v]
				if args.x_rot is not None:
					fam[4] = args.x_rot
				if args.y_rot is not None:
					fam[5] = args.y_rot
				families.append(fam)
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
	# UR5e code returns True / False; the Panda code (before the UR5e switch) has no check and returns None
	tilt_ok = env.go_to_gripper_orientation_bullet() is not False
	return tilt_ok, time.time() - t0


def forward_K(env, q):
	# UR5e: PandaArm.forward_K; Panda code (commit ef6f5c6, before the UR5e switch): the env's IK_DH
	if hasattr(env.panda_arm, 'forward_K'):
		return env.panda_arm.forward_K(q)
	return env._ik_dh.forward_K(q)


def move_step(env, target):
	"""One training-sized move toward target, as set_action_bullet does (3D action, orientation kept)."""
	cur_pos, cur_orien = env.panda_arm.ee_pose(to_euler=False)
	step = env.max_vel * env.dt
	action = np.clip((target - cur_pos) / step, -1.0, 1.0)
	new_pos = np.clip(cur_pos + action * step, env.pos_space.low, env.pos_space.high)

	# same checks as go_to_cartesian_bullet, to know whether it will move
	pos_t = env.truncate_array(new_pos, 3)
	q, _, _, inside_limits = env.panda_arm.calculateInverseKinematics(pos_t, cur_orien)
	pos_fk = forward_K(env, q)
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


def run_point(env, fam, k, target):
	"""Start an episode of family k and move toward target. Returns one result row."""
	tilt_ok, _ = apply_family(env, fam)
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
	return dict(
		family=k, x_rot=fam[4], y_rot=fam[5], tilt_ok=tilt_ok,
		target_x=round(target[X], 3), target_y=round(target[Y], 3), target_z=round(target[Z], 3),
		from_shoulder_m=round(math.hypot(math.hypot(target[X], target[Y]), target[Z] - SHOULDER_Z), 3),
		steps=len(statuses), final_dist_cm=round(100 * float(np.linalg.norm(target - cur)), 1),
		reached=bool(np.linalg.norm(target - cur) < REACHED),
		refused=sum(s != 'ok' for s in statuses),
		refused_kinds=" ".join(sorted(set(s for s in statuses if s != 'ok'))),
		max_ik_err_cm=round(100 * max(ik_errs, default=0.0), 2),
		max_drift_deg=round(drift, 1),
		max_wait_s=round(max(waits, default=0.0), 1),
		mean_wait_s=round(float(np.mean(waits)) if waits else 0.0, 1),
		waits_at_cap=sum(w >= CAP for w in waits),
	)


def print_row(row, prefix=""):
	print("  {}target [{:.3f} {:+.3f} {:.3f}] ({:.2f} m from shoulder)  reached={} steps={:2d} final_dist={:5.1f} cm  refused={:2d} {:10s} max_ik_err={:5.2f} cm  drift={:4.1f} deg  wait max={:4.1f} s mean={:4.1f} s  at_cap={}".format(
		prefix, row['target_x'], row['target_y'], row['target_z'], row['from_shoulder_m'], 'yes' if row['reached'] else 'NO ',
		row['steps'], row['final_dist_cm'], row['refused'], row['refused_kinds'], row['max_ik_err_cm'],
		row['max_drift_deg'], row['max_wait_s'], row['mean_wait_s'], row['waits_at_cap']), flush=True)


def inner_box(env):
	m = args.margin
	return np.array(env.pos_space.low, dtype=float) + m, np.array(env.pos_space.high, dtype=float) - m


def mode_corners(env, families, selected):
	rows = []
	for k in selected:
		fam = families[k - 1]
		apply_family(env, fam)
		low, high = inner_box(env)
		print("\n=== family {}: tilt x_rot={:+.2f} y_rot={:+.2f}  pos box low={} high={}".format(
			k, fam[4], fam[5], env.pos_space.low, env.pos_space.high), flush=True)
		axes = [np.linspace(low[i], high[i], args.grid) for i in range(3)]
		for pt in product(*axes):
			row = run_point(env, fam, k, np.array(pt))
			rows.append(row)
			print_row(row)

	print("\n=== SUMMARY per family (corners {:.0f} cm inside the box)".format(100 * args.margin))
	print("family  tilt (x,y)     tilt  points  not_reached  ik/limits  with_cap_wait  max_wait_s  mean_wait_s  max_drift_deg")
	for k in selected:
		r = [row for row in rows if row['family'] == k]
		print("{:6d}  ({:+.2f},{:+.2f})  {:5s}  {:6d}  {:11d}  {:9d}  {:13d}  {:10.1f}  {:11.1f}  {:13.1f}".format(
			k, r[0]['x_rot'], r[0]['y_rot'], "ok" if all(x['tilt_ok'] for x in r) else "REF",
			len(r), sum(not x['reached'] for x in r),
			sum(('ik' in x['refused_kinds'].split()) or ('limits' in x['refused_kinds'].split()) for x in r),
			sum(x['waits_at_cap'] > 0 for x in r), max(x['max_wait_s'] for x in r),
			float(np.mean([x['mean_wait_s'] for x in r])), max(x['max_drift_deg'] for x in r)))
	return rows


def point_passes(row):
	kinds = row['refused_kinds'].split()
	return row['reached'] and 'ik' not in kinds and 'limits' not in kinds and row['max_wait_s'] < args.ok_wait


def mode_search(env, families, selected):
	rows, proposals = [], []
	for k in selected:
		fam = families[k - 1]
		apply_family(env, fam)
		low, high = inner_box(env)
		start_y = float(env.pos_space.low[Y]) + fam[I_Y_DOWN]   # box low y = start y - y_down
		z_top = high[Z]
		print("\n=== family {}: tilt x_rot={:+.2f} y_rot={:+.2f}  lateral box {:+.2f} .. {:+.2f} m (from start)".format(
			k, fam[4], fam[5], -fam[I_Y_DOWN], fam[I_Y_UP]), flush=True)

		for side, idx, name in ((+1, I_Y_UP, '+y'), (-1, I_Y_DOWN, '-y')):
			original = fam[idx]
			if original <= args.min_side + 1e-9:
				print("  side {}: {:.2f} m, not searched (at or under {:.2f} m)".format(name, original, args.min_side))
				proposals.append((k, fam[4], fam[5], name, original, original, 'not searched'))
				continue
			best = None
			for extent in [original] + [e for e in args.extents if e < original - 1e-9]:
				y = start_y + side * (extent - args.margin)
				results = []
				for x in (high[X], low[X]):      # front and back top corners of that side
					row = run_point(env, fam, k, np.array([x, y, z_top]))
					row.update(side=name, extent_m=extent)
					rows.append(row)
					results.append(row)
					print_row(row, prefix="side {} extent {:.2f} m: ".format(name, extent))
				ok = all(point_passes(r) for r in results)
				print("  -> side {} extent {:.2f} m: {}".format(name, extent, "PASS" if ok else "fail"), flush=True)
				if ok:
					best = extent
					break
			proposals.append((k, fam[4], fam[5], name, original, best, 'ok' if best is not None else 'none passed'))

	print("\n=== PROPOSAL: widest lateral extent per side whose top corners are reached and settle under {:.0f} s".format(args.ok_wait))
	print("family  tilt (x,y)      side  original_m  proposed_m")
	for k, xr, yr, name, original, best, note in proposals:
		print("{:6d}  ({:+.2f},{:+.2f})  {:4s}  {:10.2f}  {:>10s}".format(
			k, xr, yr, name, original, "{:.2f}".format(best) if best is not None else note))
	return rows


# ---------------------------------------------------------------------------------- probe mode

def robot_name(env):
	return 'ur5e' if hasattr(env.panda_arm, 'forward_K') else 'panda'


def link_names(body):
	names = {-1: p.getBodyInfo(body)[0].decode()}
	for i in range(p.getNumJoints(body)):
		names[i] = p.getJointInfo(body, i)[12].decode()
	return names


def save_png(path, width, height, rgba):
	img = np.reshape(np.asarray(rgba, dtype=np.uint8), (height, width, 4))[:, :, :3]
	try:
		from PIL import Image
		Image.fromarray(img).save(path)
		return path
	except ImportError:
		pass
	try:
		import matplotlib
		matplotlib.use('Agg')
		import matplotlib.pyplot as plt
		plt.imsave(path, img)
		return path
	except ImportError:
		ppm = path[:-4] + '.ppm'
		with open(ppm, 'wb') as f:
			f.write(b'P6 %d %d 255\n' % (width, height))
			f.write(img.tobytes())
		return ppm


VIEWS = [('front', 0, -15), ('side', 90, -15), ('top', 0, -89)]   # name, yaw, pitch (deg)


def snapshot(folder, tag, center):
	w, h = 640, 480
	proj = p.computeProjectionMatrixFOV(fov=60, aspect=w / h, nearVal=0.05, farVal=5.0)
	saved = []
	for name, yaw, pitch in VIEWS:
		view = p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=list(center), distance=1.4,
			yaw=yaw, pitch=pitch, roll=0, upAxisIndex=2)
		_, _, rgba, _, _ = p.getCameraImage(w, h, view, proj, renderer=p.ER_TINY_RENDERER)
		saved.append(save_png(os.path.join(folder, '{}_{}.png'.format(tag, name)), w, h, rgba))
	return saved


def tube_nodes(env):
	return np.asarray(p.getMeshData(env.frite_id, -1, flags=p.MESH_DATA_SIMULATION_MESH)[1], dtype=float)


def near_links(env, nodes, names, margin=0.01):
	"""Robot links with tube nodes within margin of their bounding box: {link name: node count}."""
	out = {}
	for link, name in names.items():
		lo, hi = p.getAABB(env.panda_id, link)
		lo, hi = np.asarray(lo) - margin, np.asarray(hi) + margin
		n = int(np.sum(np.all((nodes >= lo) & (nodes <= hi), axis=1)))
		if n:
			out[name] = n
	return out


def contacts(env, names):
	"""Contact points of the tube with other bodies (PyBullet may report none for soft bodies)."""
	out = {}
	bodies = {env.panda_id: 'robot', env.cube_id: 'cube', env.plane_id: 'floor', env.frite_id: 'tube'}
	for c in p.getContactPoints(bodyA=env.frite_id):
		b, link = c[2], c[4]
		key = bodies.get(b, 'body{}'.format(b)) + ('/' + names.get(link, str(link)) if b == env.panda_id else '')
		out[key] = out.get(key, 0) + 1
	return out


def mode_probe(env, families):
	k = args.family
	fam = families[k - 1]
	apply_family(env, fam)
	low, high = inner_box(env)
	if args.target is not None:
		target = np.array(args.target, dtype=float)
	else:   # back top corner of the -y side, 1 cm inside
		target = np.array([low[X], low[Y], high[Z]])
	robot = robot_name(env)
	folder = args.images or './probe_f{}_{}'.format(k, robot)
	os.makedirs(folder, exist_ok=True)
	print("\n=== probe: {} family {} tilt ({:+.2f},{:+.2f}) target [{:.3f} {:+.3f} {:.3f}]".format(
		robot, k, fam[4], fam[5], target[X], target[Y], target[Z]), flush=True)

	row = run_point(env, fam, k, target)
	print_row(row, prefix="arrival: ")
	names = link_names(env.panda_id)
	movable = [i for i in range(p.getNumJoints(env.panda_id)) if p.getJointInfo(env.panda_id, i)[2] != p.JOINT_FIXED]
	center = np.asarray(env.panda_arm.ee_pose(to_euler=False)[0]) - np.array([0.0, 0.0, 0.35])

	rows, t0 = [], time.time()
	nodes_prev = tube_nodes(env)
	ee_first, _ = env.panda_arm.ee_pose(to_euler=False)
	images = snapshot(folder, 't000', center)
	next_img = 10.0
	print("   t(s)  tube_move_mm  tracked_move_mm  gripper_move_mm  gripper_from_arrival_mm  max_joint_speed  near_links / contacts", flush=True)
	ee_prev = ee_first
	while time.time() - t0 < args.probe_time:
		time.sleep(0.5)
		t = time.time() - t0
		nodes = tube_nodes(env)
		ee, _ = env.panda_arm.ee_pose(to_euler=False)
		tracked = [i[0] for i in env.id_frite_to_follow]
		speeds = [abs(p.getJointState(env.panda_id, i)[1]) for i in movable]
		r = dict(t_s=round(t, 1),
			tube_move_mm=round(1000 * float(np.max(np.linalg.norm(nodes - nodes_prev, axis=1))), 3),
			tracked_move_mm=round(1000 * float(np.max(np.linalg.norm(nodes[tracked] - nodes_prev[tracked], axis=1))), 3),
			gripper_move_mm=round(1000 * float(np.linalg.norm(np.asarray(ee) - np.asarray(ee_prev))), 3),
			gripper_from_arrival_mm=round(1000 * float(np.linalg.norm(np.asarray(ee) - np.asarray(ee_first))), 3),
			max_joint_speed=round(max(speeds), 4),
			near_links=" ".join("{}:{}".format(a, b) for a, b in sorted(near_links(env, nodes, names).items())),
			contacts=" ".join("{}:{}".format(a, b) for a, b in sorted(contacts(env, names).items())))
		rows.append(r)
		nodes_prev, ee_prev = nodes, ee
		if len(rows) % 4 == 1:
			print("  {:5.1f}  {:12.3f}  {:15.3f}  {:15.3f}  {:23.3f}  {:15.4f}  {} / {}".format(
				r['t_s'], r['tube_move_mm'], r['tracked_move_mm'], r['gripper_move_mm'], r['gripper_from_arrival_mm'],
				r['max_joint_speed'], r['near_links'] or '-', r['contacts'] or '-'), flush=True)
		if t >= next_img:
			images += snapshot(folder, 't{:03d}'.format(int(round(t))), center)
			next_img += 10.0

	moves = [r['tracked_move_mm'] for r in rows]
	print("\n=== probe summary ({} s): tracked nodes move per 0.5 s: first {:.3f} mm, last {:.3f} mm, max {:.3f} mm; "
		"gripper drift since arrival {:.3f} mm; max joint speed {:.4f}".format(
		args.probe_time, moves[0], moves[-1], max(moves), rows[-1]['gripper_from_arrival_mm'], max(r['max_joint_speed'] for r in rows)))
	touched = sorted(set(x.split(':')[0] for r in rows for x in r['near_links'].split()))
	print("robot links within 1 cm of the tube at some point: {}".format(", ".join(touched) or "none"))
	print("snapshots ({}): {}".format(len(images), os.path.abspath(folder)))
	return rows


def main():
	json_decoder = JsonDecoder(args.config_file)
	families = read_families(json_decoder.config_dir_name + json_decoder.config_data["database"]["name"])
	selected = args.families or list(range(1, len(families) + 1))
	out = args.out or './family_reach_{}.csv'.format(args.mode)

	env_pybullet = Environment(json_decoder=json_decoder, gui=False)
	env_pybullet.startThread()
	db = Database_Frite(json_decoder=json_decoder)
	env = gym.make(json_decoder.config_data["env"]["name"], database=db, json_decoder=json_decoder,
				   env_pybullet=env_pybullet, gui=False, env_rank=RANK).unwrapped

	print("{} families in db, testing {}, mode {}, margin {:.0f} cm, step = {:.3f} m".format(
		len(families), selected, args.mode, 100 * args.margin, env.max_vel * env.dt), flush=True)

	start = datetime.now()
	if args.mode == 'corners':
		rows = mode_corners(env, families, selected)
	elif args.mode == 'search':
		rows = mode_search(env, families, selected)
	else:
		rows = mode_probe(env, families)

	with open(out, 'w', newline='') as f:
		w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		w.writeheader()
		w.writerows(rows)
	print("\nper-point results: {}   time: {}".format(os.path.abspath(out), datetime.now() - start))


if __name__ == "__main__":
	main()
