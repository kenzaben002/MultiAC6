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

  --mode diagnose: same family and point as probe, run several times with one change each time,
      to find what makes the tube settle: baseline; fingers free (no motor); fingers held open
      (position motor, force 130 = URDF effort); fingers locked (force 2000); no collision between
      the tube and the Hand-E; arm motors 10x stronger; smaller x tilts (--diag_tilts). For each:
      training waits, tube movement after --watch s, fastest joint (name), finger travel, contacts.

  --gui (any mode): open the PyBullet window (in the VNC desktop, or with DISPLAY set). With
      --mode probe the camera looks at the gripper, and --variant picks one diagnose change, to see
      the problem (baseline) and the fix (no_hand_collision) at the same point.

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
  python check_family_reach.py --mode diagnose --family 2 --target 0.414 -0.29 0.511   # about 10 min
  python check_family_reach.py --mode probe --family 2 --target 0.414 -0.29 0.511 --gui
  python check_family_reach.py --mode probe --family 2 --target 0.414 -0.29 0.511 --gui --variant no_hand_collision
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

try:
	import gym_ur5e_frite
	from gym_ur5e_frite.envs.environment import Environment
except ImportError:   # Panda code (commit ef6f5c6, before the rename to gym_ur5e_frite)
	import gym_panda_frite
	from gym_panda_frite.envs.environment import Environment
from database_frite import Database_Frite
from json_decoder import JsonDecoder

parser = argparse.ArgumentParser()
parser.add_argument('--config_file', default='./trains_tests/simulation/train/Agent_p/reward_max/config.json', type=str)
parser.add_argument('--mode', default='corners', choices=['corners', 'search', 'probe', 'diagnose'])
parser.add_argument('--families', nargs='*', type=int, default=None, help='family numbers to test (1..8, order of db.txt); default all')
parser.add_argument('--grid', default=2, type=int, help='corners mode: points per axis, 2 = the 8 corners, 3 = 27 points')
parser.add_argument('--margin', default=0.01, type=float, help='m: points are moved this far inside the box')
parser.add_argument('--extents', nargs='*', type=float, default=[0.45, 0.40, 0.35, 0.30], help='search mode: lateral extents to try after the original one (m)')
parser.add_argument('--min_side', default=0.30, type=float, help='search mode: sides at or under this lateral extent are not searched (m)')
parser.add_argument('--ok_wait', default=15.0, type=float, help='search mode: an extent passes if every wait is under this (s)')
parser.add_argument('--max_steps', default=40, type=int, help='max moves toward one point')
parser.add_argument('--x_rot', default=None, type=float, help='replace the x tilt of the tested families (rad)')
parser.add_argument('--y_rot', default=None, type=float, help='replace the y tilt of the tested families (rad)')
parser.add_argument('--family', default=2, type=int, help='probe and diagnose modes: family number')
parser.add_argument('--target', nargs=3, type=float, default=None, help='probe and diagnose modes: world point x y z (default: back top corner of the -y side, 1 cm inside)')
parser.add_argument('--probe_time', default=60.0, type=float, help='probe mode: seconds to watch after arriving')
parser.add_argument('--images', default=None, type=str, help='probe mode: folder for the snapshots')
parser.add_argument('--gui', action='store_true', help='open the PyBullet window (run it in the VNC desktop, or set DISPLAY); probe mode points the camera at the gripper')
parser.add_argument('--variant', default='baseline', choices=['baseline', 'fingers_free', 'fingers_held', 'fingers_locked', 'no_hand_collision', 'strong_arm'],
	help='probe mode: one change in the scene, as in diagnose mode (no_hand_collision = the tube does not collide with the Hand-E)')
parser.add_argument('--watch', default=20.0, type=float, help='diagnose mode: seconds to watch after arrival, per variant')
parser.add_argument('--diag_tilts', nargs='*', type=float, default=[-0.45, -0.40, -0.35], help='diagnose mode: x tilts to try (rad)')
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


def arm(env):
	# ur5e_arm since the rename after the robot; panda_arm in the Panda code (commit ef6f5c6) and before the rename
	return env.ur5e_arm if hasattr(env, 'ur5e_arm') else env.panda_arm


def robot_id(env):
	return env.ur5e_id if hasattr(env, 'ur5e_id') else env.panda_id


def forward_K(env, q):
	# UR5e: UR5eArm.forward_K; Panda code (commit ef6f5c6, before the UR5e switch): the env's IK_DH
	if hasattr(arm(env), 'forward_K'):
		return arm(env).forward_K(q)
	return env._ik_dh.forward_K(q)


def move_step(env, target):
	"""One training-sized move toward target, as set_action_bullet does (3D action, orientation kept)."""
	cur_pos, cur_orien = arm(env).ee_pose(to_euler=False)
	step = env.max_vel * env.dt
	action = np.clip((target - cur_pos) / step, -1.0, 1.0)
	new_pos = np.clip(cur_pos + action * step, env.pos_space.low, env.pos_space.high)

	# same checks as go_to_cartesian_bullet, to know whether it will move
	pos_t = env.truncate_array(new_pos, 3)
	q, _, _, inside_limits = arm(env).calculateInverseKinematics(pos_t, cur_orien)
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


def run_point(env, fam, k, target, setup=None):
	"""Start an episode of family k and move toward target. Returns one result row.
	setup(env), if given, is called right after the reset (diagnose mode: change one thing in the scene)."""
	if setup is not None:
		env.set_env_with_frite_parameters(fam)
		env.reset_env_bullet()
		env.set_env_with_frite_parameters(fam)
		setup(env)
		tilt_ok = env.go_to_gripper_orientation_bullet() is not False
	else:
		tilt_ok, _ = apply_family(env, fam)
	_, q0 = arm(env).ee_pose(to_euler=False)

	statuses, ik_errs, waits, drift = [], [], [], 0.0
	for _ in range(args.max_steps):
		cur, _ = arm(env).ee_pose(to_euler=False)
		if np.linalg.norm(target - cur) < REACHED:
			break
		status, ik_err, wait = move_step(env, target)
		statuses.append(status)
		ik_errs.append(ik_err)
		waits.append(wait)
		_, q = arm(env).ee_pose(to_euler=False)
		drift = max(drift, quat_angle_deg(q0, q))
		if len(statuses) >= 3 and all(s != 'ok' for s in statuses[-3:]):
			break   # stuck: 3 refused moves in a row

	cur, _ = arm(env).ee_pose(to_euler=False)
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
	return 'ur5e' if hasattr(arm(env), 'forward_K') else 'panda'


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
		lo, hi = p.getAABB(robot_id(env), link)
		lo, hi = np.asarray(lo) - margin, np.asarray(hi) + margin
		n = int(np.sum(np.all((nodes >= lo) & (nodes <= hi), axis=1)))
		if n:
			out[name] = n
	return out


def contacts(env, names):
	"""Contact points of the tube with other bodies (PyBullet may report none for soft bodies)."""
	out = {}
	bodies = {robot_id(env): 'robot', env.cube_id: 'cube', env.plane_id: 'floor', env.frite_id: 'tube'}
	for c in p.getContactPoints(bodyA=env.frite_id):
		b, link = c[2], c[4]
		key = bodies.get(b, 'body{}'.format(b)) + ('/' + names.get(link, str(link)) if b == robot_id(env) else '')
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
	print("\n=== probe: {} family {} tilt ({:+.2f},{:+.2f}) target [{:.3f} {:+.3f} {:.3f}] variant {}".format(
		robot, k, fam[4], fam[5], target[X], target[Y], target[Z], args.variant), flush=True)

	if args.gui:
		look_at_gripper(env)
	row = run_point(env, fam, k, target, setup=variant_setup(args.variant))
	print_row(row, prefix="arrival: ")
	if args.gui:
		look_at_gripper(env)
		print("GUI: watch the gripper and the top of the tube (mouse wheel = zoom, ctrl + left drag = rotate)", flush=True)
	names = link_names(robot_id(env))
	movable = [i for i in range(p.getNumJoints(robot_id(env))) if p.getJointInfo(robot_id(env), i)[2] != p.JOINT_FIXED]
	center = np.asarray(arm(env).ee_pose(to_euler=False)[0]) - np.array([0.0, 0.0, 0.35])

	rows, t0 = [], time.time()
	nodes_prev = tube_nodes(env)
	ee_first, _ = arm(env).ee_pose(to_euler=False)
	images = snapshot(folder, 't000', center)
	next_img = 10.0
	print("   t(s)  tube_move_mm  tracked_move_mm  gripper_move_mm  gripper_from_arrival_mm  max_joint_speed  near_links / contacts", flush=True)
	ee_prev = ee_first
	while time.time() - t0 < args.probe_time:
		time.sleep(0.5)
		t = time.time() - t0
		nodes = tube_nodes(env)
		ee, _ = arm(env).ee_pose(to_euler=False)
		tracked = [i[0] for i in env.id_frite_to_follow]
		speeds = [abs(p.getJointState(robot_id(env), i)[1]) for i in movable]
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
	if args.gui:
		try:
			input("press Enter to close the window ")
		except EOFError:
			pass
	return rows


def look_at_gripper(env):
	"""GUI: camera on the gripper and the top of the tube, side panels hidden."""
	p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
	ee, _ = arm(env).ee_pose(to_euler=False)
	p.resetDebugVisualizerCamera(cameraDistance=0.45, cameraYaw=60, cameraPitch=-20,
		cameraTargetPosition=[ee[0], ee[1], ee[2] - 0.08])


# ------------------------------------------------------------------------------- diagnose mode

HAND_LINKS = ['hand_e_link', 'hande_left_finger', 'hande_right_finger']


def finger_ids(env):
	if hasattr(arm(env), '_finger_joint_ids'):
		return list(arm(env)._finger_joint_ids)
	return [10, 11]   # Panda code before the UR5e switch: hard-coded finger joints


def setup_hold_fingers(force, gain):
	"""Hold the fingers where they are (open, as after the reset) with a position motor."""
	def setup(env):
		for j in finger_ids(env):
			pos = p.getJointState(robot_id(env), j)[0]
			p.setJointMotorControl2(robot_id(env), j, p.POSITION_CONTROL, targetPosition=pos, positionGain=gain, force=force)
	return setup


def setup_free_fingers(env):
	"""Turn off the default motor of the fingers: nothing holds them."""
	for j in finger_ids(env):
		p.setJointMotorControl2(robot_id(env), j, p.VELOCITY_CONTROL, targetVelocity=0, force=0)


def setup_no_hand_collision(env):
	"""No collision between the tube and the gripper links (the anchors are kept)."""
	names = {v: k for k, v in link_names(robot_id(env)).items()}
	for n in HAND_LINKS:
		if n in names:
			p.setCollisionFilterPair(env.frite_id, robot_id(env), -1, names[n], 0)


def setup_strong_arm(env):
	"""Arm motors 10x stronger (500 -> 5000)."""
	arm(env)._l_forces = np.float32(np.array([5000.0] * len(arm(env)._l_forces)))


def watch(env, seconds, dt=0.25):
	"""After arrival: per-joint top speed, finger travel, tube movement and robot contacts."""
	names = link_names(robot_id(env))
	jnames = {i: p.getJointInfo(robot_id(env), i)[1].decode() for i in range(p.getNumJoints(robot_id(env)))}
	movable = [i for i in jnames if p.getJointInfo(robot_id(env), i)[2] != p.JOINT_FIXED]
	fingers = [j for j in finger_ids(env) if j in movable]
	top = {i: 0.0 for i in movable}
	fpos = {j: [] for j in fingers}
	tracked = [i[0] for i in env.id_frite_to_follow]
	prev = tube_nodes(env)
	moves, touching, n = [], 0, 0
	t0 = time.time()
	while time.time() - t0 < seconds:
		time.sleep(dt)
		for i in movable:
			top[i] = max(top[i], abs(p.getJointState(robot_id(env), i)[1]))
		for j in fingers:
			fpos[j].append(p.getJointState(robot_id(env), j)[0])
		nodes = tube_nodes(env)
		moves.append(1000 * float(np.max(np.linalg.norm(nodes[tracked] - prev[tracked], axis=1))))
		prev = nodes
		touching += any(k.startswith('robot/') for k in contacts(env, names))
		n += 1
	fast = max(top, key=top.get)
	half = moves[len(moves) // 2:]
	return dict(
		fastest_joint=jnames[fast], fastest_speed=round(top[fast], 4),
		arm_top_speed=round(max([top[i] for i in movable if i not in fingers], default=0.0), 4),
		finger_top_speed=round(max([top[j] for j in fingers], default=0.0), 4),
		finger_travel_mm=round(max([1000 * (max(v) - min(v)) for v in fpos.values() if v], default=0.0), 3),
		tube_move_end_mm=round(float(np.median(half)), 3), tube_move_max_mm=round(max(moves), 3),
		touch_samples="{}/{}".format(touching, n))


def variant_setup(name):
	"""Scene change of a diagnose variant (None = baseline)."""
	return {'baseline': None,
			'fingers_free': setup_free_fingers,
			'fingers_held': setup_hold_fingers(force=130.0, gain=0.1),
			'fingers_locked': setup_hold_fingers(force=2000.0, gain=1.0),
			'no_hand_collision': setup_no_hand_collision,
			'strong_arm': setup_strong_arm}[name]


def mode_diagnose(env, families):
	"""Same family, same point, one change at a time: which change makes the tube settle?"""
	k = args.family
	fam = families[k - 1]
	apply_family(env, fam)
	low, high = inner_box(env)
	target = np.array(args.target, dtype=float) if args.target is not None else np.array([low[X], low[Y], high[Z]])
	robot = robot_name(env)

	variants = [(n, fam, variant_setup(n)) for n in
				['baseline', 'fingers_free', 'fingers_held', 'fingers_locked', 'no_hand_collision', 'strong_arm']]
	for x in args.diag_tilts:
		f2 = list(fam)
		f2[4] = x
		variants.append(('x_rot {:+.2f}'.format(x), f2, None))

	print("\n=== diagnose: {} family {} tilt ({:+.2f},{:+.2f}) target [{:.3f} {:+.3f} {:.3f}], watch {:.0f} s after arrival".format(
		robot, k, fam[4], fam[5], target[X], target[Y], target[Z], args.watch), flush=True)
	rows = []
	for name, f, setup in variants:
		t0 = time.time()
		row = run_point(env, f, k, target, setup=setup)
		row.update(watch(env, args.watch))
		row = dict(variant=name, **row)
		rows.append(row)
		print("  {:18s} reached={} wait max={:4.1f} s mean={:4.1f} s at_cap={} | tube end={:6.3f} mm max={:6.3f} mm | "
			  "fastest {} {:.3f} (arm {:.3f}, fingers {:.3f}, finger travel {:.2f} mm) | touching {}   [{:.0f} s]".format(
			name, 'yes' if row['reached'] else 'NO ', row['max_wait_s'], row['mean_wait_s'], row['waits_at_cap'],
			row['tube_move_end_mm'], row['tube_move_max_mm'], row['fastest_joint'], row['fastest_speed'],
			row['arm_top_speed'], row['finger_top_speed'], row['finger_travel_mm'], row['touch_samples'], time.time() - t0), flush=True)

	print("\n=== DIAGNOSE SUMMARY (settles = the tube stops: training waits under {:.0f} s)".format(args.ok_wait))
	print("variant             max_wait_s  at_cap  tube_end_mm  fastest_joint                 speed   touching  settles")
	for r in rows:
		print("{:18s}  {:10.1f}  {:6d}  {:11.3f}  {:28s}  {:6.3f}  {:8s}  {}".format(
			r['variant'], r['max_wait_s'], r['waits_at_cap'], r['tube_move_end_mm'], r['fastest_joint'],
			r['fastest_speed'], r['touch_samples'], 'yes' if r['max_wait_s'] < args.ok_wait else 'NO'))
	print("Read: a variant that settles while the baseline does not points to the cause it changes.\n"
		  "no_hand_collision: if 'touching' does not drop, PyBullet ignored the filter for the soft body (no conclusion).")
	return rows


def main():
	json_decoder = JsonDecoder(args.config_file)
	families = read_families(json_decoder.config_dir_name + json_decoder.config_data["database"]["name"])
	selected = args.families or list(range(1, len(families) + 1))
	out = args.out or './family_reach_{}.csv'.format(args.mode)

	env_pybullet = Environment(json_decoder=json_decoder, gui=args.gui)
	env_pybullet.startThread()
	db = Database_Frite(json_decoder=json_decoder)
	env = gym.make(json_decoder.config_data["env"]["name"], database=db, json_decoder=json_decoder,
				   env_pybullet=env_pybullet, gui=args.gui, env_rank=RANK).unwrapped

	print("{} families in db, testing {}, mode {}, margin {:.0f} cm, step = {:.3f} m".format(
		len(families), selected, args.mode, 100 * args.margin, env.max_vel * env.dt), flush=True)

	start = datetime.now()
	if args.mode == 'corners':
		rows = mode_corners(env, families, selected)
	elif args.mode == 'search':
		rows = mode_search(env, families, selected)
	elif args.mode == 'probe':
		rows = mode_probe(env, families)
	else:
		rows = mode_diagnose(env, families)

	with open(out, 'w', newline='') as f:
		w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		w.writeheader()
		w.writerows(rows)
	print("\nper-point results: {}   time: {}".format(os.path.abspath(out), datetime.now() - start))


if __name__ == "__main__":
	main()
