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

Adapted for the UR5e + Robotiq Hand-E (urdf/ur5e/ur5e_gripper.urdf).
The class was called PandaArm (and this file panda_robot.py) until it was renamed after the robot.
"""

import os
import time

import numpy as np
import pybullet as p

import math

from gym import error, spaces, utils

from gym_ur5e_frite.envs.debug_gui import Debug_Gui

from datetime import datetime

# UR5e arm joints, in kinematic order
ARM_JOINT_NAMES = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
				   'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']

# Robotiq Hand-E fingers (prismatic, 0 .. 0.025 m each).
# The URDF 'mimic' tag is ignored by PyBullet, so both fingers are driven.
FINGER_JOINT_NAMES = ['hande_left_finger_joint', 'hande_right_finger_joint']
# In this URDF a larger value moves each finger toward the centre (checked in PyBullet:
# 0 = open, the tube fits between the fingers; 0.025 = closed, fingers on top of the tube).
GRIPPER_OPEN = 0.0     # fingers apart
GRIPPER_CLOSE = 0.025  # fingers together

# Link used as end effector (TCP between the fingers, 0.1365 m from tool0)
EE_LINK_NAME = 'ee_link'

# Home configuration: puts ee_link at the same pose as the Panda home used by the env
# (initial_pos_gripper = [0.554, 0.0, 0.521], initial_orien_gripper = [1,0,0,0] -> tool pointing down),
# so the cube, frite, goal/pose spaces and goal database stay valid. Solved with the DH model below.
HOME_ARM_Q = [-0.242834, -1.359604, 0.885544, -1.096761, -1.571170, -1.813631]

# UR5e standard DH parameters (a, d, alpha), from Universal Robots
UR5E_DH = [
	(0.0,     0.1625,  math.pi/2.),
	(-0.425,  0.0,     0.0),
	(-0.3922, 0.0,     0.0),
	(0.0,     0.1333,  math.pi/2.),
	(0.0,     0.0997, -math.pi/2.),
	(0.0,     0.0996,  0.0),
]
TOOL0_TO_EE_Z = 0.1365  # ee_link offset along tool0 z (hand_e_link == tool0)


class UR5eArm():

	def __init__(self, name = "UR5e", startPosition = None, startOrientation = None, a_debug_gui = None, a_ik_dh = None):
		# a_ik_dh : IK_DH_UR5e (ik_dh_ur5e.py), created once by the env and used by calculateInverseKinematics
		if a_ik_dh is None:
			raise RuntimeError("=> UR5eArm (UR5e) needs an IK_DH_UR5e solver (a_ik_dh) !!!")
		self._ik_dh = a_ik_dh

		self._debug_gui = a_debug_gui

		self._description_path = os.path.dirname(os.path.abspath(__file__)) + "/urdf/ur5e/ur5e_gripper.urdf"

		if startPosition is None:
			self._startPosition = [0.0, 0.0, 0.0]
		else:
			self._startPosition = startPosition

		if startOrientation is None:
			self._startOrientation = p.getQuaternionFromEuler([0,0,0])
		else:
			self._startOrientation = p.getQuaternionFromEuler(startOrientation)


		self._id = p.loadURDF(self._description_path,
								   basePosition=self._startPosition, baseOrientation=self._startOrientation, useFixedBase=True)

		self._num_joints = p.getNumJoints(self._id)
		print("{} arm has {} joints".format(name,self._num_joints))

		# switch tool to convert a numeric value to string value
		self._switcher_type_name = {
			p.JOINT_REVOLUTE: "JOINT_REVOLUTE",
			p.JOINT_PRISMATIC: "JOINT_PRISMATIC",
			p.JOINT_SPHERICAL: "JOINT SPHERICAL",
			p.JOINT_PLANAR: "JOINT PLANAR",
			p.JOINT_FIXED: "JOINT FIXED"
		}

		# map joint names / child link names to PyBullet indices (no hard-coded indices)
		self._joint_name_to_ids = {}
		self._link_name_to_ids = {}
		self._dof_ids = []  # all non-fixed joints, in index order (what calculateInverseKinematics returns)
		for i in range(self._num_joints):
			info = p.getJointInfo(self._id, i)
			self._joint_name_to_ids[info[1].decode("UTF-8")] = i
			self._link_name_to_ids[info[12].decode("UTF-8")] = i
			if info[2] != p.JOINT_FIXED:
				self._dof_ids.append(i)

		self._movable_joint_list_ids = [self._joint_name_to_ids[n] for n in ARM_JOINT_NAMES]
		self._finger_joint_ids = [self._joint_name_to_ids[n] for n in FINGER_JOINT_NAMES]
		self._movable_initial_joint_position = list(HOME_ARM_Q)

		# position of each arm joint inside the IK output vector
		self._arm_idx_in_dof = [self._dof_ids.index(j) for j in self._movable_joint_list_ids]

		self._dic_initial_joint_positions = dict(zip(ARM_JOINT_NAMES, HOME_ARM_Q))
		for n in FINGER_JOINT_NAMES:
			self._dic_initial_joint_positions[n] = GRIPPER_OPEN

		self.set_initial_joints_positions()

		for i in range(self._num_joints):
			p.changeDynamics(self._id, i, linearDamping=0, angularDamping=0)

		self.set_limits()

		self._end_eff_idx = self._link_name_to_ids[EE_LINK_NAME]

		# generate random final pose within joint limits
		np.random.seed(0)

		# set parameters of joint motor control
		n_arm = len(self._movable_initial_joint_position)
		self._l_positionGains=np.float32(np.array([0.03]*n_arm))
		self._l_velocityGains=np.float32(np.array([1.0]*n_arm))
		self._l_forces=np.float32(np.array([500]*n_arm))
		self._l_targetVelocities=np.float32(np.array([0.0]*n_arm))

		# execute initial qvalues to use motor properties
		self.execute_qvalues(self._movable_initial_joint_position)

		# sanity check: analytic forward kinematics vs PyBullet at the home pose
		fk_pos = self.forward_K(np.array(self._movable_initial_joint_position), truncate=False)
		bullet_pos, _ = self.ee_pose(to_euler=False)
		print("{} FK check: DH ee pos={}, bullet ee pos={}, error={:.4f} m".format(
			name, np.round(fk_pos, 4), np.round(bullet_pos, 4), np.linalg.norm(fk_pos - bullet_pos)))

	def draw_cross_ee(self):
		pos_ee, quat_ee = self.ee_pose(to_euler=False)
		self._debug_gui.draw_cross("ee_pose", a_pos = pos_ee, a_color = [0, 0, 1] )

	def go_to_cartesian(self, pos, orien):
		q_values, _, _, _ =  self.calculateInverseKinematics(pos, orien)
		self.execute_qvalues(q_values)

	def calculateInverseKinematics(self, position, quat_orientation, euler_angles_to_add = None):
		# Same method as the Panda: IK_DH incremental_ik (here IK_DH_UR5e, ik_dh_ur5e.py),
		# started from the home pose, iterated until every entry of the 12-value pose
		# [rotation matrix columns, position] is within atol of the target.
		# (PyBullet's calculateInverseKinematics was not precise for large orientation changes.)
		A_final, _, _ = self.calculate_RT(position,quat_orientation,euler_angles_to_add,debug=False)

		q, numSteps, maxDelta = self._ik_dh.incremental_ik(self._ik_dh._q_init, self._ik_dh._A_init, A_final, atol=1e-4, maxNumSteps=100)
		q_values = q.flatten()

		is_inside_limits = bool(self.inside_limits(q_values))

		return q_values, numSteps, maxDelta, is_inside_limits

	def forward_K(self, qvalues, truncate=True):
		"""World position of ee_link for the 6 arm joint values (UR5e DH model).
		Same role as IK_DH.forward_K for the Panda."""
		q = np.asarray(qvalues, dtype=np.float64).flatten()[:6]

		T = np.eye(4)
		for (a, d, alpha), theta in zip(UR5E_DH, q):
			ct, st = math.cos(theta), math.sin(theta)
			ca, sa = math.cos(alpha), math.sin(alpha)
			T = T.dot(np.array([[ct, -st*ca,  st*sa, a*ct],
								[st,  ct*ca, -ct*sa, a*st],
								[0.0,    sa,     ca,    d],
								[0.0,   0.0,    0.0,  1.0]]))
		# tool0 -> ee_link
		pos_in_base = T.dot(np.array([0.0, 0.0, TOOL0_TO_EE_Z, 1.0]))[:3]

		# DH 'base' frame is base_link rotated by pi around z
		pos_in_base_link = np.array([-pos_in_base[0], -pos_in_base[1], pos_in_base[2]])

		# base_link -> world
		R_world = np.array(p.getMatrixFromQuaternion(self._startOrientation)).reshape((3, 3))
		position = R_world.dot(pos_in_base_link) + np.asarray(self._startPosition)

		if truncate:
			position = np.trunc(position * 1000.0) / 1000.0

		return position

	def printUR5eAllInfo(self):
		print("=================================")
		print("All robot joints info")
		num_joints = p.getNumJoints(self._id)
		print("=> num of joints = {0}".format(num_joints))
		for i in range(num_joints):
			joint_info = p.getJointInfo(self._id, i)
			joint_name = joint_info[1].decode("UTF-8")
			joint_type = joint_info[2]
			child_link_name = joint_info[12].decode("UTF-8")
			link_pos_in_parent_frame = p.getLinkState(self._id, i)[0]
			link_orien_in_parent_frame = p.getLinkState(self._id, i)[1]
			joint_type_name = self._switcher_type_name.get(joint_type,"Invalid type")
			joint_lower_limit, joint_upper_limit = joint_info[8:10]
			joint_limit_effort = joint_info[10]
			joint_limit_velocity = joint_info[11]
			print("i={0}, name={1}, type={2}, lower={3}, upper={4}, effort={5}, velocity={6}".format(i,joint_name,joint_type_name,joint_lower_limit,joint_upper_limit,joint_limit_effort,joint_limit_velocity))
			print("child link name={0}, pos={1}, orien={2}".format(child_link_name,link_pos_in_parent_frame,link_orien_in_parent_frame))
		print("=================================")

	def set_initial_joints_positions(self, init_gripper = True):
		for joint_name, i in self._joint_name_to_ids.items():
			if i not in self._dof_ids:
				continue

			assert joint_name in self._dic_initial_joint_positions.keys(), "no initial position for joint {}".format(joint_name)

			if joint_name in FINGER_JOINT_NAMES:
				if init_gripper:
					p.resetJointState(self._id, i, self._dic_initial_joint_positions[joint_name])
			else:
				p.resetJointState(self._id, i, self._dic_initial_joint_positions[joint_name])

	def set_limits(self):
		# arm limits read from the URDF (UR5e: +-2pi, elbow +-pi)
		self._lower_limits = np.float32(np.array([p.getJointInfo(self._id, j)[8] for j in self._movable_joint_list_ids]))
		self._upper_limits = np.float32(np.array([p.getJointInfo(self._id, j)[9] for j in self._movable_joint_list_ids]))
		self._range_limits = np.float32(np.subtract(self._upper_limits,self._lower_limits))

		# limits / rest poses over every non-fixed joint (arm + fingers), as PyBullet IK expects
		self._ik_lower_limits = [p.getJointInfo(self._id, j)[8] for j in self._dof_ids]
		self._ik_upper_limits = [p.getJointInfo(self._id, j)[9] for j in self._dof_ids]
		self._ik_range_limits = [u - l for l, u in zip(self._ik_lower_limits, self._ik_upper_limits)]
		self._ik_rest_poses = [s[0] for s in p.getJointStates(bodyUniqueId=self._id, jointIndices=self._dof_ids)]

		self._rest_poses = np.float32(np.array([s[0] for s in p.getJointStates(bodyUniqueId=self._id, jointIndices=self._movable_joint_list_ids)]))

	def ee_pose_with_velocity(self):
		eff_link_state = p.getLinkState(self._id, self._end_eff_idx, computeForwardKinematics=1,computeLinkVelocity=1)

		gripper_link_pos = np.array(eff_link_state[0]) # gripper cartesian world position = 3 float (x,y,z) = achieved goal
		gripper_link_orien = np.array(eff_link_state[1]) # gripper cartesian world orientation = 4 float (quaternion)
		gripper_link_orien_euler = p.getEulerFromQuaternion(gripper_link_orien) # gripper cartesian world orientation = 3 float (theta_x, theta_y, theta_z)
		gripper_link_vel = np.array(eff_link_state[6]) # gripper cartesian world velocity = 3 float (vx, vy, vz)
		gripper_link_vel_orien = np.array(eff_link_state[7]) # gripper cartesian world angular velocity = 3 float (theta_dot_x, theta_dot_y, theta_dot_z)

		return gripper_link_pos, gripper_link_orien, gripper_link_orien_euler, gripper_link_vel, gripper_link_vel_orien

	def ee_pose(self, to_euler=True, to_positive_euler=True):
		link_state = p.getLinkState(self._id, self._end_eff_idx, computeForwardKinematics=1)

		pos = np.asarray(link_state[0])

		if to_euler:
			ori = np.asarray(p.getEulerFromQuaternion(link_state[1]))
			if to_positive_euler:
				for i in range(3):
					if ori[i] < 0.0:
						ori[i] = round(ori[i] + 2*math.pi,2)%round(2*math.pi,2)
		else:
			ori = np.asarray(link_state[1])

		return pos, ori

	def calculate_RT(self, T, quat_ee, euler_angles=None, debug=False):
		matrix_ee = np.array(p.getMatrixFromQuaternion(quat_ee)).reshape((3, 3))
		if debug:
			print("matrix ee = {}".format(matrix_ee))

		if euler_angles is not None:
			quat_random = p.getQuaternionFromEuler([euler_angles[0],euler_angles[1],euler_angles[2]])
			if debug:
				print("quat_random = {}".format(quat_random))
			matrix_random = np.array(p.getMatrixFromQuaternion(quat_random)).reshape((3, 3))
			if debug:
				print("matrix_random = {}".format(matrix_random))

			R = np.dot(matrix_ee, matrix_random)
			if debug:
				print("np.dot(matrix_ee, matrix_random) -> R = {}".format(R))
		else:
			R = matrix_ee

		# melodie method

		beta = -np.arcsin(R[2,0])
		alpha = np.arctan2(R[2,1]/np.cos(beta),R[2,2]/np.cos(beta))
		gamma = np.arctan2(R[1,0]/np.cos(beta),R[0,0]/np.cos(beta))

		euler_angle = np.asarray([alpha, beta, gamma])

		quat_angle = p.getQuaternionFromEuler(euler_angle)

		rt_matrix = [[R[0,0]],[R[1,0]],[R[2,0]],[R[0,1]],[R[1,1]],[R[2,1]],[R[0,2]],[R[1,2]],[R[2,2]],[T[0]],[T[1]],[T[2]]]

		return rt_matrix, euler_angle, quat_angle

	def inside_limits(self, qvalues):
		for i in range(len(qvalues)):
			if qvalues[i] < self._lower_limits[i] or qvalues[i] > self._upper_limits[i]:
				return False

		return True

	def close_gripper(self):
		for j in self._finger_joint_ids:
			p.setJointMotorControl2(self._id, j,
									p.POSITION_CONTROL,targetPosition=GRIPPER_CLOSE,
									positionGain=1.0)

	def execute_qvalues(self, qvalues):
		p.setJointMotorControlArray(
						bodyUniqueId=self._id,
						jointIndices=self._movable_joint_list_ids,
						controlMode=p.POSITION_CONTROL,
						targetPositions=qvalues,
						targetVelocities=self._l_targetVelocities,
						positionGains=self._l_positionGains,
						velocityGains=self._l_velocityGains,
						forces=self._l_forces
									)


	def joint_angles(self):
		joint_angles = []

		for idx in self._movable_joint_list_ids:
			joint_state = p.getJointState(self._id, idx)

			joint_angles.append(joint_state[0])

		return np.array(joint_angles)
