"""
UR5e + Robotiq Hand-E version of IK_DH (ik_dh.py, written for the Franka Panda by
Laurent LEQUIEVRE and Melodie DANIEL, Institut Pascal UMR6602).

Same method as IK_DH:
  - symbolic direct kinematics (sympy) from the robot DH parameters,
  - pose stored as the 12-vector A = [r00, r10, r20, r01, r11, r21, r02, r12, r22, x, y, z]
    (the format returned by PandaArm.calculate_RT),
  - symbolic Jacobian dA/dq, both compiled with numba,
  - incremental_ik: iterate q += pinv(J) * step * (A_final - A) from the home pose
    until every entry of A_final - A is below atol.

Differences with the Panda version:
  - 6 joints, UR5e standard DH parameters (Universal Robots),
  - the direct kinematics include the fixed transforms of the URDF:
    world -> base_link (robot base pose), base_link -> DH base (rotation of pi around z),
    tool0 -> ee_link (0.1365 m along z, TCP between the Hand-E fingers),
  - no joint offset to add after the IK (the Panda needed q7 += pi/4).
"""

from sympy import symbols, Matrix, eye, sin, cos, pi
import numpy as np
from sympy import lambdify
from numba import jit

import math
from datetime import datetime


class IK_DH_UR5e:

	def __init__(self, home_q, base_position=(0.0, 0.0, 0.0), tool_z=0.1365):
		# joint angles as symbols
		self.q1, self.q2, self.q3, self.q4, self.q5, self.q6 = symbols('theta_1 theta_2 theta_3 theta_4 theta_5 theta_6')
		self.joint_angles = [self.q1, self.q2, self.q3, self.q4, self.q5, self.q6]

		# UR5e standard DH parameters
		# see https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/
		self.dh_standard = [
			{'a':  0,      'd': 0.1625, 'alpha':  pi/2},
			{'a': -0.425,  'd': 0,      'alpha':  0   },
			{'a': -0.3922, 'd': 0,      'alpha':  0   },
			{'a':  0,      'd': 0.1333, 'alpha':  pi/2},
			{'a':  0,      'd': 0.0997, 'alpha': -pi/2},
			{'a':  0,      'd': 0.0996, 'alpha':  0   },
		]

		self.base_position = base_position
		self.tool_z = tool_z  # tool0 -> ee_link

		self.DK = eye(4)

		# joint limits of the UR5e (from the URDF)
		self.limits = [
			(-2*math.pi, 2*math.pi),
			(-2*math.pi, 2*math.pi),
			(-math.pi, math.pi),
			(-2*math.pi, 2*math.pi),
			(-2*math.pi, 2*math.pi),
			(-2*math.pi, 2*math.pi)
		]

		self.home_q = list(home_q)

	def truncate(self, f, n):
		return math.floor(f * 10 ** n) / 10 ** n

	def forward_K(self, qvalues):
		matrix_fk = self.A_lamb(*(np.asarray(qvalues, dtype=np.float64).flatten()[:6]))

		x = matrix_fk[9,0]
		y = matrix_fk[10,0]
		z = matrix_fk[11,0]

		position = np.array([self.truncate(x,3), self.truncate(y,3), self.truncate(z,3)])

		return position

	def calculate_DK(self):
		# world -> base_link : robot base position (orientation : identity)
		bx, by, bz = self.base_position
		world_to_base_link = Matrix([[1, 0, 0, bx], [0, 1, 0, by], [0, 0, 1, bz], [0, 0, 0, 1]])

		# base_link -> DH base : rotation of pi around z
		base_link_to_dh = Matrix([[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

		self.DK = world_to_base_link @ base_link_to_dh

		for p, q in zip(self.dh_standard, self.joint_angles):
			d = p['d']
			a = p['a']
			alpha = p['alpha']

			ca = cos(alpha)
			sa = sin(alpha)
			cq = cos(q)
			sq = sin(q)

			# standard DH : Rz(q) Tz(d) Tx(a) Rx(alpha)
			transform = Matrix(
				[
					[cq, -sq * ca,  sq * sa, a * cq],
					[sq,  cq * ca, -cq * sa, a * sq],
					[0,   sa,       ca,      d     ],
					[0,   0,        0,       1     ],
				]
			)

			self.DK = self.DK @ transform

		# tool0 -> ee_link
		self.DK = self.DK @ Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, self.tool_z], [0, 0, 0, 1]])

	def calculate_Jacobian(self):
		self.A = self.DK[0:3, 0:4]  # crop last row
		self.A = self.A.transpose().reshape(12,1)  # reshape to column vector A = [a11, a21, a31, ..., a34]

		self.Q = Matrix(self.joint_angles)
		self.J = self.A.jacobian(self.Q)  # compute Jacobian symbolically

		self.A_lamb = jit(lambdify((self.q1, self.q2, self.q3, self.q4, self.q5, self.q6), self.A, 'numpy'), nopython=True)
		self.J_lamb = jit(lambdify((self.q1, self.q2, self.q3, self.q4, self.q5, self.q6), self.J, 'numpy'), nopython=True)

	def incremental_ik(self, q, A, A_final, step=0.1, atol=1e-4, maxNumSteps=100):
		A_final = np.asarray(A_final, dtype=np.float64).reshape(12, 1)
		numSteps = 0
		while True:
			delta_A = (A_final - A)
			if np.max(np.abs(delta_A)) <= atol or numSteps > maxNumSteps:
				break
			J_q = self.J_lamb(q[0,0], q[1,0], q[2,0], q[3,0], q[4,0], q[5,0])
			J_q = J_q / np.linalg.norm(J_q)  # normalize Jacobian

			# multiply by step to interpolate between current and target pose
			delta_q = np.linalg.pinv(J_q) @ (delta_A*step)

			q = q + delta_q
			A = self.A_lamb(q[0,0], q[1,0], q[2,0], q[3,0], q[4,0], q[5,0])
			numSteps += 1
		return q, numSteps, np.max(np.abs(delta_A))

	def init_IK_DH(self):

		print("calculate_DK (UR5e)")
		start = datetime.now()
		self.calculate_DK()
		print("calculate_DK time elapsed = {}\n".format(datetime.now()-start))

		print("calculate_Jacobian (UR5e)")
		start = datetime.now()
		self.calculate_Jacobian()
		print("calculate_Jacobian time elapsed = {}\n".format(datetime.now()-start))

		print("start init IK DH (UR5e) !")
		start = datetime.now()
		self._q_init = np.array(self.home_q, dtype=np.float64).reshape(6, 1)
		self._A_init = self.A_lamb(*(self._q_init.flatten()))
		print("calculate _A_init time elapsed = {}\n".format(datetime.now()-start))

		# first call compiles the numba functions
		print("calculate incremental_ik")
		start = datetime.now()
		q_rand = np.array([np.random.uniform(l, u) for l, u in self.limits], dtype=np.float64).reshape(6, 1)
		A_final = self.A_lamb(*(q_rand).flatten())
		self.incremental_ik(self._q_init, self._A_init, A_final, atol=1e-3)
		print("calculate incremental_ik time elapsed = {}\n".format(datetime.now()-start))

		print("end init IK DH (UR5e) !")
