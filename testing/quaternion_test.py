import swift
import roboticstoolbox as rtb
import spatialgeometry as sg
import spatialmath as sm
import qpsolvers as qp
import numpy as np
import math
import numpy as np
from spatialmath import SO3

# Create a quaternion using scalar and vector parts
scalar_part = 1.0
vector_part = [2.0, 3.0, 4.0]
q1 = sm.UnitQuaternion(scalar_part, vector_part)
print(f"Quaternion q1: {q1}")

# Create a quaternion from a rotation matrix (example: rotation of 90 degrees around the z-axis)
R = SO3.Rz(np.deg2rad(90)).R
q2 = sm.UnitQuaternion(R)
print(f"Quaternion q2 from rotation matrix: {q2}")

# Create a unit quaternion (magnitude will be normalized if not already unit length)
q4 = sm.UnitQuaternion([1, 1, 1, 1])
print(f"Quaternion q4 (normalized): {q4}")

# Accessing the scalar and vector parts of a quaternion
print(f"Scalar part of q1: {q1.s}")
print(f"Vector part of q1: {q1.v}")

# Performing operations on quaternions
q5 = q1 * q2  # Multiplication (composition of rotations)
print(f"q1 * q2 = {q5}")

q6 = q1.conj()
print(f"Conjugate of q1: {q6}")

q7 = q1.inv()
print(f"Inverse of q1: {q7}")

# Converting a quaternion back to a rotation matrix
R_from_q1 = q1.R
print(f"Rotation matrix from q1:\n{R_from_q1}")
fxf = np.eye(4)
fxf[:3,:3] = R_from_q1
print(f"RPY from that: {sm.base.tr2rpy(fxf)}")



yaw = np.arctan2(2.0 * (q1.v[2] * q1.s + q1.v[0] * q1.v[1]) , - 1.0 + 2.0 * (q1.s * q1.s + q1.v[0] * q1.v[0]))
print(f"Yaw: {yaw}")