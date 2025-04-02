import swift
import roboticstoolbox as rtb
import spatialgeometry as sg
import spatialmath as sm
import qpsolvers as qp
import numpy as np
import math

import pybullet
import copy

from amiga import AMIGA

def step_robot(r: rtb.ERobot, Tep):

    wTe = r.fkine(r.q)

    eTep = np.linalg.inv(wTe) @ Tep
    # eTeplin = Tep - wTe.A

    # Spatial error
    et = np.sum(np.abs(eTep[:3, -1]))
    # et = np.sum(np.abs(eTeplin[:3, -1]))

    # Gain term (lambda) for control minimisation
    Y = 0.05

    # Quadratic component of objective function
    Q = np.eye(r.n + 6)

    # Joint velocity component of Q
    Q[: r.n, : r.n] *= Y
    Q[:2, :2] *= 1.0 / et # slow the base the closer we get to the target

    # Slack component of Q
    Q[r.n :, r.n :] = (1.0 / et) * np.eye(6)

    v, _ = rtb.p_servo(wTe, Tep, 1.5)

    v[3:] *= 1.3

    # The equality contraints - ensure the end effector is moving in the correct path
    Aeq = np.c_[r.jacobe(r.q), np.eye(6)] # these slack variables allow for some error, the slack variables will compensate to make the problem feasible
    beq = v.reshape((6,))

    # The inequality constraints for joint limit avoidance
    Ain = np.zeros((r.n + 6, r.n + 6))
    bin = np.zeros(r.n + 6)

    # The minimum angle (in radians) in which the joint is allowed to approach
    # to its limit
    ps = 0.1

    # The influence angle (in radians) in which the velocity damper
    # becomes active
    pi = 0.9

    # Form the joint limit velocity damper
    Ain[: r.n, : r.n], bin[: r.n] = r.joint_velocity_damper(ps, pi, r.n)

    # Linear component of objective function: the manipulability Jacobian - cost function uses c^Tx in cost function
    c = np.concatenate(
        (np.zeros(2), -r.jacobm(r.q, start=r.links[17]).reshape((r.n - 2,)), np.zeros(6))
    )

    # Get base to face end-effector - changes rotational movement of the base to correct orientation
    kε = 0.5
    bTe = r.fkine(r.q, include_base=False).A
    θε = math.atan2(bTe[1, -1], bTe[0, -1])
    ε = kε * θε
    c[0] = -ε
    
    # print(θε)

    # The lower and upper bounds on the joint velocity and slack variable
    lb = -np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    ub = np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    
    
    
    # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)
    qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
    qd = qd[: r.n] # extract the joint velocities (remove slack variables)

    if et > 0.5:
        qd *= 0.7 / et
    else:
        qd *= 1.4
    
    
    # et = 1
    # qd = np.zeros(8)

    if et < 0.02:
        return True, qd
    else:
        return False, qd


env = swift.Swift()
env.launch(realtime=True)

ax_goal = sg.Axes(0.1)
env.add(ax_goal)

# frankie = rtb.models.Frankie()
# frankie.q = frankie.qr
# env.add(frankie)

robot = AMIGA()
robot.q = robot.qr
# env.add(robot, robot_alpha=0, collision_alpha=1)
env.add(robot)

# robot.links[18].collision = [sg.Cylinder(radius=0.05, length=0.3)]

print(robot)

arrived = False
dt = 0.025

# Behind
env.set_camera_pose([-2, 3, 0.7], [-2, 0.0, 0.5])
wTep = robot.fkine(robot.q) * sm.SE3.Rz(np.pi)
wTep.A[:3, :3] = np.diag([-1, 1, -1])
wTep.A[0, -1] -= 4.0
wTep.A[2, -1] -= 0.25
wTep = wTep * sm.SE3.Rx(-np.pi/2 - 0.7361725877128066)
ax_goal.T = wTep
env.step()

# test = np.arctan2(ax_goal.T[1, 0], ax_goal.T[0, 0])
# test1 = sm.base.tr2rpy(ax_goal.T)
# print("target yaw: ", test, " test: ", test1)

# Make the target move, set its velocity
# ax_goal.v = np.array([0.0, 0.05, 0.01, 0.0, 0.0, 0.0])
# ax_goal.v = np.array([0.0, -0.187, 0.0, 0.0, 0.0, 0.0])

old_target = ax_goal.T
counter = False
while not False:
    arrived, robot.qd = step_robot(robot,ax_goal.T)
    
    # upper arm
    part = sg.Mesh(
        filename="C:\/Users/jjluh/Documents/Uni/Y4/FYP/reactive-holistic-controller/amiga_description/universal_robot/ur_description/meshes/ur10e/collision/upperarm.stl",
        color=[34, 143, 201],
        pose = robot.fkine(robot._q, end=robot.links[19]).A * sm.SE3.Rx(np.pi/2) * sm.SE3.Ry(-np.pi/2) * sm.SE3.Ty(0.1762)
    )
    # camera
    part2 = sg.Cuboid(
        scale=[0.18, 0.05, 0.21],
        color=[34, 143, 201],
        pose = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0,0,0.05625) * sm.SE3.Ry(0.025)
    )
    # gripper
    part3 = sg.Cuboid(
        scale=[0.24, 0.25, 0.15], 
        color=[255, 143, 78],
        pose = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0, -0.12, 0.0105)
    )
    # base
    part4 = sg.Cuboid(
        scale=[0.66, 0.285, 0.5], 
        color=[100, 255, 78],
        pose = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(0,0,0.08)
    )
    # lower base
    part5 = sg.Cuboid(
        scale=[0.95, 0.55, 0.4], 
        color=[100, 176, 139],
        pose = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(-0.03,0,0.02)
    )
    # env.add(part)
    # env.add(part2)
    # env.add(part3)
    # env.add(part4)
    # env.add(part5)
    
    
    iscollision = robot.links[21].iscollided(part) or robot.links[22].iscollided(part) # wrist links with upper arm
    
    if (iscollision):
        print("wrist with upper arm")
    iscollision |= part.iscollided(part2) or part.iscollided(part3) # gripper / camera with upper arm
    
    if (iscollision):
        print("gripper/camera with upper arm")
    iscollision |= robot.links[20].iscollided(part2) or robot.links[20].iscollided(part3) # gripper / camera with forearm
    
    if (iscollision):
        print("gripper / camera with forearm")
    iscollision |= part.iscollided(part4) or part.iscollided(part5) or robot.links[20].iscollided(part4) or robot.links[20].iscollided(part5) or part2.iscollided(part4) or part2.iscollided(part5) or part3.iscollided(part4) or part3.iscollided(part5) # base with other links
    
    # print("closest: ", robot.links[20].closest_point(part2))
    
    if (iscollision):
        print("base")
        env.add(part)
        env.add(part2)
        env.add(part3)
        env.add(part4)
        env.add(part5)
        break
    
    env.step(dt)
    
    # Reset bases
    base_new = robot.fkine(robot._q, start=robot.links[14], end=robot.links[15])
    robot._T = base_new.A
    robot.q[:2] = 0
    
    
    
    
    
    
    
    # print(ax_goal.T)
    # theta = np.arctan2(ax_goal.T[1,-1], ax_goal.T[0,-1])
    # # print("theta: ", theta)
    # vx = -0.5 * np.sin(theta)
    # vy = 0.5 * np.cos(theta)
    # ax_goal.v = np.array([vx, vy, 0.0, 0.0, 0.0, 0.0])
    
    
    old_tpos = ax_goal.T[0:3,-1]
    
    old_pos = robot.fkine(robot._q, end=robot.links[23]).A[0:3,-1]
    
    old_base_pos = robot.fkine(robot._q, end=robot.links[14]).A[0:3,-1]
    
    # only update this after a change in position of the target
    if any(old_tpos != old_target[0:3,-1]):
        d = old_tpos - old_pos
        d1 = old_tpos - old_base_pos
        new_roll = sm.base.tr2rpy(ax_goal.T)[0]
        new_pitch = np.arctan2(-d[2], np.sqrt(d[0]**2 + d[1]**2))
        new_yaw = np.arctan2(d1[1], d1[0])
        # new_yaw = np.arctan2(d[1], d[0])

        new_T = sm.base.rpy2tr(new_roll, new_pitch, new_yaw)
        new_T[0:3,-1] = old_tpos
        ax_goal.T = new_T
        
        old_target = ax_goal.T
        

    
    # if (arrived):
    #     tmp = ax_goal.T
    #     tmp[0:2, 3] *= -1
    #     ax_goal.T = tmp
    
    if (arrived):
        tmp = ax_goal.T
        tmp[0, 3] += 0.7
        # tmp[2, 3] -= 0.2
        if counter:
            tmp[1, 3] += 1.8
        else:
            tmp[1, 3] -= 1.2
        ax_goal.T = tmp
        counter = not counter

env.hold()