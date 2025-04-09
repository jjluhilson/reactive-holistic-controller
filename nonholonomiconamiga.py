import swift
import roboticstoolbox as rtb
import spatialgeometry as sg
import spatialmath as sm
import qpsolvers as qp
import numpy as np
import math

import time

from amiga import AMIGA

# global max_error
# max_error = 0

def step_robot(r: rtb.ERobot, Tep, upper_arm=None, zed2=None, gripper=None, main_base=None, lower_base=None):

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

    # Joint velocity component of Q - favour mobile base DOF when far, and arm when closer
    Q[: r.n, : r.n] *= Y
    Q[:2, :2] *= 1.0 / et # slow the base the closer we get to the target

    # Slack component of Q
    Q[r.n :, r.n :] = (1.0 / et) * np.eye(6)
    # Q[r.n :, r.n :] = (1000000.0 / et) * np.eye(6) # to see errors in direct line motion

    v, _ = rtb.p_servo(wTe, Tep, 1.5)
    # print("v: ", v)

    v[3:] *= 1.3

    # The equality contraints - ensure the end effector is moving in the correct path
    Aeq = np.c_[r.jacobe(r.q), np.eye(6)] # these slack variables allow for some error, the slack variables will compensate to make the problem feasible
    beq = v.reshape((6,))
    
    Aeq_roll = np.concatenate((r.jacob0(r.q)[3,:], [0, 0, 0, 1, 0, 0]))
    # # beq_roll = np.zeros(6)
    current_roll = sm.base.tr2rpy(r.fkine(r.q).A)[0]
    beq_roll = -(0.7486725877128166 - current_roll)/dt
    # sm.base.tr2rpy(r.fkine(r.q + qd * dt).A)[0]
    
    # Aeq = np.vstack([Aeq, Aeq_roll])
    # beq = np.hstack([beq, beq_roll])
    
    # print("Current roll: ", current_roll)
    
    # print(Aeq_roll @ v)

    # The inequality constraints for joint limit avoidance
    Ain = np.zeros((r.n + 6, r.n + 6))
    bin = np.zeros(r.n + 6)

    # The minimum angle (in radians) in which the joint is allowed to approach
    # to its limit
    ps = 0.1

    # The influence angle (in radians) in which the velocity damper
    # becomes active
    pi = 0.9
    
    
    # min_collision = min(r.links[21].closest_point(upper_arm)[0] or r.links[22].closest_point(upper_arm)[0],
    #                     upper_arm.closest_point(zed2)[0], upper_arm.closest_point(gripper)[0],
    #                     r.links[20].closest_point(zed2)[0], r.links[20].closest_point(gripper)[0],
    #                     upper_arm.closest_point(main_base)[0], upper_arm.closest_point(lower_base)[0],
    #                     r.links[20].closest_point(main_base)[0], r.links[20].closest_point(lower_base)[0],
    #                     zed2.closest_point(main_base)[0], zed2.closest_point(lower_base)[0],
    #                     gripper.closest_point(main_base)[0], gripper.closest_point(lower_base)[0])
    

    # Form the joint limit velocity damper
    Ain[: r.n, : r.n], bin[: r.n] = r.joint_velocity_damper(ps, pi, r.n)
    
    current_orientation = sm.base.tr2rpy(r.fkine(r.q).A)
    current_yaw_relative = sm.base.tr2rpy(r.fkine(r.q, include_base=False).A)[2]
    
    Ain2 = np.zeros((6, r.n + 6))
    bin2 = np.full(6, np.inf)
    
    # [0.7, -0.2, -yaw_region], [0.8, 0.2, yaw_region]
    Ain2[: r.n, : r.n] = r.jacobe(r.q)
    
    yaw_region = 0.3
    # bin2[3:5] = [0.8, 0.2]
    bin2[3] = (0.8 - current_orientation[0])/dt
    bin2[4] = (0.02 - current_orientation[1])/dt
    if (abs(current_yaw_relative) < yaw_region*1.5):
        # bin2[5] = (yaw_region - current_orientation[2])/dt
        bin2[5] = (yaw_region - current_yaw_relative)/dt
        # bin2[5] = (yaw_region - current_yaw_relative)/dt + sm.base.tr2rpy(r.fkine(r.q, end=r.links[14]).A)[2]
        
    # print("bin2: ", bin2)
        
        
        
    Ain3 = np.zeros((6, r.n + 6))
    bin3 = np.full(6, np.inf)
    
    # [0.7, -0.2, -yaw_region], [0.8, 0.2, yaw_region]
    Ain3[: r.n, : r.n] = -r.jacobe(r.q)
    
    bin3[3] = -(0.7 - current_orientation[0])/dt
    bin3[4] = -(-0.02 - current_orientation[1])/dt
    # bin3[3:5] = [-0.7, 0.2]
    # bin3[4] = 0.2
    if (abs(current_yaw_relative) < yaw_region*1.5):
        # bin3[5] = -(-yaw_region - current_orientation[2])/dt
        bin3[5] = -(-yaw_region - current_yaw_relative)/dt
        # bin3[5] = -(-yaw_region - current_yaw_relative)/dt - sm.base.tr2rpy(r.fkine(r.q, end=r.links[14]).A)[2]
        
    # print("bin3: ", bin3, "\n")
    
    # Ain = np.vstack([Ain, Ain2])
    # bin = np.hstack([bin, bin2])
    # Ain = np.vstack([Ain, Ain3])
    # bin = np.hstack([bin, bin3])
    Ain = np.vstack([Ain, Ain2, Ain3])
    bin = np.hstack([bin, bin2, bin3])
    
    # test = sm.base.tr2rpy(r.fkine(r.q).A)[2] - sm.base.tr2rpy(r.fkine(r.q, end=r.links[14]).A)[2]
    # print("cur: ", current_yaw_relative, " test: ", test)
    
    
    # need to fix the fact that this yaw is not without the base angle - i think i can just subtract it off
    
    
    
    # print("Ain: ", Ain.shape, " Ain2: ", Ain2.shape, " Ain3: ", Ain3.shape)
    # print("bin: ", bin.shape, " bin2: ", bin2.shape, " bin3: ", bin3.shape, "\n")
    
    
    
    # collision_jacobian2 = -r.jacobe(r.q, start=r.links[16] ,end=r.links[19])
    # # print("jacobe: ", r.jacobe(r.q), "\njacobe partial: ", collision_jacobian2)
    # min_collision2 = max(main_base.closest_point(upper_arm)[0], 0)
    # # min_collision2 = main_base.closest_point(upper_arm)[0]
    
    # Ain2_collision = np.zeros((r.n + 6, r.n + 6))
    # Bin2_collision = np.zeros(r.n + 6)
    # Ain2_collision[2:8, 2:4] = collision_jacobian2
    # Bin2_collision[2:8] = min_collision2
    
    # Ain = np.vstack([Ain, Ain2_collision])
    # bin = np.hstack([bin, Bin2_collision])
    
    # print("test: ", r.jacobe(r.q))
    # print("min distance: ", min_collision)
    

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
    
    # print("1: ", r.jacobm(r.q, start=r.links[17]))
    # print("2: ", r.jacobm(r.q, start=r.links[17]).reshape((r.n - 2,)))
    # print("3: ", r.jacobe(r.q))
    
    # print(θε)

    # The lower and upper bounds on the joint velocity and slack variable
    lb = -np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    ub = np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    
    
    
    # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)
    qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
    
    # print("matrix shit: ", Ain2 @ qd)
    qd = qd[: r.n] # extract the joint velocities (remove slack variables)
    # print("next predicted: ", (current_roll + ((r.jacob0(r.q)) @ qd * dt)[3]))
    
    # Aeq_roll = np.concatenate((r.jacobe(r.q)[3,:], [0, 0, 0, 1, 0, 0]))
    # # beq_roll = np.zeros(6)
    # current_roll = sm.base.tr2rpy(r.fkine(r.q).A)[0]
    # beq_roll = (0.7486725877128166 - current_roll)/dt
    # print("jacobe: ", r.jacobe(r.q))
    # print("jacobe3: ", r.jacobe(r.q)[3,:])
    # print("qd: ", qd)
    # print("A: ", Aeq_roll)
    # print("x: ", qd)
    # print("Ax: ", Aeq_roll @ qd)
    # print("b: ", beq_roll, "\n")
    # 0.753343905977778
    

    if et > 0.5:
        qd *= 0.7 / et
    else:
        qd *= 1.4
    
    # print("", (r.jacob0(r.q) @ qd) * dt)
    # print("next roll: ", current_roll + ((r.jacob0(r.q)) @ qd * dt)[3])
    # print("test roll: ", current_roll + ((r.jacobe(r.q)) @ qd * dt)[3], "\n")
    # print("actual next roll: ", sm.base.tr2rpy(r.fkine(r.q + qd * dt).A)[0], "\n")
    # global max_error
    # # error = abs(sm.base.tr2rpy(r.fkine(r.q + qd * dt).A)[0] - (current_roll + ((-r.jacobe(r.q) - r.jacob0(r.q)) @ qd * dt)[3]))
    # error = sm.base.tr2rpy(r.fkine(r.q + qd * dt).A)[0] - (current_roll + ((r.jacob0(r.q)) @ qd * dt)[3])
    # if (abs(error) > abs(max_error)):
    #     max_error = error
    #     print(max_error)
    # print(error)
    
    # et = 1
    # qd = np.zeros(8)

    if et < 0.02:
        return True, qd
    else:
        return False, qd


env = swift.Swift()
env.launch(realtime=True)
# env.launch(realtime=True, headless=True)
# env.launch()

ax_goal = sg.Axes(0.1)
env.add(ax_goal)

# frankie = rtb.models.Frankie()
# frankie.q = frankie.qr
# env.add(frankie)

robot = AMIGA()
robot.q = robot.qr
# env.add(robot, robot_alpha=0.5, collision_alpha=0.5)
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
ax_goal.v = np.array([0.0, 0.05, 0.01, 0.0, 0.0, 0.0])
# ax_goal.v = np.array([0.0, -0.187, 0.0, 0.0, 0.0, 0.0])

start = time.perf_counter()

old_target = ax_goal.T
counter = False
while not False:    
    # upper arm
    upper_arm = sg.Mesh(
        filename="C:\/Users/jjluh/Documents/Uni/Y4/FYP/reactive-holistic-controller/amiga_description/universal_robot/ur_description/meshes/ur10e/collision/upperarm.stl",
        color=[34, 143, 201],
        pose = robot.fkine(robot._q, end=robot.links[19]).A * sm.SE3.Rx(np.pi/2) * sm.SE3.Ry(-np.pi/2) * sm.SE3.Ty(0.1762)
    )
    # camera
    zed2 = sg.Cuboid(
        scale=[0.18, 0.05, 0.21],
        color=[34, 143, 201],
        pose = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0,0,0.05625) * sm.SE3.Ry(0.025)
    )
    # gripper
    gripper = sg.Cuboid(
        scale=[0.24, 0.25, 0.15], 
        color=[255, 143, 78],
        pose = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0, -0.12, 0.0105)
    )
    # base
    main_base = sg.Cuboid(
        scale=[0.66, 0.285, 0.5], 
        color=[100, 255, 78],
        pose = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(0,0,0.08)
    )
    # lower base
    lower_base = sg.Cuboid(
        scale=[0.95, 0.55, 0.4], 
        color=[100, 176, 139],
        pose = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(-0.03,0,0.02)
    )
    # env.add(upper_arm)
    # env.add(zed2)
    # env.add(gripper)
    # env.add(main_base)
    # env.add(lower_base)
    
    arrived, robot.qd = step_robot(robot,ax_goal.T, upper_arm, zed2, gripper, main_base, lower_base)
    
    
    iscollision = robot.links[21].iscollided(upper_arm) or robot.links[22].iscollided(upper_arm) # wrist links with upper arm
    if (iscollision):
        print("wrist with upper arm")
        
    iscollision |= upper_arm.iscollided(zed2) or upper_arm.iscollided(gripper) # gripper / camera with upper arm
    if (iscollision):
        print("gripper/camera with upper arm")
        
    iscollision |= robot.links[20].iscollided(zed2) or robot.links[20].iscollided(gripper) # gripper / camera with forearm
    if (iscollision):
        print("gripper / camera with forearm")
        
    iscollision |= upper_arm.iscollided(main_base) or upper_arm.iscollided(lower_base) or robot.links[20].iscollided(main_base) or robot.links[20].iscollided(lower_base) or zed2.iscollided(main_base) or zed2.iscollided(lower_base) or gripper.iscollided(main_base) or gripper.iscollided(lower_base) # base with other links
    
    
    # min_collision = min(robot.links[21].closest_point(upper_arm)[0] or robot.links[22].closest_point(upper_arm)[0],
    #                     upper_arm.closest_point(zed2)[0], upper_arm.closest_point(gripper)[0],
    #                     robot.links[20].closest_point(zed2)[0], robot.links[20].closest_point(gripper)[0],
    #                     upper_arm.closest_point(main_base)[0], upper_arm.closest_point(lower_base)[0],
    #                     robot.links[20].closest_point(main_base)[0], robot.links[20].closest_point(lower_base)[0],
    #                     zed2.closest_point(main_base)[0], zed2.closest_point(lower_base)[0],
    #                     gripper.closest_point(main_base)[0], gripper.closest_point(lower_base)[0])
    # print(min_collision)
    
    # print("closest: ", robot.links[20].closest_point(zed2))
    
    if (iscollision):
        print("base")
        env.add(upper_arm)
        env.add(zed2)
        env.add(gripper)
        env.add(main_base)
        env.add(lower_base)
        break
    
    env.step(dt)
    print("t: ", env.sim_time, "qd: ", robot.qd, "\n")
    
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
    
    # if (arrived):
    #     tmp = ax_goal.T
    #     tmp[0, 3] += 0.7
    #     # tmp[2, 3] -= 0.2
    #     if counter:
    #         tmp[1, 3] += 1.8
    #     else:
    #         tmp[1, 3] -= 1.2
    #     ax_goal.T = tmp
    #     counter = not counter
        
    # end = time.perf_counter()
    # print("Time elapsed: ", end-start)
    # start = time.perf_counter()

env.hold()