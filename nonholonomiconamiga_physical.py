import swift
import roboticstoolbox as rtb
import spatialgeometry as sg
import spatialmath as sm
import qpsolvers as qp
import numpy as np
import math

import rospy
import threading
import signal
import sys

from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import Twist
from tf.msg import tfMessage

from pathlib import Path

from amiga import AMIGA

# odom = np.zeros(3)
# pose_in_map = np.zeros(3)
odom = np.eye(4)
map_to_odom= np.eye(4)

arm_state = np.zeros(6)
move = False
quit = False
send_qd = np.zeros(8)
real_position = True
send_commands = False
ready = True
init = False
set_target = False

constraints = [0.6, 0.9, -0.2, 0.2, 0.3] # roll, pitch, yaw

ax_goal = sg.Axes(0.1)

bounding_ax0 = sg.Axes(0.1)
# bounding_ax1 = sg.Axes(0.1)
# bounding_ax2 = sg.Axes(0.1)
# bounding_ax3 = sg.Axes(0.1)
# bounding_ax4 = sg.Axes(0.1)
# bounding_ax5 = sg.Axes(0.1)
# bounding_ax6 = sg.Axes(0.1)
# bounding_ax7 = sg.Axes(0.1)

zed_pose = None

# cmd_vel_publisher = None
# joint_vel_publisher = None
# gripper_pos_publisher = None

def step_robot_no_base(r: rtb.ERobot, Tep):
    global constraints

    wTe = r.fkine(r.q)

    eTep = np.linalg.inv(wTe) @ Tep

    # Spatial error
    et = np.sum(np.abs(eTep[:3, -1]))
    # et = np.sum(np.abs(eTeplin[:3, -1]))

    # Gain term (lambda) for control minimisation
    Y = 0.01

    # Quadratic component of objective function
    Q = np.eye(r.n-2 + 6)

    # Joint velocity component of Q
    Q[: r.n-2, : r.n-2] *= Y
    # Q[:2, :2] *= 10.0 / et
    # if (et > 0.2):
    #     Q[:2, :2] *= 1.0 / (et - 0.2) # slow the base the closer we get to the target
    # else:
    #     Q[:2, :2] *= 1.0 / et + 1e4
    # Q[:2, :2] *= (1.0 / et + 1) # slow the base the closer we get to the target
    # Q[:2, :2] *= 1.0 / np.sqrt(et) # slow the base the closer we get to the target
    # Q[:2, :2] *= 1.0 / np.cbrt(et) # slow the base the closer we get to the target
    # print(et)

    # Slack component of Q
    Q[r.n-2 :, r.n-2 :] = (1.0 / et) * np.eye(6)

    v, _ = rtb.p_servo(wTe, Tep, 1.5)

    v[3:] *= 1.3
    # v[:3] *= 3.0
    
    # The equality contraints - ensure the end effector is moving in the correct path
    Aeq = np.c_[r.jacobe(r.q)[:,2:], np.eye(6)] # these slack variables allow for some error, the slack variables will compensate to make the problem feasible
    beq = v.reshape((6,))

    # The inequality constraints for joint limit avoidance
    Ain = np.zeros((r.n-2 + 6, r.n-2 + 6))
    bin = np.zeros(r.n-2 + 6)

    # The minimum angle (in radians) in which the joint is allowed to approach
    # to its limit
    ps = 0.1

    # The influence angle (in radians) in which the velocity damper
    # becomes active
    pi = 0.9

    # Form the joint limit velocity damper
    Aintmp, bintmp = r.joint_velocity_damper(ps, pi, r.n)
    Ain[:r.n-2,:r.n-2] = Aintmp[:r.n-2, :r.n-2]
    bin[:r.n-2] = bintmp[:r.n-2]
    
    current_orientation = sm.base.tr2rpy(r.fkine(r.q).A)
    current_yaw_relative = sm.base.tr2rpy(r.fkine(r.q, include_base=False).A)[2]
    
    
    
    # upper bound inequality constraints on end-effector orientation
    Ain2 = np.zeros((6, r.n + 6-2))
    
    bin2 = np.full(6, np.inf)
    
    Ain2[:, : r.n-2] = r.jacobe(r.q)[:,2:]
    
    yaw_region = constraints[4]
    bin2[3] = (constraints[1] - current_orientation[0])/dt
    bin2[4] = (constraints[3] - current_orientation[1])/dt
    # if (abs(current_yaw_relative) < yaw_region*1.5):
    #     bin2[5] = (yaw_region - current_yaw_relative)/dt
        
    # lower bound inequality constraints on end-effector orientation
    Ain3 = np.zeros((6, r.n-2 + 6))
    bin3 = np.full(6, np.inf)
    
    Ain3[:, : r.n-2] = -r.jacobe(r.q)[:,2:]
    
    bin3[3] = -(constraints[0] - current_orientation[0])/dt
    bin3[4] = -(constraints[2] - current_orientation[1])/dt
    # if (abs(current_yaw_relative) < yaw_region*1.5):
    #     bin3[5] = -(-yaw_region - current_yaw_relative)/dt    
    
    # add all the constraints
    Ain = np.vstack([Ain, Ain2, Ain3])
    bin = np.hstack([bin, bin2, bin3])

    # Linear component of objective function: the manipulability Jacobian - cost function uses c^Tx in cost function
    c = np.concatenate(
        (-r.jacobm(r.q, start=r.links[17]).reshape((r.n - 2,)), np.zeros(6))
    )
    # c *= np.power(et,2)
    # c = np.zeros(12)
    # Singular here is BAD - problem becomes unsolvable
    
    # c *= 20
    # c[3] = 0

    # Get base to face end-effector - changes rotational movement of the base to correct orientation
    # kε = 0.5
    # bTe = r.fkine(r.q, include_base=False).A
    # θε = math.atan2(bTe[1, -1], bTe[0, -1])
    # ε = kε * θε
    # c[0] = -ε

    # The lower and upper bounds on the joint velocity and slack variable
    lb = -np.r_[r.qdlim[2: r.n+2], 10 * np.ones(6)]
    ub = np.r_[r.qdlim[2: r.n+2], 10 * np.ones(6)]
    
    # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)
    qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
    
    
    # x = cp.Variable(len(c))
    # cpconstraints = [
    #     Ain @ x <= bin,
    #     Aeq @ x == beq,
    #     lb <= x,
    #     x <= ub
    # ]
    # prob = cp.Problem(cp.Minimize(0), cpconstraints)  # Pure feasibility problem
    # prob.solve()  # Verbose may show solver's infeasibility report
    # qd = x.value
    # if prob.status == "infeasible":
    #     print("Problem is infeasible due to combined constraints.")
    
    
    if qd is None:
        print("None")
        global move
        move=False
        qd = np.zeros(6)
        qd[0] = 0.1
    else:
        qd = qd[: r.n-2] # extract the joint velocities (remove slack variables)
    
    # qd, f, xu, iterations, lagrangian, iact = quadprog.solve_qp(Q, -c, Ain, bin, Aeq, beq, lb=lb, ub=ub)
    # print(f"Found: {qd}, {f}, {xu}, {iterations}, {lagrangian}, {iact}")

    qd = np.concatenate(([0,0], qd))
    
    if et > 0.5:
        qd *= 0.7 / et
    else:
        qd *= 1.4
    # print("et: ", et)
    if et < 0.04:
        return True, qd
    else:
        return False, qd


def step_robot(r: rtb.ERobot, Tep, dt):
    global constraints
    wTe = r.fkine(r.q)

    eTep = np.linalg.inv(wTe) @ Tep

    # Spatial error
    et = np.sum(np.abs(eTep[:3, -1]))
    # et = np.sum(np.abs(eTeplin[:3, -1]))

    # Gain term (lambda) for control minimisation
    Y = 0.01

    # Quadratic component of objective function
    Q = np.eye(r.n + 6)

    # Joint velocity component of Q - favour mobile base DOF when far, and arm when closer
    Q[: r.n, : r.n] *= Y
    # if (et > 0.05):
    #     Q[:2, :2] *= 1.0 / (et - 0.05) # slow the base the closer we get to the target
    # else:
    #     Q[:2, :2] *= 1.0 / et + 1e6
    Q[:2, :2] *= 300.0 / et

    # Slack component of Q
    Q[r.n :, r.n :] = (1.0 / et) * np.eye(6)

    v, _ = rtb.p_servo(wTe, Tep, 1.5)

    v[3:] *= 1.3 # emphasise angular error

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
    
    current_orientation = sm.base.tr2rpy(r.fkine(r.q).A)
    current_yaw_relative = sm.base.tr2rpy(r.fkine(r.q, include_base=False).A)[2]
    
    # upper bound inequality constraints on end-effector orientation
    Ain2 = np.zeros((6, r.n + 6))
    bin2 = np.full(6, np.inf)
    
    Ain2[: r.n, : r.n] = r.jacobe(r.q)
    
    yaw_region = constraints[4]
    bin2[3] = (constraints[1] - current_orientation[0])/dt
    bin2[4] = (constraints[3] - current_orientation[1])/dt
    if (abs(current_yaw_relative) < yaw_region*1.5):
        bin2[5] = (yaw_region - current_yaw_relative)/dt
        
    # lower bound inequality constraints on end-effector orientation
    Ain3 = np.zeros((6, r.n + 6))
    bin3 = np.full(6, np.inf)
    
    Ain3[: r.n, : r.n] = -r.jacobe(r.q)
    
    bin3[3] = -(constraints[0] - current_orientation[0])/dt
    bin3[4] = -(constraints[2] - current_orientation[1])/dt
    if (abs(current_yaw_relative) < yaw_region*1.5):
        bin3[5] = -(-yaw_region - current_yaw_relative)/dt
    
    # add all the constraints
    Ain = np.vstack([Ain, Ain2, Ain3])
    bin = np.hstack([bin, bin2, bin3])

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

    # The lower and upper bounds on the joint velocity and slack variable
    lb = -np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    ub = np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    
    # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)
    qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
    
    if qd is None:
        # print("None")
        qd = np.zeros(8)
        qd[0] = 0.1
    else:
        qd = qd[: r.n] # extract the joint velocities (remove slack variables)
    

    if et > 0.5:
        qd *= 0.7 / et
    else:
        qd *= 1.4
    # print("et: ", et)
    if et < 0.04:
        return True, qd/5
    else:
        return False, qd/5

def inStartPosition(robot):
    # current_orientation = sm.base.tr2rpy(robot.fkine(robot.q).A)
    # if (constraints[0] <= current_orientation[0] <= constraints[1]) and (constraints[2] <= current_orientation[1] <= constraints[3]):
    # if np.abs(current_orientation[0] - (constraints[0] + constraints[1])/2) < 1e-2 and np.abs(current_orientation[1] - (constraints[2] + constraints[3])/2) < 1e-2:
    if np.abs(np.sum(np.abs(robot.qr) - np.abs(robot.q))) < 1e-2:
        return True
    else:
        return False

def moveToStartPosition(robot):
    # global move, quit, send_qd, real_position, send_commands
    global ready, init
    if not inStartPosition(robot):
        return np.clip(robot.qr - robot.q, -0.1, 0.1)
        # env.step(dt)
    else:
        ready = True
        init = False
        return np.zeros(8)

def controller():
    global odom, arm_state, ax_goal, move, real_position, init, map_to_odom, set_target


    env = swift.Swift()
    env.launch(realtime=False)
    # env.launch(realtime=True, headless=True)
    # env.launch()

    env.add(ax_goal)

    temp_ax = sg.Axes(0.1)
    env.add(temp_ax)

    env.add(bounding_ax0)
    # env.add(bounding_ax1)
    # env.add(bounding_ax2)
    # env.add(bounding_ax3)
    # env.add(bounding_ax4)
    # env.add(bounding_ax5)
    # env.add(bounding_ax6)
    # env.add(bounding_ax7)

    robot = AMIGA()
    robot.q = robot.qr
    # env.add(robot, robot_alpha=0.5, collision_alpha=0.5)
    env.add(robot)

    #print(robot)

    arrived = False
    dt = 0.025

    # Behind
    env.set_camera_pose([-2, 3, 0.7], [-2, 0.0, 0.5])
    wTep = robot.fkine(robot.qr) * sm.SE3.Rz(np.pi)
    wTep.A[:3, :3] = np.diag([-1, 1, -1])
    wTep.A[0, -1] -= 4.0
    wTep.A[2, -1] -= 0.25
    wTep = wTep * sm.SE3.Rx(-np.pi/2 - 0.7361725877128066)
    ax_goal.T = wTep
    env.step()

    # Make the target move, set its velocity
    # ax_goal.v = np.array([0.0, 0.05, 0.01, 0.0, 0.0, 0.0])
    # ax_goal.v = np.array([0.0, -0.187, 0.0, 0.0, 0.0, 0.0])


    file_path = Path().absolute()
    # upper arm
    upper_arm = sg.Mesh(
        filename= str(file_path / "amiga_description/universal_robot/ur_description/meshes/ur10e/collision/upperarm.stl"),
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

    old_target = ax_goal.T
    # counter = False

    while not quit:
        if (real_position):
            # update robot position to physical position
            # physical_base_position = sm.base.rpy2tr(0, 0, odom[2])
            # physical_base_position[:3,-1] = [odom[0], odom[1], 0]
            # print("setting")
            physical_base_position = map_to_odom @ odom
            # print("set physical position: ", physical_base_position)
            robot._T = physical_base_position

            robot.q[2:] = arm_state

        global zed_pose
        zed_pose = (robot.fkine(robot.q, end=robot.links[25]).A * sm.SE3(0, 0, 0.14)) @ sm.base.rpy2tr(0,np.pi/10,-np.pi/2)


        # target 0.08 above aruco
        tpos = ax_goal.T[0:3,-1]
        if (set_target):
            tpos = bounding_ax0.T[:3,-1] + [0,0,0.065]
    
        pos = robot.fkine(robot._q, end=robot.links[23]).A[0:3,-1]
        
        base_pos = robot.fkine(robot._q, end=robot.links[14]).A[0:3,-1]
        
        # only update this after a change in position of the target
        if any(tpos != old_target[0:3,-1]):
            d = tpos - pos
            d1 = tpos - base_pos
            new_roll = sm.base.tr2rpy(ax_goal.T)[0]
            new_pitch = np.clip(np.arctan2(-d[2], np.sqrt(d[0]**2 + d[1]**2)), constraints[2], constraints[3])
            # new_pitch = sm.base.tr2rpy(ax_goal.T)[1]
            new_yaw = np.arctan2(d1[1], d1[0])
            # new_yaw = np.arctan2(d[1], d[0])

            new_T = sm.base.rpy2tr(new_roll, new_pitch, new_yaw)
            new_T[0:3,-1] = tpos
            ax_goal.T = new_T
            
            old_target = ax_goal.T
            
            print("\nNew target: ", ax_goal.T)
        else:
            d1 = tpos - base_pos
            torientation = sm.base.tr2rpy(ax_goal.T)
            base_orientation = sm.base.tr2rpy(robot.fkine(robot._q, end=robot.links[14]).A)
            current_orientation = sm.base.tr2rpy(robot.fkine(robot._q, start=robot.links[22], end=robot.links[23]).A)
            wrist_pos = robot.fkine(robot._q, end=robot.links[22]).A[0:3,-1]
            d2 = tpos - wrist_pos
            # make go from 22 to target (YAW)
            new_yaw = np.arctan2(d1[1], d1[0])
            
            # print(new_yaw)
            # if (current_orientation[2] - np.pi/2) <= -np.pi:
            #     current_yaw = (current_orientation[2] - np.pi/2) + 2*np.pi
            # else:
            #     current_yaw = (current_orientation[2] - np.pi/2)
                
            # if abs(base_orientation[2] - new_yaw) < constraints[4]:
            #     # new_T = sm.base.rpy2tr(torientation[0], torientation[1], current_yaw)
            #     new_T = sm.base.rpy2tr(torientation[0], torientation[1], np.arctan2(d2[1], d2[0]))
            # else:
            # print(f"\t{(current_orientation[2] - np.pi/2)}")
            new_T = sm.base.rpy2tr(torientation[0], torientation[1], new_yaw)
                
            # print(f"New yaw: {new_yaw}, current_yaw: {current_yaw}")
            new_T[0:3,-1] = tpos
            ax_goal.T = new_T
            
            old_target = ax_goal.T
            
            # print("\nNew target: ", ax_goal.T)


# [ 0.          0.          1.38983107 -1.04834493  1.16104299 -0.11148711
#  1.37299335  0.80798924]

# [ 0.          0.          1.37864935 -1.03772481  1.18356592 -0.17217048
#   1.38186204  0.81170958]
# [[ 0.3823394   0.92402196  0.         -1.43792316]
#  [-0.92402196  0.3823394   0.         -1.9532973 ]
#  [ 0.          0.          1.          0.        ]
#  [ 0.          0.          0.          1.        ]]
# target 0 0 1

        # print("still running")
        # arrived, robot.qd = step_robot(robot,ax_goal.T)
        if move and ((ready and real_position) or not real_position):
            # wTeBase = robot.fkine(robot.q, end=robot.links[14])
            # eTepBase = np.linalg.inv(wTeBase) @ ax_goal.T
            # etBase = np.sum(np.abs(eTepBase[:3, -1]))
        
            # if (etBase > 1.8):
            # print(robot.q)
            # print(robot._T)
            arrived, qd = step_robot(robot,ax_goal.T, dt)
            # else:
            #     arrived, qd = step_robot_no_base(robot,ax_goal.T, dt)
            #     qd = np.concatenate(([0,0], qd))
        else:
            qd = np.zeros(8)
        # ['-1.58', '-3', '0.71']
        
        # print(f"qd: {qd}")
        
        if (arrived):
            qd = np.zeros(8)
            # print("ARRIVED")
        
        if not real_position:
            robot.qd = qd
        
        if real_position and init:
            qd = moveToStartPosition(robot)
            if np.array_equal(qd, np.zeros(8)):
                print("Robot is in start position")
        
        # Reset bases
        base_new = robot.fkine(robot._q, start=robot.links[14], end=robot.links[15])
        robot._T = base_new.A
        robot.q[:2] = 0
        
        # update transform of objects for collision detections    
        upper_arm.T = robot.fkine(robot._q, end=robot.links[19]).A * sm.SE3.Rx(np.pi/2) * sm.SE3.Ry(-np.pi/2) * sm.SE3.Ty(0.1762)
        zed2.T = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0,0,0.05625) * sm.SE3.Ry(0.025)
        gripper.T = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0, -0.12, 0.0105)
        main_base.T = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(0,0,0.08)
        lower_base.T = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(-0.03,0,0.02)
        
        # perform collision detection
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
        
        if (iscollision):
            print("base")
            env.add(upper_arm)
            env.add(zed2)
            env.add(gripper)
            env.add(main_base)
            env.add(lower_base)
            qd = np.zeros(8)
            move = False

        env.step(dt)
        # print("t: ", env.sim_time, "qd: ", robot.qd, "\n")

        global send_qd
        global send_commands
        if send_commands:
            send_qd = qd
        else:
            send_qd = np.zeros(8)

    # sys.exit(0)
    # env.hold()

def callback_tf(msg):
    """Callback function to receive ROS messages."""
    # global pose_in_map

    # for transform in msg.transforms:
    #     if transform.header.frame_id == "map" and transform.child_frame_id == "odom":
    #         pose_in_map[0] = transform.transform.translation.x
    #         pose_in_map[1] = transform.transform.translation.y

    #         orientation = transform.transform.rotation
    #         pose_in_map[2] = np.arctan2(2.0 * (orientation.z * orientation.w + orientation.x * orientation.y) , - 1.0 + 2.0 * (orientation.w * orientation.w + orientation.x * orientation.x))
    #         return
    
    global map_to_odom

    for transform in msg.transforms:
        if transform.header.frame_id == "map" and transform.child_frame_id == "odom":
            map_to_odom_translation = [transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z]

            rotation = sm.UnitQuaternion(transform.transform.rotation.w, (transform.transform.rotation.x, transform.transform.rotation.y, transform.transform.rotation.z)).R
            map_to_odom_rotation = np.eye(4)
            map_to_odom_rotation[:3,:3] = rotation

            map_to_odom_rotation[:3,-1] = map_to_odom_translation

            map_to_odom = map_to_odom_rotation
            return

def callback_odom(msg):
    """Callback function to receive ROS messages."""
    global odom
    # odom[0] = msg.pose.pose.position.x
    # odom[1] = msg.pose.pose.position.y

    orientation = msg.pose.pose.orientation
    # odom[2] = np.arctan2(2.0 * (orientation.z * orientation.w + orientation.x * orientation.y) , - 1.0 + 2.0 * (orientation.w * orientation.w + orientation.x * orientation.x))

    odom = sm.base.rpy2tr(0,0,np.arctan2(2.0 * (orientation.z * orientation.w + orientation.x * orientation.y) , - 1.0 + 2.0 * (orientation.w * orientation.w + orientation.x * orientation.x)))
    odom[:2,-1] = [msg.pose.pose.position.x, msg.pose.pose.position.y]


    # rospy.loginfo(f"Received: {msg.pose.pose.position.x}, {msg.pose.pose.position.y}, {msg.pose.pose.orientation.z}")

def callback_arm(msg):
    global arm_state
    # print(f"Received: {msg.position}")
    # arm_state = msg.position
    arm_state = [msg.position[2], msg.position[1], msg.position[0], msg.position[3], msg.position[4], msg.position[5]]
    
def callback_zed(msg):
    global bounding_ax0
    # global bounding_ax1
    # global bounding_ax2
    # global bounding_ax3
    # global bounding_ax4
    # global bounding_ax5
    # global bounding_ax6
    # global bounding_ax7
    global zed_pose
    
    

    if zed_pose is not None and not np.isnan(msg.data).any():
        # bounding_ax0.T = fkine.A * sm.SE3(msg.data[0:3])
        # bounding_ax1.T = fkine.A * sm.SE3(msg.data[3:6])
        # bounding_ax2.T = fkine.A * sm.SE3(msg.data[6:9])
        # bounding_ax3.T = fkine.A * sm.SE3(msg.data[9:12])
        # bounding_ax4.T = fkine.A * sm.SE3(msg.data[12:15])
        # bounding_ax5.T = fkine.A * sm.SE3(msg.data[15:18])
        # bounding_ax6.T = fkine.A * sm.SE3(msg.data[18:21])
        # bounding_ax7.T = fkine.A * sm.SE3(msg.data[21:24])
        
        bounding_ax0.T = zed_pose * sm.SE3(msg.data)
        # bounding_ax0.T = sm.SE3(0,0,2) * sm.SE3(msg.data)



def get_user_input():
    global ax_goal, move, quit, real_position, send_commands, init, set_target
    while True:
        user_command = input("Command: ").split()
        if len(user_command) == 3:
            command_values = [float(c) for c in user_command]
            tmp = ax_goal.T
            tmp[0:3, 3] = command_values
            ax_goal.T = tmp
            print(f"New T: {ax_goal.T}")
        else:
            if len(user_command) == 1:
                if (user_command[0] == "go"):
                    print("GO")
                    move = True
                elif (user_command[0] == 'q'):
                    print("QUIT")
                    quit=True
                elif (user_command[0] == 'r'):
                    real_position=True
                    send_commands=True
                elif (user_command[0] == 's'):
                    real_position=False
                    send_commands=False
                elif (user_command[0] == "stop"):
                    move = False
                elif (user_command[0] == "init"):
                    init = True
                    ready = False
                elif (user_command[0] == "set_target"):
                    set_target = True
                elif (user_command[0] == "unset_target"):
                    set_target = False
        print(f"User input: {user_command}")


# Behaviour tree - go to a position between target and origin
# When base start to go back, stop - might change throughout path so only when et < certain value. Maybe instead when the robot passes the target in direction of movement
# Keep base still, move arm to target (+0.08)
# Grasp

def main():
    """Main function to initialize ROS and start the threads."""
    rospy.init_node('anonymous_node', anonymous=True)
    rospy.Subscriber("/rtabmap/odom", Odometry, callback_odom)
    rospy.Subscriber("/tf", tfMessage, callback_tf)
    rospy.Subscriber("/joint_states/arm", JointState, callback_arm)
    # rospy.Subscriber("/zed/bounding_box", Float64MultiArray, callback_zed)
    rospy.Subscriber("/zed/position", Float64MultiArray, callback_zed)

    # Create publishers.  These should be created *once* here in main.
    # global cmd_vel_publisher
    # global joint_vel_publisher
    # global gripper_pos_publisher
    cmd_vel_publisher = rospy.Publisher('cmd_vel', Twist, queue_size=10)
    joint_vel_publisher = rospy.Publisher('/joint_group_vel_controller/command', Float64MultiArray, queue_size=10)
    # gripper_pos_publisher = rospy.Publisher('/robotiq_3f_gripper_modbus_tcp_node/robotiq_3f_hand_simple_controller/command', Float64MultiArray, queue_size=10)

    rate = rospy.Rate(20)

    # Create and start the thread for your infinite loop
    thread = threading.Thread(target=controller)
    thread.daemon = True  # Allow the main program to exit even if the thread is running
    thread.start()

    input_thread = threading.Thread(target=get_user_input)
    input_thread.daemon = True  # Make the thread exit when the main program exits.
    input_thread.start()

    # Keep the main thread alive to allow the subscriber to receive messages
    # rospy.spin()

    global send_qd, quit

    while True:
        # print("main still going")
        # command_array = Float64MultiArray()
        # command_array.data = [0.0, 0.0, 0.0]
        # gripper_pos_publisher.publish(command_array)

        if not quit:
            twist_msg = Twist()
            # twist_msg.linear.x = np.clip(send_qd[1] * (np.power(np.e,-100 * abs(send_qd[1]))+1),-1,1)
            # twist_msg.angular.z = np.clip(send_qd[0] * (2*np.power(np.e,-100 * abs(send_qd[0]))+1),-1,1)
            if (np.sign(send_qd[1]) == 1):
                twist_msg.linear.x = np.clip(send_qd[1], 0.004, 1)
            elif (abs(send_qd[1]) < 1e-3):
                twist_msg.linear.x = 0
            else:
                twist_msg.linear.x = np.clip(send_qd[1], -1, -0.004)
            
            if (np.sign(send_qd[0]) == 1):
                twist_msg.angular.z = np.clip(send_qd[0], 0.01, 1)
            elif (abs(send_qd[0]) < 1e-3):
                twist_msg.angular.z = 0
            else:
                twist_msg.angular.z = np.clip(send_qd[0], -1, -0.01)

            cmd_vel_publisher.publish(twist_msg)

            velocity_array = Float64MultiArray()
            velocity_array.data = send_qd[2:]
            joint_vel_publisher.publish(velocity_array)
        else:
            twist_msg_zeros = Twist()
            twist_msg_zeros.linear.x = 0.0
            twist_msg_zeros.angular.z = 0.0
            cmd_vel_publisher.publish(twist_msg_zeros)

            velocity_array = Float64MultiArray()
            velocity_array.data = np.zeros(6)
            joint_vel_publisher.publish(velocity_array)
            break

        rate.sleep()
            

def signal_handler(sig, frame):
    print("User killed program")
    global move
    global quit
    move = False
    quit = True

if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal_handler)
    main()
