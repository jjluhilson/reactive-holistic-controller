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
import time

import json
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from std_msgs.msg import String
from robotiq_3f_gripper_articulated_msgs.msg import Robotiq3FGripperRobotInput
from geometry_msgs.msg import Twist
from tf.msg import tfMessage

from pathlib import Path

from amiga import AMIGA

robot = AMIGA()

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
target = '1'
send_gripper = 0.0
grabbed = False
return_pos = np.zeros(3)

constraints = [0.6, 0.9, -0.2, 0.2, 0.85] # roll, pitch, yaw

ax_goal = sg.Axes(0.1)

bounding_ax0 = sg.Axes(0.1)

zed_pose = None
markers = None

def step_robot_no_base(r: rtb.ERobot, Tep, dt):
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
        
    # lower bound inequality constraints on end-effector orientation
    Ain3 = np.zeros((6, r.n-2 + 6))
    bin3 = np.full(6, np.inf)
    
    Ain3[:, : r.n-2] = -r.jacobe(r.q)[:,2:]
    
    bin3[3] = -(constraints[0] - current_orientation[0])/dt
    bin3[4] = -(constraints[2] - current_orientation[1])/dt  
    
    # add all the constraints
    Ain = np.vstack([Ain, Ain2, Ain3])
    bin = np.hstack([bin, bin2, bin3])

    # Linear component of objective function: the manipulability Jacobian - cost function uses c^Tx in cost function
    c = np.concatenate(
        (-r.jacobm(r.q, start=r.links[17]).reshape((r.n - 2,)), np.zeros(6))
    )

    # The lower and upper bounds on the joint velocity and slack variable
    lb = -np.r_[r.qdlim[2: r.n+2], 10 * np.ones(6)]
    ub = np.r_[r.qdlim[2: r.n+2], 10 * np.ones(6)]
    
    # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)
    qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
    
    
    if qd is None:
        print("None")
        global move
        move=False
        qd = np.zeros(6)
        qd[0] = 0.1
    else:
        qd = qd[: r.n-2] # extract the joint velocities (remove slack variables)

    qd = np.concatenate(([0,0], qd))
    
    if et > 0.5:
        qd *= 0.5 / et
    
    qd = qd / 2 # scaling for physical system
    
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
    # Q[:2, :2] *= 300.0 / et
    Q[0, 0] *= 1.0 / et
    Q[1, 1] *= 300.0 / et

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
        qd *= 0.5 / et
    
    qd = qd / 2 # scaling for physical system
    
    if et < 0.04:
        return True, qd
    else:
        return False, qd

def inStartPosition(robot):
    if np.abs(np.sum(np.abs(robot.qr - robot.q))) < 1e-2:
        return True
    else:
        return False
    
def grab():
    global send_gripper, init, set_target, ready, grabbed, target
    send_gripper = 2.0
    time.sleep(2)
    init = True
    ready = False
    target = '2'
    # set_target = False
    grabbed = True
    
def release():
    global send_gripper, grabbed, init, ready
    send_gripper = 0.0
    time.sleep(2)
    grabbed = False
    init = True
    ready = False
    move = False

def moveToStartPosition(robot):
    global ready, init
    if not inStartPosition(robot):
        return np.clip(robot.qr - robot.q, -0.1, 0.1)
    else:
        ready = True
        init = False
        return np.zeros(8)

def controller():
    global odom, arm_state, ax_goal, move, real_position, init, map_to_odom, set_target, robot, return_pos, grabbed, zed_pose, markers


    env = swift.Swift()
    env.launch(realtime=False)

    env.add(ax_goal)

    temp_ax = sg.Axes(0.1)
    env.add(temp_ax)

    env.add(bounding_ax0)

    # robot = AMIGA()
    robot.q = robot.qr
    env.add(robot)

    # print(robot)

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

    while not quit:
        if (real_position):
            physical_base_position = map_to_odom @ odom
            robot._T = physical_base_position

            robot.q[2:] = arm_state

        # zed_pose = (robot.fkine(robot.q, end=robot.links[25]).A * sm.SE3(0, 0, 0.14)) @ sm.base.rpy2tr(0,np.pi/10,-np.pi/2)
        zed_pose = robot.fkine(robot.q, end=robot.grippers[0].links[4]) # zed2_left_camera_frame

        tpos = ax_goal.T[0:3,-1]
        if (set_target and target and markers is not None):
            # tpos = bounding_ax0.T[:3,-1] + [0,0,0.066]
            if target in markers:
                target_pose = zed_pose * sm.SE3(markers[target])
                if not grabbed:
                    tpos = target_pose.A[:3,-1] + [0,0,0.066]
                elif grabbed:
                    tpos = target_pose.A[:3,-1] + [0,0,0.08]
                # print("new tpos: ", tpos)
        if (arrived and grabbed):
            tpos = return_pos
    
        pos = robot.fkine(robot._q, end=robot.links[23]).A[0:3,-1]
        
        base_pos = robot.fkine(robot._q, end=robot.links[14]).A[0:3,-1]
        
        # only update this after a change in position of the target
        if any(tpos != old_target[0:3,-1]):
            d = tpos - pos
            d1 = tpos - base_pos
            new_roll = sm.base.tr2rpy(ax_goal.T)[0]
            new_pitch = np.clip(np.arctan2(-d[2], np.sqrt(d[0]**2 + d[1]**2)), constraints[2], constraints[3])
            new_yaw = np.arctan2(d1[1], d1[0])

            new_T = sm.base.rpy2tr(new_roll, new_pitch, new_yaw)
            new_T[0:3,-1] = tpos
            ax_goal.T = new_T
            
            old_target = ax_goal.T
            
            # print("\nNew target: ", ax_goal.T)
        else:
            d1 = tpos - base_pos
            torientation = sm.base.tr2rpy(ax_goal.T)
            new_yaw = np.arctan2(d1[1], d1[0])
            new_T = sm.base.rpy2tr(torientation[0], torientation[1], new_yaw)
                
            new_T[0:3,-1] = tpos
            ax_goal.T = new_T
            
            old_target = ax_goal.T

        if move and ((ready and real_position) or not real_position):
            arrived, qd = step_robot(robot,ax_goal.T, dt)
        else:
            arrived = False
            qd = np.zeros(8)
        
        if (arrived):
            qd = np.zeros(8)
        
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

        global send_qd
        global send_commands
        if send_commands:
            send_qd = qd
        else:
            send_qd = np.zeros(8)
        if (arrived and ready and grabbed):
            release()
        elif (arrived and not grabbed and set_target):
            grab()

def callback_tf(msg):
    """Callback function to receive ROS messages."""
    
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

    orientation = msg.pose.pose.orientation

    odom = sm.base.rpy2tr(0,0,np.arctan2(2.0 * (orientation.z * orientation.w + orientation.x * orientation.y) , - 1.0 + 2.0 * (orientation.w * orientation.w + orientation.x * orientation.x)))
    odom[:2,-1] = [msg.pose.pose.position.x, msg.pose.pose.position.y]

def callback_arm(msg):
    global arm_state
    arm_state = [msg.position[2], msg.position[1], msg.position[0], msg.position[3], msg.position[4], msg.position[5]]
    
def callback_gripper(msg):
    # print("msg: ", msg.gSTA)
    if (msg.gSTA == 0x00):
        print("in progress")
    elif (msg.gSTA == 0x03):
        print("Successful move")
    elif (msg.gSTA == 0x01):
        print("partially blocked move")
    elif (msg.gSTA == 0x02):
        print("fully blocked move")

def callback_zed(msg):
    global bounding_ax0, zed_pose
    global markers

    markers = json.loads(msg.data) # loads markers in in dictionary form

def get_user_input():
    global ax_goal, move, quit, real_position, send_commands, init, set_target, robot, return_pos, target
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
                elif (user_command[0] == "pick"):
                    set_target = True
                    target = '1'
                    return_pos = robot.fkine(robot.q, end=robot.links[14]).A[:3,-1]
                    # return_pos = [-1, -0.3, 1]
                    return_pos[2] = robot.fkine(robot.q).A[2,-1]

        print(f"User input: {user_command}")

def main():
    """Main function to initialize ROS and start the threads."""
    rospy.init_node('controller_node', anonymous=True)
    rospy.Subscriber("/rtabmap/odom", Odometry, callback_odom)
    rospy.Subscriber("/tf", tfMessage, callback_tf)
    rospy.Subscriber("/joint_states/arm", JointState, callback_arm)
    rospy.Subscriber("/robotiq_3f_gripper_modbus_tcp_node/input", Robotiq3FGripperRobotInput, callback_gripper)
    rospy.Subscriber("/zed/position", String, callback_zed)

    # Create publishers.  These should be created *once* here in main.
    cmd_vel_publisher = rospy.Publisher('cmd_vel', Twist, queue_size=10)
    joint_vel_publisher = rospy.Publisher('/joint_group_vel_controller/command', Float64MultiArray, queue_size=10)
    gripper_pos_publisher = rospy.Publisher('/robotiq_3f_gripper_modbus_tcp_node/robotiq_3f_hand_simple_controller/command', Float64MultiArray, queue_size=10)

    rate = rospy.Rate(20)

    # Create and start the thread for your infinite loop
    thread = threading.Thread(target=controller)
    thread.daemon = True  # Allow the main program to exit even if the thread is running
    thread.start()

    input_thread = threading.Thread(target=get_user_input)
    input_thread.daemon = True  # Make the thread exit when the main program exits.
    input_thread.start()

    global send_qd, send_gripper, quit

    cmd_vel_min = [0.02, 0.01] # 0.01, 0.008

    while True:
        # command_array = Float64MultiArray()
        # command_array.data = np.full(3, send_gripper)
        # gripper_pos_publisher.publish(command_array)

        if not quit:
            twist_msg = Twist()
            # twist_msg.linear.x = np.clip(send_qd[1] * (np.power(np.e,-100 * abs(send_qd[1]))+1),-1,1)
            # twist_msg.angular.z = np.clip(send_qd[0] * (2*np.power(np.e,-100 * abs(send_qd[0]))+1),-1,1)
            if (np.sign(send_qd[1]) == 1):
                twist_msg.linear.x = np.clip(send_qd[1], cmd_vel_min[1], 1)
            elif (abs(send_qd[1]) < 1e-3):
                twist_msg.linear.x = 0
            else:
                twist_msg.linear.x = np.clip(send_qd[1], -1, -cmd_vel_min[1])
            
            if (np.sign(send_qd[0]) == 1):
                twist_msg.angular.z = np.clip(send_qd[0], cmd_vel_min[0], 1)
            elif (abs(send_qd[0]) < 1e-3):
                twist_msg.angular.z = 0
            else:
                twist_msg.angular.z = np.clip(send_qd[0], -1, -cmd_vel_min[0])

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
