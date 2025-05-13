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

from pathlib import Path

from amiga import AMIGA

odom = np.zeros(3)
arm_state = np.zeros(6)
move = False
quit = False
send_qd = np.zeros(8)
real_position = True
send_commands = False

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

def step_robot(r: rtb.ERobot, Tep , dt):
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
    
    current_orientation = sm.base.tr2rpy(r.fkine(r.q).A)
    current_yaw_relative = sm.base.tr2rpy(r.fkine(r.q, include_base=False).A)[2]
    
    # upper bound inequality constraints on end-effector orientation
    Ain2 = np.zeros((6, r.n + 6))
    bin2 = np.full(6, np.inf)
    
    Ain2[: r.n, : r.n] = r.jacobe(r.q)
    
    yaw_region = 0.3
    bin2[3] = (0.85 - current_orientation[0])/dt
    bin2[4] = (0.1 - current_orientation[1])/dt
    if (abs(current_yaw_relative) < yaw_region*1.5):
        bin2[5] = (yaw_region - current_yaw_relative)/dt
        
    # lower bound inequality constraints on end-effector orientation
    Ain3 = np.zeros((6, r.n + 6))
    bin3 = np.full(6, np.inf)
    
    Ain3[: r.n, : r.n] = -r.jacobe(r.q)
    
    bin3[3] = -(0.65 - current_orientation[0])/dt
    bin3[4] = -(-0.1 - current_orientation[1])/dt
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


def controller():
    global odom
    global arm_state
    global ax_goal
    global move
    global real_position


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
    wTep = robot.fkine(robot.q) * sm.SE3.Rz(np.pi)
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
            physical_base_position = sm.base.rpy2tr(0, 0, odom[2])
            # physical_base_position = sm.base.rpy2tr(0, 0, 0)
            physical_base_position[:3,-1] = [odom[0], odom[1], 0]
            robot._T = physical_base_position

            robot.q[2:] = arm_state

        global zed_pose
        zed_pose = (robot.fkine(robot.q, end=robot.links[25]).A * sm.SE3(0, 0, 0.14)) @ sm.base.rpy2tr(0,np.pi/10,-np.pi/2)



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
            
            print("\nNew target: ", ax_goal.T)




        # print("still running")
        # arrived, robot.qd = step_robot(robot,ax_goal.T)
        if move:
            arrived, qd = step_robot(robot,ax_goal.T, dt)
            if not real_position:
                robot.qd = qd
        else:
            qd = np.zeros(8)
        
        # print(f"qd: {qd}")
        
        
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
        
        if (arrived):
            print("ARRIVED")

    # sys.exit(0)
    # env.hold()

def callback_odom(msg):
    """Callback function to receive ROS messages."""
    global odom
    odom[0] = msg.pose.pose.position.x
    odom[1] = msg.pose.pose.position.y

    orientation = msg.pose.pose.orientation
    odom[2] = np.arctan2(2.0 * (orientation.z * orientation.w + orientation.x * orientation.y) , - 1.0 + 2.0 * (orientation.w * orientation.w + orientation.x * orientation.x))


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
    global ax_goal
    global move
    global quit
    global real_position
    global send_commands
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
        print(f"User input: {user_command}")

def main():
    """Main function to initialize ROS and start the threads."""
    rospy.init_node('anonymous_node', anonymous=True)
    rospy.Subscriber("/rtabmap/odom", Odometry, callback_odom)
    rospy.Subscriber("/joint_states/arm", JointState, callback_arm)
    # rospy.Subscriber("/zed/bounding_box", Float64MultiArray, callback_zed)
    rospy.Subscriber("/zed/position", Float64MultiArray, callback_zed)

    # Create publishers.  These should be created *once* here in main.
    # global cmd_vel_publisher
    # global joint_vel_publisher
    # global gripper_pos_publisher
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

    # Keep the main thread alive to allow the subscriber to receive messages
    # rospy.spin()

    global send_qd
    global quit

    while True:
        # print("main still going")
        command_array = Float64MultiArray()
        command_array.data = [0.0, 0.0, 0.0]
        gripper_pos_publisher.publish(command_array)

        if not quit:
            # twist_msg = Twist()
            # twist_msg.linear.x = np.clip(send_qd[1] * (np.power(np.e,-100 * abs(send_qd[1]))+1),-1,1)
            # twist_msg.angular.z = np.clip(send_qd[0] * (2*np.power(np.e,-100 * abs(send_qd[0]))+1),-1,1)
            # cmd_vel_publisher.publish(twist_msg)

            # velocity_array = Float64MultiArray()
            # velocity_array.data = send_qd[2:]
            # joint_vel_publisher.publish(velocity_array)
            ...
        else:
            # twist_msg_zeros = Twist()
            # twist_msg_zeros.linear.x = 0.0
            # twist_msg_zeros.angular.z = 0.0
            # cmd_vel_publisher.publish(twist_msg_zeros)

            # velocity_array = Float64MultiArray()
            # velocity_array.data = np.zeros(6)
            # joint_vel_publisher.publish(velocity_array)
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
