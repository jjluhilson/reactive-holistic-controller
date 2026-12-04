from controller import Controller
from amiga import AMIGA

import threading
import time
import spatialmath as sm

import numpy as np
import rospy

import json
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from std_msgs.msg import String
from robotiq_3f_gripper_articulated_msgs.msg import Robotiq3FGripperRobotInput
from geometry_msgs.msg import Twist
from tf.msg import tfMessage

robot = AMIGA()
controller = Controller(robot, realtime=False, headless=True)

map_to_odom_ = np.eye(4)
odom_ = np.eye(4)
arm_state = robot.qr[2:]

send_qd = np.zeros(8)

def callback_tf(msg):
    """Callback function to receive ROS messages."""

    for transform in msg.transforms:
        if transform.header.frame_id == "map" and transform.child_frame_id == "odom":
            map_to_odom_translation = [transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z]

            rotation = sm.UnitQuaternion(transform.transform.rotation.w, (transform.transform.rotation.x, transform.transform.rotation.y, transform.transform.rotation.z)).R
            map_to_odom = np.eye(4)
            map_to_odom[:3,:3] = rotation

            map_to_odom[:3,-1] = map_to_odom_translation

            global map_to_odom_
            map_to_odom_ = map_to_odom
            return

def callback_odom(msg,):
    """Callback function to receive ROS messages."""

    orientation = msg.pose.pose.orientation

    odom = sm.base.rpy2tr(0,0,np.arctan2(2.0 * (orientation.z * orientation.w + orientation.x * orientation.y) , - 1.0 + 2.0 * (orientation.w * orientation.w + orientation.x * orientation.x)))
    odom[:2,-1] = [msg.pose.pose.position.x, msg.pose.pose.position.y]
    
    global odom_
    odom_ = odom

def callback_arm(msg):
    global arm_state
    arm_state = [msg.position[2], msg.position[1], msg.position[0], msg.position[3], msg.position[4], msg.position[5]]

def control_loop(joint_vel_publisher):
        
    # Update position to match the physical robot's position
    global map_to_odom_
    global odom_
    global arm_state
    physical_base_position = map_to_odom_ @ odom_
    robot._T = physical_base_position
    robot.q[2:] = arm_state

    rpy = sm.base.tr2rpy(physical_base_position)
    pos = physical_base_position[:3,-1]
    print(f"Pos: {pos}, RPY: {rpy}")

    # Move to ready position
    qd = controller.move_to_start_position()
    if qd is not None:
        velocity_array = Float64MultiArray()
        velocity_array.data = qd[2:]
        joint_vel_publisher.publish(velocity_array)
    controller.step_env()

def main():
    rospy.init_node('controller_node', anonymous=True)
    rospy.Subscriber("/rtabmap/odom", Odometry, callback_odom)
    rospy.Subscriber("/tf", tfMessage, callback_tf)
    rospy.Subscriber("/joint_states/arm", JointState, callback_arm)
    joint_vel_publisher = rospy.Publisher('/joint_group_vel_controller/command', Float64MultiArray, queue_size=10)

    while not rospy.is_shutdown():
        control_loop(joint_vel_publisher)

if __name__ == "__main__":
    main()