from controller import Controller
from amiga import AMIGA

import numpy as np
import py_trees
import rospy

import threading
import time
import spatialmath as sm

import json
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from std_msgs.msg import String
from robotiq_3f_gripper_articulated_msgs.msg import Robotiq3FGripperRobotInput
from geometry_msgs.msg import Twist
from tf.msg import tfMessage

import io
from output_paths import GRAPHS_DIR, LOGS_DIR

arrived_lock = threading.Lock()
send_qd_lock = threading.Lock()

robot = AMIGA()

controller = Controller(robot, realtime=False, headless=True)

base_closeness = 1.2

start_time = None


def callback_tf(msg, blackboard):
    """Callback function to receive ROS messages."""

    for transform in msg.transforms:
        if transform.header.frame_id == "map" and transform.child_frame_id == "odom":
            map_to_odom_translation = [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ]

            rotation = sm.UnitQuaternion(
                transform.transform.rotation.w,
                (
                    transform.transform.rotation.x,
                    transform.transform.rotation.y,
                    transform.transform.rotation.z,
                ),
            ).R
            map_to_odom = np.eye(4)
            map_to_odom[:3, :3] = rotation

            map_to_odom[:3, -1] = map_to_odom_translation

            blackboard.set("map_to_odom", map_to_odom)
            return


def callback_odom(msg, blackboard):
    """Callback function to receive ROS messages."""

    orientation = msg.pose.pose.orientation

    odom = sm.base.rpy2tr(
        0,
        0,
        np.arctan2(
            2.0 * (orientation.z * orientation.w + orientation.x * orientation.y),
            -1.0
            + 2.0 * (orientation.w * orientation.w + orientation.x * orientation.x),
        ),
    )
    odom[:2, -1] = [msg.pose.pose.position.x, msg.pose.pose.position.y]

    blackboard.set("odom", odom)


def callback_arm(msg, blackboard):
    blackboard.set(
        "arm_state",
        [
            msg.position[2],
            msg.position[1],
            msg.position[0],
            msg.position[3],
            msg.position[4],
            msg.position[5],
        ],
    )


def callback_gripper(msg, blackboard):
    blackboard.set("gripper_status", msg.gSTA)


def callback_zed(msg, blackboard):
    blackboard.set(
        "markers", json.loads(msg.data)
    )  # loads markers in in dictionary form


# Condition - is the robot in a suitable ready position
class IsRobotReady(py_trees.behaviour.Behaviour):
    def __init__(self):
        super().__init__(name="Ready")

    def update(self):
        ready = controller.in_start_position()

        if ready:
            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.FAILURE


# Makes the robot become ready
class RobotReady(py_trees.behaviour.Behaviour):
    def __init__(self):
        super().__init__(name="Robot Ready")
        self.blackboard = self.attach_blackboard_client(name="Robot Ready")
        self.blackboard.register_key(
            key="robot_action", access=py_trees.common.Access.WRITE
        )

    def initialise(self):
        global start_time
        if start_time is not None:
            write_to_log("readying")

    def update(self):
        if controller.in_start_position():
            global start_time
            if start_time is not None:
                write_to_log("ready")
            return py_trees.common.Status.SUCCESS
        else:
            if blackboard.get("robot_action") != "init":
                blackboard.set("robot_action", "init")
            return py_trees.common.Status.RUNNING


# Updates the target with the approximate position of the target. Prevents race conditions in the parallel block
class SetTargetPosition(py_trees.behaviour.Behaviour):
    def __init__(self, position, name="Set Target"):
        super().__init__(name=name)
        self.position = position

    def update(self):
        if self.position is not None:
            tmp = controller.ax_goal.T
            tmp[:3, -1] = self.position
            controller.ax_goal.T = tmp

            arrived_lock.acquire()
            controller.arrived = False
            arrived_lock.release()

        return py_trees.common.Status.SUCCESS  # used in a parallel node


# Updates the target with that of the desired marker
class SearchForTarget(py_trees.behaviour.Behaviour):
    def __init__(self, id, offset_position=None, name="Target Search"):
        super().__init__(name=name)
        self.blackboard = self.attach_blackboard_client(name=name)
        # self.blackboard.register_key(key="target_id", access=py_trees.common.Access.READ)
        self.blackboard.register_key(key="search", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key="markers", access=py_trees.common.Access.READ)
        self.blackboard.register_key(
            key="previous_marker_poses", access=py_trees.common.Access.WRITE
        )
        self.id = id
        self.offset_position = offset_position

    def initialise(self):
        # done to prevent race condition
        self.blackboard.set("search", True)
        poses = self.blackboard.get("previous_marker_poses")
        if self.id in poses:
            tmp = poses[self.id] * sm.SE3(
                self.offset_position[0], self.offset_position[1], 0
            )
            tmp[2, -1] += self.offset_position[2]
            controller.ax_goal.T = tmp

            arrived_lock.acquire()
            controller.arrived = False
            arrived_lock.release()

    def update(self):
        search = self.blackboard.get("search")
        markers = self.blackboard.get("markers")

        if markers is not None and self.id in markers and search:
            poses = self.blackboard.get("previous_marker_poses")
            marker_pose = (
                robot.fkine(robot.q, end=robot.grippers[0].links[4])
                * sm.SE3(markers[self.id])
            ).A
            poses[self.id] = marker_pose
            if self.offset_position is not None:
                # tmp = marker_pose * sm.SE3(self.offset_position[0],self.offset_position[1],0)
                # tmp[2,-1] += self.offset_position[2]
                tmp = robot.fkine(robot.q, end=robot.links[14]).A
                tmp[:3, -1] = marker_pose[:3, -1]
                tmp = tmp * sm.SE3(
                    self.offset_position[0],
                    self.offset_position[1],
                    self.offset_position[2],
                )

            else:
                tmp = marker_pose

            controller.ax_goal.T = tmp

        return py_trees.common.Status.RUNNING  # running in parallel


# Makes the robot target one that enables it to retreat
class RobotRetreat(py_trees.behaviour.Behaviour):
    def __init__(self, retreat_amount, name="Robot Retreat"):
        super().__init__(name=name)
        self.retreat_amount = retreat_amount
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(
            key="robot_action", access=py_trees.common.Access.WRITE
        )

    def update(self):
        self.blackboard.set(
            "robot_action", "idle"
        )  # to prevent race condition since not stepping the env here
        # tmp = robot.fkine(robot.q) @ sm.SE3(self.retreat_amount[0], self.retreat_amount[1], self.retreat_amount[2])

        ee_pose = robot.fkine(robot.q).A
        tmp = robot.fkine(robot.q, end=robot.links[14]).A
        tmp[:3, -1] = ee_pose[:3, -1]
        tmp = tmp * sm.SE3(
            self.retreat_amount[0], self.retreat_amount[1], self.retreat_amount[2]
        )
        controller.ax_goal.T = tmp

        # Require updating this when re-setting the target, else the behaviour tree exits
        arrived_lock.acquire()
        controller.arrived = False
        arrived_lock.release()

        return py_trees.common.Status.SUCCESS


class RobotRetreatAndRestoreTarget(py_trees.composites.Sequence):
    def __init__(self, name):
        super().__init__(name=name, memory=True)
        self.old_goal = None
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key="search", access=py_trees.common.Access.WRITE)

    def initialise(self):
        self.old_goal = controller.ax_goal.T
        self.blackboard.set("search", False)

    def terminate(self, new_status):
        controller.ax_goal.T = self.old_goal

        arrived_lock.acquire()
        controller.arrived = False
        arrived_lock.release()

        self.blackboard.set("search", True)


# Makes the robot move to the target using the controller
class RobotReach(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name="Robot Reach",
        timeout=10.0,
        timeout_success=False,
        arrived_threshold_xy=0.05,
        arrived_threshold_z=0.008,
        base_closeness=1.2,
    ):
        super().__init__(name=name)
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(
            key="robot_action", access=py_trees.common.Access.WRITE
        )

        self.time = None  # time at which the end-effector becomes close to the target
        self.timeout = timeout  # time after becoming 'close' to target in which to reposition the robot
        self.timeout_success = timeout_success
        self.arrived_threshold_xy = arrived_threshold_xy
        self.arrived_threshold_z = arrived_threshold_z
        self.base_closeness = base_closeness

    def initialise(self):
        arrived_lock.acquire()
        controller.arrived_threshold_xy = self.arrived_threshold_xy
        controller.arrived_threshold_z = self.arrived_threshold_z
        arrived_lock.release()
        global base_closeness
        base_closeness = self.base_closeness

    def update(self):
        if controller.failed:
            return py_trees.common.Status.FAILURE

        arrived_lock.acquire()
        arrived = controller.arrived
        secondary_arrived = controller.check_secondary_arrived()
        arrived_lock.release()

        if arrived:
            blackboard.set("robot_action", "idle")
            return py_trees.common.Status.SUCCESS
        else:
            if blackboard.get("robot_action") != "move_to_target":
                blackboard.set("robot_action", "move_to_target")
            elif (
                np.sum(controller.get_spatial_error()) < 0.25
                and self.timeout is not None
            ):
                if self.time is None:
                    # print("setting timeout current time")
                    self.time = time.time()
                elif time.time() - self.time >= self.timeout:
                    # print("timed out")
                    self.time = None

                    if secondary_arrived:
                        blackboard.set("robot_action", "idle")
                        return py_trees.common.Status.SUCCESS

                    if self.timeout_success:
                        return py_trees.common.Status.SUCCESS
                    else:
                        write_to_log("Failed Reach")
                        return py_trees.common.Status.FAILURE

            return py_trees.common.Status.RUNNING


# Grabs the target object
class CloseGripper(py_trees.behaviour.Behaviour):
    def __init__(self, name="Close Gripper"):
        super().__init__(name=name)
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(
            key="send_gripper", access=py_trees.common.Access.WRITE
        )
        self.blackboard.register_key(
            key="gripper_status", access=py_trees.common.Access.READ
        )
        self.pub_time = None

    def initialise(self):
        # print("Closing Gripper")
        # publish ROS message
        blackboard.set("send_gripper", 2.0)
        self.pub_time = time.time()

    def update(self):
        # 2 second grab delay
        if time.time() - self.pub_time >= 2.0:
            sta = blackboard.get("gripper_status")
            if sta == 0x01 or sta == 0x02:
                # print("Successful grasp")
                write_to_log("Successful grasp")
                return py_trees.common.Status.SUCCESS
            elif sta == 0x03:
                # print("Failed grasp")
                write_to_log("Failed grasp")
                return py_trees.common.Status.FAILURE
            else:
                return py_trees.common.Status.RUNNING  # in case grab hasnt finished yet
        else:
            return py_trees.common.Status.RUNNING


# Opens the gripper
class OpenGripper(py_trees.behaviour.Behaviour):
    def __init__(self, name="Open Gripper"):
        super().__init__(name=name)
        self.blackboard = self.attach_blackboard_client(name="Open Gripper")
        self.blackboard.register_key(
            key="send_gripper", access=py_trees.common.Access.WRITE
        )
        self.pub_time = None

    def initialise(self):
        # print("Opening Gripper")
        write_to_log("Opening Gripper")
        blackboard.set("send_gripper", 0.0)
        # publish ROS message
        self.pub_time = time.time()

    def update(self):
        # 2 second grab delay
        if time.time() - self.pub_time >= 2.0:
            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.RUNNING


def retreat_and_restore_wrapper(
    retreat_amount=[-0.15, 0, 0.1], name="Retreat and Restore"
):
    node = RobotRetreatAndRestoreTarget(name=name)
    node.add_children(
        [
            RobotRetreat(retreat_amount),
            RobotReach(
                timeout=3,
                arrived_threshold_xy=0.1,
                arrived_threshold_z=0.05,
                timeout_success=True,
            ),
        ]
    )

    return node


def create_retry_reach(
    n=2, threshold_xy=0.05, threshold_z=0.008, timeout=8, name="Retry Reach"
):
    reach_recover = py_trees.composites.Selector("Reach with Recovery", memory=True)
    retreat = retreat_and_restore_wrapper(name="Reach Retreat")
    retreat_fail = py_trees.decorators.SuccessIsFailure(
        "Reach Retreat Decorator", retreat
    )
    reach_recover.add_children(
        [
            RobotReach(
                arrived_threshold_xy=threshold_xy,
                arrived_threshold_z=threshold_z,
                timeout=timeout,
                base_closeness=1.35,
            ),
            retreat_fail,
        ]
    )

    node = py_trees.decorators.Retry(name=name, child=reach_recover, num_failures=n)
    return node


def create_search_and_move_with_retries(
    id,
    grasp_offset=[0, 0, 0],
    threshold_xy=0.05,
    threshold_z=0.008,
    timeout=6,
    name="Pick Search and Move",
):
    search = SearchForTarget(id, grasp_offset, name=name.split()[0] + " Search")
    move = create_retry_reach(
        threshold_xy=threshold_xy, threshold_z=threshold_z, timeout=timeout
    )
    node = py_trees.composites.Parallel(
        name, policy=py_trees.common.ParallelPolicy.SuccessOnOne()
    )
    node.add_children([search, move])
    return node


def create_search_and_move(
    id,
    grasp_offset=[0, 0, 0],
    threshold_xy=0.05,
    threshold_z=0.025,
    name="Pick Search and Move Before",
):
    search = SearchForTarget(id, grasp_offset, name=name.split()[0] + " Search Before")
    move = RobotReach(
        timeout=4,
        timeout_success=True,
        arrived_threshold_xy=threshold_xy,
        arrived_threshold_z=threshold_z,
        base_closeness=1.1,
    )
    node = py_trees.composites.Parallel(
        name, policy=py_trees.common.ParallelPolicy.SuccessOnOne()
    )
    node.add_children([search, move])
    return node


def create_tree():
    # Root node
    root = py_trees.composites.Sequence("Root", memory=True)

    # Get robot into initialisation position
    robot_ready = RobotReady()

    # Pick sequence
    # Grab
    grab = py_trees.composites.Selector("Grab", memory=True)

    grab_recovery = py_trees.composites.Sequence("Grab Recovery", memory=True)
    grab_recovery.add_children(
        [
            retreat_and_restore_wrapper(name="Retreat"),
            OpenGripper(),
            create_search_and_move_with_retries(
                "1", [-0.015, 0, 0.052], name="Pick Search and Move"
            ),
        ]
    )
    grab_recovery_fail = py_trees.decorators.SuccessIsFailure(
        "Grab Recovery Decorator", grab_recovery
    )
    grab.add_children([CloseGripper(), grab_recovery_fail])
    retry_grab = py_trees.decorators.Retry(
        name="Retry Grab", child=grab, num_failures=2
    )

    # Pick sequence 2.909, -1.245,
    pick_task = py_trees.composites.Sequence("Pick Task", memory=True)
    pick_task.add_children(
        [
            SetTargetPosition([2.91, -1.25, 0.7]),
            create_search_and_move("1", [-0.2, 0, 0.05], name="Pick Search and Move"),
            create_search_and_move_with_retries(
                "1", [-0.005, 0, 0.052], name="Pick Search and Move"
            ),
            retry_grab,
            RobotRetreat([-0.1, 0, 0.15]),
            RobotReach(
                timeout=4,
                timeout_success=True,
                arrived_threshold_xy=0.16,
                arrived_threshold_z=0.06,
            ),
            RobotReady(),
        ]
    )

    # Place sequence -0.282, -0.455
    place_task = py_trees.composites.Sequence("Place Task", memory=True)
    place_task.add_children(
        [
            SetTargetPosition([-0.28, -0.46, 0.7]),
            create_search_and_move("2", [-0.4, 0, 0.0], name="Place Search and Move"),
            create_search_and_move_with_retries(
                "2",
                [-0.3, 0, -0.12],
                threshold_xy=0.08,
                threshold_z=0.015,
                timeout=6,
                name="Place Search and Move",
            ),
            OpenGripper(),
            RobotRetreat([-0.2, 0, 0.2]),
            RobotReach(
                timeout=5,
                timeout_success=True,
                arrived_threshold_xy=0.16,
                arrived_threshold_z=0.06,
            ),
        ]
    )

    # Assemble tree
    root.add_children([robot_ready, pick_task, place_task, RobotReady()])

    return py_trees.trees.BehaviourTree(root)


def run_bt(tree, blackboard):
    while blackboard.get("running"):
        tree.tick()
        if tree.root.status != py_trees.common.Status.RUNNING:
            blackboard.set("running", False)
            # print(f"Finishing with status {tree.root.status}")
            write_to_log(f"Finishing with status {tree.root.status}\n")
            # if tree.root.status == py_trees.common.Status.FAILURE:
            #     poses = blackboard.get("previous_marker_poses")
            #     # if "1" not in poses:
            #     #     print("never found object")
            #     # if "2" not in poses:
            #     #     print("never found placement location")
            break
        time.sleep(0.1)  # 10 Hz


def control_loop(blackboard):
    while blackboard.get("running"):
        action = blackboard.get("robot_action")
        enabled = blackboard.get("robot_enabled")

        # Update position to match the physical robot's position
        if blackboard.exists("map_to_odom") and blackboard.exists("odom"):
            physical_base_position = blackboard.get("map_to_odom") @ blackboard.get(
                "odom"
            )
            robot._T = physical_base_position
        if blackboard.exists("arm_state"):
            robot.q[2:] = blackboard.get("arm_state")

        # Stay idle
        if action == "idle" or not enabled or controller.failed:
            qd = np.zeros(8)
            send_qd_lock.acquire()
            blackboard.set("send_qd", qd)
            send_qd_lock.release()
            controller.step_env()
        # Move to ready position
        elif action == "init":
            qd = controller.move_to_start_position()
            if qd is not None:
                send_qd_lock.acquire()
                blackboard.set("send_qd", qd)
                send_qd_lock.release()
            if not controller.step_env():
                blackboard.set("robot_action", "idle")
        # Move to assigned target
        elif action == "move_to_target":
            arrived_lock.acquire()
            global base_closeness
            # print(f"{np.sum(controller.get_spatial_error())}\t{controller.get_horizontal_base_error()}\t{base_closeness}")
            if (
                np.sum(controller.get_spatial_error()) < 0.3
                or controller.get_horizontal_base_error() < base_closeness
            ):
                qd = controller.step_robot_no_base()
            else:
                qd = controller.step_robot_no_arm()
            arrived_lock.release()
            if qd is not None:
                send_qd_lock.acquire()
                blackboard.set("send_qd", qd)
                send_qd_lock.release()
            if not controller.step_env():
                blackboard.set("robot_action", "idle")
        else:
            qd = np.zeros(8)
            send_qd_lock.acquire()
            blackboard.set("send_qd", qd)
            send_qd_lock.release()
            controller.step_env()

    qd = np.zeros(8)
    send_qd_lock.acquire()
    blackboard.set("send_qd", qd)
    send_qd_lock.release()
    controller.step_env()

    controller.hold_env()


def get_user_input(blackboard):
    while True:
        user_command = input("Command: ").split()
        if len(user_command) == 1:
            if user_command[0] == "go":
                blackboard.set("robot_enabled", True)
                global start_time
                start_time = time.time()
                write_to_log("Start")
            elif user_command[0] == "stop":
                blackboard.set("robot_enabled", False)
            elif user_command[0] == "q":
                blackboard.set("running", False)


def write_to_log(string):
    global start_time
    current_time = time.time() - start_time
    with io.open(
        LOGS_DIR / "decoupled-experiments.txt",
        "a",
        encoding="utf-8",
    ) as f:
        f.write(f"{current_time:.4f}: {string}\n")


if __name__ == "__main__":
    # print("Starting behavior tree and control loop...")
    robot.q[2:] = robot.qr[2:] * 1.2  # to prevent accidental pre-firing of ready

    blackboard = py_trees.blackboard.Blackboard()
    blackboard.set("robot_action", "idle")
    blackboard.set("running", True)
    blackboard.set("robot_enabled", False)
    blackboard.set("send_qd", np.zeros(8))
    blackboard.set("send_gripper", 0.0)
    blackboard.set("search", False)
    blackboard.set("markers", None)
    blackboard.set("previous_marker_poses", {})
    blackboard.set("gripper_status", None)

    # Create ROS subscribers
    rospy.init_node("controller_node", anonymous=True)
    rospy.Subscriber("/rtabmap/odom", Odometry, callback_odom, callback_args=blackboard)
    rospy.Subscriber("/tf", tfMessage, callback_tf, callback_args=blackboard)
    rospy.Subscriber(
        "/joint_states/arm", JointState, callback_arm, callback_args=blackboard
    )
    rospy.Subscriber(
        "/robotiq_3f_gripper_modbus_tcp_node/input",
        Robotiq3FGripperRobotInput,
        callback_gripper,
        callback_args=blackboard,
    )
    rospy.Subscriber("/zed/position", String, callback_zed, callback_args=blackboard)

    # Create ROS publishers
    cmd_vel_publisher = rospy.Publisher("cmd_vel", Twist, queue_size=10)
    joint_vel_publisher = rospy.Publisher(
        "/joint_group_vel_controller/command", Float64MultiArray, queue_size=10
    )
    gripper_pos_publisher = rospy.Publisher(
        "/robotiq_3f_gripper_modbus_tcp_node/robotiq_3f_hand_simple_controller/command",
        Float64MultiArray,
        queue_size=10,
    )
    # Publisher frequency
    rate = rospy.Rate(20)

    input_thread = threading.Thread(
        target=get_user_input, args=(blackboard,), daemon=True
    )
    input_thread.start()

    controller_thread = threading.Thread(
        target=control_loop, args=(blackboard,), daemon=True
    )
    controller_thread.start()

    # Create and start behavior tree thread
    bt = create_tree()
    bt_thread = threading.Thread(
        target=run_bt,
        args=(
            bt,
            blackboard,
        ),
        daemon=True,
    )
    bt_thread.start()

    dot_graph = py_trees.display.dot_tree(bt.root, with_blackboard_variables=True)
    dot_graph.set_name("my_behavior_tree")
    with io.open(
        GRAPHS_DIR / "pick-and-place-physical-decoupled-blackboard.dot",
        "w",
        encoding="utf-8",
    ) as f:
        f.write(dot_graph.to_string())

    dot_graph = py_trees.display.dot_tree(bt.root, with_blackboard_variables=False)
    dot_graph.set_name("my_behavior_tree")
    with io.open(
        GRAPHS_DIR / "pick-and-place-decoupled-physical.dot",
        "w",
        encoding="utf-8",
    ) as f:
        f.write(dot_graph.to_string())

    cmd_vel_min = [0.02, 0.014]  # Z rot, X tr

    while not rospy.is_shutdown():
        send_gripper = blackboard.get("send_gripper")

        command_array = Float64MultiArray()
        command_array.data = np.full(3, send_gripper)
        gripper_pos_publisher.publish(command_array)

        twist_msg = Twist()

        send_qd_lock.acquire()
        qd = blackboard.get("send_qd")
        send_qd_lock.release()

        if np.sign(qd[1]) == 1:
            twist_msg.linear.x = np.clip(qd[1], cmd_vel_min[1], 1)
        elif abs(qd[1]) < 1e-3:
            twist_msg.linear.x = 0
        else:
            twist_msg.linear.x = np.clip(qd[1], -1, -cmd_vel_min[1])

        if np.sign(qd[0]) == 1:
            twist_msg.angular.z = np.clip(qd[0], cmd_vel_min[0], 1)
        elif abs(qd[0]) < 1e-3:
            twist_msg.angular.z = 0
        else:
            twist_msg.angular.z = np.clip(qd[0], -1, -cmd_vel_min[0])

        cmd_vel_publisher.publish(twist_msg)

        velocity_array = Float64MultiArray()
        velocity_array.data = qd[2:]
        joint_vel_publisher.publish(velocity_array)

        rate.sleep()
