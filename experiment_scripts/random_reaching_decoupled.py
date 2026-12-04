from controller import Controller
from amiga import AMIGA

import numpy as np
import py_trees
import argparse
import io
from output_paths import GRAPHS_DIR

import threading
import time

from threading import Lock

import spatialgeometry as sg

lock = Lock()


# Makes the robot become ready
class RobotReady(py_trees.behaviour.Behaviour):
    def __init__(self):
        super().__init__(name="Robot Ready")
        self.blackboard = self.attach_blackboard_client(name="Robot Ready")
        self.blackboard.register_key(
            key="robot_action", access=py_trees.common.Access.WRITE
        )

    def update(self):
        if controller.in_start_position():
            lock.acquire()
            controller.failed = False
            lock.release()
            return py_trees.common.Status.SUCCESS
        else:
            if blackboard.get("robot_action") != "init":
                blackboard.set("robot_action", "init")
            return py_trees.common.Status.RUNNING


# Makes the robot reach a random target in the workspace
class GenerateRandomTarget(py_trees.behaviour.Behaviour):
    def __init__(self):
        super().__init__(name="Random Target")

    def update(self):
        tmp = controller.ax_goal.T

        radius = np.random.uniform(0, 2)
        angle = np.random.uniform(0, 2 * np.pi)

        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        z = np.random.uniform(0.2, 1.3)
        tmp[:3, -1] = [x, y, z]
        # tmp[:3,-1] = [-0.2, -0.2, 2]
        # tmp[:3,-1] = [3, -3, 1]
        controller.ax_goal.T = tmp

        # manually generate grasp pose once per target if not generating dynamically
        if not controller.dynamic_grasp:
            controller.generate_grasp_pose()

        lock.acquire()
        controller.arrived = False
        lock.release()

        return py_trees.common.Status.SUCCESS


# Makes the robot reach a random target in the workspace
class RobotReach(py_trees.behaviour.Behaviour):
    def __init__(self):
        super().__init__(name="Robot Reach")
        self.blackboard = self.attach_blackboard_client(name="Robot Reach")
        self.blackboard.register_key(
            key="robot_action", access=py_trees.common.Access.WRITE
        )

        self.time = None  # time at which the end-effector becomes close to the target
        self.timeout = (
            10  # time after becoming 'close' to target in which to reposition the robot
        )
        self.timeout2 = 30  # time after starting to fail

    def update(self):
        lock.acquire()
        arrived = controller.arrived
        failed = controller.failed
        lock.release()

        if failed:
            return py_trees.common.Status.FAILURE

        if arrived:
            return py_trees.common.Status.SUCCESS
        else:
            if blackboard.get("robot_action") != "move_to_target":
                blackboard.set("robot_action", "move_to_target")
            elif (
                np.sum(controller.get_spatial_error()) < 0.25
                and self.timeout is not None
            ):
                if self.time is None:
                    self.time = time.time()
                elif time.time() - self.time >= self.timeout:
                    print("timed out")
                    self.time = None

                    return py_trees.common.Status.FAILURE

            if self.timeout2 is not None:
                if self.time is None:
                    self.time = time.time()
                elif time.time() - self.time >= self.timeout2:
                    print("timed out 2")
                    self.time = None

                    return py_trees.common.Status.FAILURE

            return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        self.time = None


class RepeatTrial(py_trees.decorators.Decorator):
    def __init__(self, name: str, child: py_trees.behaviour.Behaviour, num_trials: int):
        super().__init__(name=name, child=child)
        self.num_trials = num_trials
        self.trial = 0
        self.success_count = 0

    def update(self):
        child_status = self.decorated.status

        if child_status != py_trees.common.Status.RUNNING:
            self.trial += 1

            if child_status == py_trees.common.Status.FAILURE:
                print(f"{self.trial}: fail")
                # return py_trees.common.Status.FAILURE

            if child_status == py_trees.common.Status.SUCCESS:
                print(f"{self.trial}: success")
                self.success_count += 1

        if self.trial >= self.num_trials:
            print(
                f"{self.success_count} successes, {self.num_trials - self.success_count} failures"
            )
            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.RUNNING


def create_tree():
    root = py_trees.composites.Sequence("Root", memory=True)

    robot_ready = RobotReady()

    generate_random_target = GenerateRandomTarget()

    robot_reach = RobotReach()

    random_reach = py_trees.composites.Sequence("Random Reach", memory=True)

    reach_or_reset = py_trees.composites.Selector("Reach or Reset", memory=True)
    ready_fail = py_trees.decorators.SuccessIsFailure("SuccessIsFailure", RobotReady())
    reach_or_reset.add_children([robot_reach, ready_fail])
    random_reach.add_children([generate_random_target, reach_or_reset, RobotReady()])

    repeat_reach = RepeatTrial(name="Repeat Reach", child=random_reach, num_trials=1000)

    root.add_children([robot_ready, repeat_reach])

    return py_trees.trees.BehaviourTree(root)


def run_bt(tree, blackboard):
    while blackboard.get("running"):
        tree.tick()
        if tree.root.status != py_trees.common.Status.RUNNING:
            blackboard.set("running", False)
            print(f"Finishing with status {tree.root.status}")
            break
        time.sleep(0.1)  # 10 Hz


def control_loop(blackboard):
    while blackboard.get("running"):
        action = blackboard.get("robot_action")

        # Move to ready position
        if action == "init":
            qd = controller.move_to_start_position()
            if qd is not None:
                robot.qd = qd
            controller.step_env()
            # if not controller.step_env():
            #     blackboard.set("robot_action", "idle")
            # while True:
            #     ...
        # Move to assigned target
        elif action == "move_to_target":
            etxy, _ = controller.get_spatial_error()
            # print(etxy)
            # print(controller.get_horizontal_base_error(), "\n")

            lock.acquire()
            # if etxy < 0.3 or controller.get_horizontal_base_error() < 1.0:
            #     qd = controller.step_robot_no_base()
            # else:
            #     qd = controller.step_robot_no_arm()

            if etxy < 0.3 or (
                controller.get_horizontal_base_error() < 1.0
                and controller.get_horizontal_base_error() > 0.5
                and abs(controller.get_base_to_target_angle()) < 0.2
            ):
                qd = controller.step_robot_no_base()
            else:
                qd = controller.step_robot_no_arm()
            lock.release()

            # print(f"{controller.get_horizontal_base_error():.3f}\t{controller.get_spatial_error():.3f}")

            if qd is not None:
                robot.qd = qd
            controller.step_env()
            # if not controller.step_env():
            #     blackboard.set("robot_action", "idle")
        # Stay idle
        elif action == "idle":
            qd = np.zeros(8)
            robot.qd = qd
            controller.step_env()

    controller.hold_env()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run decoupled random reaching with optional controller ablations."
    )
    parser.add_argument(
        "--no-pose-constraints",
        action="store_true",
        help="Disable end-effector pose constraints.",
    )
    parser.add_argument(
        "--static-grasp",
        action="store_true",
        help="Generate the grasp pose once per target instead of every control step.",
    )
    args = parser.parse_args()

    robot = AMIGA()
    controller = Controller(
        robot,
        realtime=False,
        headless=False,
        pose_constraints=not args.no_pose_constraints,
        dynamic_grasp=not args.static_grasp,
    )

    print("Starting behavior tree and control loop...")
    robot.q[2:] = robot.qr[2:] * 1.2

    blackboard = py_trees.blackboard.Blackboard()
    blackboard.set("robot_action", "idle")
    blackboard.set("running", True)

    # Create and start behavior tree thread
    bt = create_tree()
    bt_thread = threading.Thread(target=run_bt, args=(bt, blackboard), daemon=True)
    bt_thread.start()

    dot_graph = py_trees.display.dot_tree(bt.root, with_blackboard_variables=True)
    dot_graph.set_name("my_behavior_tree")
    with io.open(
        GRAPHS_DIR / "random_reaching_decoupled-blackboard.dot", "w", encoding="utf-8"
    ) as f:
        f.write(dot_graph.to_string())

    dot_graph = py_trees.display.dot_tree(bt.root, with_blackboard_variables=False)
    dot_graph.set_name("my_behavior_tree")
    with io.open(
        GRAPHS_DIR / "random_reaching_decoupled.dot", "w", encoding="utf-8"
    ) as f:
        f.write(dot_graph.to_string())

    control_loop(blackboard)
