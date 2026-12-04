from controller import Controller
from amiga import AMIGA

import numpy as np
import py_trees

import threading
import time

from threading import Lock

robot = AMIGA()

controller = Controller(robot, realtime=False, headless=False)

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
class GenerateTarget(py_trees.behaviour.Behaviour):
    def __init__(self, position):
        super().__init__(name="Generate Target")
        self._position = position

    def update(self):
        tmp = controller.ax_goal.T

        tmp[:3, -1] = self._position
        controller.ax_goal.T = tmp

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
        self.timeout = 100  # time after becoming 'close' to target in which to reposition the robot
        self.timeout2 = 300  # time after starting to fail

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


def create_tree(position):
    root = py_trees.composites.Sequence("Root", memory=True)

    robot_ready = RobotReady()

    generate_target = GenerateTarget(position=position)

    robot_reach = RobotReach()

    random_reach = py_trees.composites.Sequence("Random Reach", memory=True)

    reach_or_reset = py_trees.composites.Selector("Reach or Reset", memory=True)
    ready_fail = py_trees.decorators.SuccessIsFailure("SuccessIsFailure", RobotReady())
    reach_or_reset.add_children([robot_reach, ready_fail])
    random_reach.add_children([generate_target, reach_or_reset])

    repeat_reach = RepeatTrial(name="Repeat Reach", child=random_reach, num_trials=1)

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
    start_time = None
    while blackboard.get("running"):
        action = blackboard.get("robot_action")
        if not start_time:
            start_time = time.perf_counter()

        # Move to ready position
        if action == "init":
            qd = controller.move_to_start_position()
            if qd is not None:
                robot.qd = qd
            if not controller.step_env():
                blackboard.set("robot_action", "idle")
        # Move to assigned target
        elif action == "move_to_target":
            if choice == "4" and time.perf_counter() - start_time > 6:
                controller.ax_goal.v = [0.06, -0.06, 0, 0, 0, 0]

            lock.acquire()
            qd = controller.step_robot()
            if qd is not None:
                robot.qd = qd
            if not controller.step_env():
                blackboard.set("robot_action", "idle")
            lock.release()
        # Stay idle
        elif action == "idle":
            qd = np.zeros(8)
            robot.qd = qd
            controller.step_env()

    controller.hold_env()


if __name__ == "__main__":
    print("Starting behavior tree and control loop...")

    blackboard = py_trees.blackboard.Blackboard()
    blackboard.set("robot_action", "idle")
    blackboard.set("running", True)

    while True:
        choice = input(
            "Choose which validation experiment to run:\n"
            "1: 4 m in front\n"
            "2: 4 m to the right\n"
            "3: 4 m behind\n"
            "4: 4 m in front, moving target\n"
        )
        if choice in ["1", "2", "3", "4"]:
            break
        else:
            print("Please choose option 1, 2, 3, or 4\n")

    if choice == "1":
        position = [4, 0, 0.7]
    elif choice == "2":
        position = [0, -4, 0.7]
    elif choice == "3":
        position = [-4, 0, 0.7]
    elif choice == "4":
        position = [4, 0, 0.7]
        controller.ax_goal.v = [0.06, 0.06, 0, 0, 0, 0]

    # Create and start behavior tree thread
    bt = create_tree(position)
    bt_thread = threading.Thread(target=run_bt, args=(bt, blackboard), daemon=True)
    bt_thread.start()

    controller.env.set_camera_pose([-2, -2, 1.0], [0, -2, 0.5])

    control_loop(blackboard)
