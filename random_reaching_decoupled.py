from controller import Controller
from amiga import AMIGA

import numpy as np
import py_trees
import io

import threading
import time

import roboticstoolbox as rtb
import spatialgeometry as sg
import spatialmath as sm

robot = AMIGA()

controller = Controller(robot, realtime=False)

# Makes the robot become ready
class RobotReady(py_trees.behaviour.Behaviour):
    def __init__(self):
        super().__init__(name="Robot Ready")
        self.blackboard = self.attach_blackboard_client(name="Robot Ready")
        self.blackboard.register_key(key="robot_action", access=py_trees.common.Access.WRITE)

    def update(self):
        if controller.in_start_position():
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
        tmp[:3,-1] = np.concatenate((np.random.uniform(-1.5, 1.5, size=2), [1.0]))
        # tmp[:3,-1] = [3, -3, 1]
        controller.ax_goal.T = tmp
        
        controller.arrived = False
        
        return py_trees.common.Status.SUCCESS

# Makes the robot reach a random target in the workspace
class RobotReach(py_trees.behaviour.Behaviour):
    def __init__(self):
        super().__init__(name="Robot Reach")
        self.blackboard = self.attach_blackboard_client(name="Robot Reach")
        self.blackboard.register_key(key="robot_action", access=py_trees.common.Access.WRITE)

    def update(self):
        if controller.failed:
            return py_trees.common.Status.FAILURE
        if controller.arrived:
            return py_trees.common.Status.SUCCESS
        else:
            if blackboard.get("robot_action") != "move_to_target":
                blackboard.set("robot_action", "move_to_target")
            return py_trees.common.Status.RUNNING


class SuccessCounter(py_trees.decorators.Decorator):
    def __init__(self, name: str, child: py_trees.behaviour.Behaviour, target_successes: int):
        super().__init__(name=name, child=child)
        self.target_successes = target_successes
        self.success_count = 0

    def update(self):
        child_status = self.decorated.status
        
        if child_status == py_trees.common.Status.FAILURE:
            return py_trees.common.Status.FAILURE

        if child_status == py_trees.common.Status.SUCCESS:
            self.success_count += 1

        if self.success_count >= self.target_successes:
            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.RUNNING


def create_tree():
    root = py_trees.composites.Sequence("Root", memory=True)
     
    robot_ready = RobotReady()
    
    generate_random_target = GenerateRandomTarget()
    
    robot_reach = RobotReach()
    
    random_reach = py_trees.composites.Sequence("Random Reach", memory=True)
    random_reach.add_children([generate_random_target, robot_reach, RobotReady()])
    
    repeat_reach = SuccessCounter(
        name="RepeatReach",
        child=random_reach,
        target_successes=100
    )
    
    root.add_children([robot_ready, repeat_reach])
    
    return py_trees.trees.BehaviourTree(root)



def run_bt(tree, blackboard):
    while blackboard.get("running"):
        tree.tick()
        if (tree.root.status != py_trees.common.Status.RUNNING):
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
            if not controller.step_env():
                blackboard.set("robot_action", "idle")
            # while True:
            #     ...
        # Move to assigned target  
        elif action == "move_to_target":
            if np.sum(controller.get_spatial_error()) < 0.3 or controller.get_horizontal_base_error() < 0.9:
                qd = controller.step_robot_no_base()
            else:
                qd = controller.step_robot_no_arm()
                
            # print(f"{controller.get_horizontal_base_error():.3f}\t{controller.get_spatial_error():.3f}")
            
            if qd is not None:
                robot.qd = qd
            if not controller.step_env():
                blackboard.set("robot_action", "idle")
        # Stay idle
        elif action == "idle":
            qd = np.zeros(8)
            robot.qd = qd
            controller.step_env()
    
    controller.hold_env()



if __name__ == "__main__":
    print("Starting behavior tree and control loop...")
    robot.q[2:] = robot.qr[2:] * 1.2
    
    blackboard = py_trees.blackboard.Blackboard()
    blackboard.set("robot_action", "idle")
    blackboard.set("running", True)

    # Create and start behavior tree thread
    bt = create_tree()
    bt_thread = threading.Thread(target=run_bt, args=(bt,blackboard), daemon=True)
    bt_thread.start()
    
    dot_graph = py_trees.display.dot_tree(bt.root, with_blackboard_variables=True)
    dot_graph.set_name("my_behavior_tree")
    with io.open("graphs/random_reaching_decoupled-blackboard.dot", "w", encoding="utf-8") as f:
        f.write(dot_graph.to_string())
        
    dot_graph = py_trees.display.dot_tree(bt.root, with_blackboard_variables=False)
    dot_graph.set_name("my_behavior_tree")
    with io.open("graphs/random_reaching_decoupled.dot", "w", encoding="utf-8") as f:
        f.write(dot_graph.to_string())
        
    print(robot)
    tmp_ax = sg.Axes(0.1)
    controller.env.add(tmp_ax)
    
    # tmp = robot.fkine(robot.q, end=robot.links[20]) * sm.SE3(0.5, 0, 0)
    # tmp_ax.T = tmp
    

    control_loop(blackboard)