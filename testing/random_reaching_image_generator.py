from controller import Controller
from amiga import AMIGA

import numpy as np
import py_trees
import io
from output_paths import GRAPHS_DIR

import threading
import time

from threading import Lock

import spatialgeometry as sg

robot = AMIGA()

robot1 = AMIGA()
robot2 = AMIGA()
robot3 = AMIGA()
robot4 = AMIGA()
robot5 = AMIGA()
robot6 = AMIGA()

ghosts = [robot1, robot2,robot3,robot4,robot5,robot6]

controller = Controller(robot, realtime=False, headless=False)

lock = Lock()

dir = 1

# Makes the robot become ready
class RobotReady(py_trees.behaviour.Behaviour):
    def __init__(self):
        super().__init__(name="Robot Ready")
        self.blackboard = self.attach_blackboard_client(name="Robot Ready")
        self.blackboard.register_key(key="robot_action", access=py_trees.common.Access.WRITE)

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
        tmp[:3,-1] = [x, y, z]
        # tmp[:3,-1] = [2, 0, 0.7]
        tmp[:3, -1] = [0, -4, 0.7]
        controller.ax_goal.T = tmp
        
        # controller.generate_grasp_pose()
        
        lock.acquire()
        controller.arrived = False
        lock.release()
        
        return py_trees.common.Status.SUCCESS

# Makes the robot reach a random target in the workspace
class RobotReach(py_trees.behaviour.Behaviour):
    def __init__(self):
        super().__init__(name="Robot Reach")
        self.blackboard = self.attach_blackboard_client(name="Robot Reach")
        self.blackboard.register_key(key="robot_action", access=py_trees.common.Access.WRITE)
        
        self.time = None # time at which the end-effector becomes close to the target
        self.timeout = 100 # time after becoming 'close' to target in which to reposition the robot
        self.timeout2 = 300 # time after starting to fail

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
            elif np.sum(controller.get_spatial_error()) < 0.25 and self.timeout is not None:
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
            print(f"{self.success_count} successes, {self.num_trials - self.success_count} failures")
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
    random_reach.add_children([generate_random_target, reach_or_reset])
    
    repeat_reach = RepeatTrial(
        name="Repeat Reach",
        child=random_reach,
        num_trials=1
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
        # Move to assigned target  
        elif action == "move_to_target":
            # tmp = controller.ax_goal._T
            # global dir
            # tmp[:3,-1] += [0.001, dir*0.001, 0]
            # controller.ax_goal.T = tmp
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


def get_user_input():
    counter = 1
    
    while True:
        user_command = input("Command: ").split()
        if len(user_command) == 1:
            if user_command[0] == "1":
                if (counter <= len(ghosts)-1):
                    ghosts[counter].q = robot.q
                    ghosts[counter]._T = robot._T
                    lock.acquire()
                    controller.env.add(ghosts[counter], robot_alpha=1/(len(ghosts)+1) * (counter+1))
                    lock.release()
                
                counter += 1
            if user_command[0] == "2":
                global dir
                dir = -dir

if __name__ == "__main__":
    print("Starting behavior tree and control loop...")
    # robot.q[2:] = robot.qr[2:] * 1.2
    
    # tmp_ax = sg.Axes(0.1)
    # tmp =  robot.fkine(robot.q).A
    # tmp[:3,:3] = np.eye(3)
    
    # tmp_ax.T = tmp
    # controller.env.add(tmp_ax)
    # controller.step_env()
    
    input_thread = threading.Thread(target=get_user_input, daemon=True)
    input_thread.start()
    
    blackboard = py_trees.blackboard.Blackboard()
    blackboard.set("robot_action", "idle")
    blackboard.set("running", True)

    # Create and start behavior tree thread
    bt = create_tree()
    bt_thread = threading.Thread(target=run_bt, args=(bt,blackboard), daemon=True)
    bt_thread.start()
    
    dot_graph = py_trees.display.dot_tree(bt.root, with_blackboard_variables=True)
    dot_graph.set_name("my_behavior_tree")
    with io.open(GRAPHS_DIR / "random_reaching-blackboard.dot", "w", encoding="utf-8") as f:
        f.write(dot_graph.to_string())
        
    dot_graph = py_trees.display.dot_tree(bt.root, with_blackboard_variables=False)
    dot_graph.set_name("my_behavior_tree")
    with io.open(GRAPHS_DIR / "random_reaching.dot", "w", encoding="utf-8") as f:
        f.write(dot_graph.to_string())
    
    # tmp = np.eye(4)
    # tmp[:3,-1] = [1.8,0,0]
    # obstacle = sg.Cuboid(
    #     scale=[0.5,0.5,1.4],
    #     color=[75,75,75,100],
    #     pose=tmp,
    #     collision=True
    # )
    # controller.env.add(obstacle)
    
    controller.env.set_camera_pose([-2, -2, 1.0], [0, -2, 0.5])
    
    ghosts[0].q = robot.q
    ghosts[0]._T = robot._T
    controller.env.add(ghosts[0], robot_alpha=1/(len(ghosts)+1))

    control_loop(blackboard)