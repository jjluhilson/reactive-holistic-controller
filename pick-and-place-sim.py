from controller import Controller
from amiga import AMIGA

import numpy as np
import py_trees

import threading
import time
import spatialmath as sm

import io

lock = threading.Lock()

robot = AMIGA()

controller = Controller(robot, realtime=False)

# Condition - is the robot in a suitable ready position
class IsRobotReady(py_trees.behaviour.Behaviour):
    def __init__(self, name="Ready"):
        super().__init__(name=name)

    def update(self):
        ready = controller.in_start_position()

        if ready:
            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.FAILURE

# Makes the robot become ready
class RobotReady(py_trees.behaviour.Behaviour):
    def __init__(self, name="Robot Ready"):
        super().__init__(name=name)
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key="robot_action", access=py_trees.common.Access.WRITE)

    def update(self):
        if controller.in_start_position():
            return py_trees.common.Status.SUCCESS
        else:
            if blackboard.get("robot_action") != "init":
                blackboard.set("robot_action", "init")
            return py_trees.common.Status.RUNNING

# Updates the target with the approximate position of the target. Prevents race conditions in the parallel block
class SetTargetPosition(py_trees.behaviour.Behaviour):
    def __init__(self, position, name="Target Search"):
        super().__init__(name=name)
        self.position = position

    def update(self):
        if self.position is not None:
            tmp = controller.ax_goal.T
            tmp[:3,-1] = self.position
            controller.ax_goal.T = tmp
            
            lock.acquire()
            controller.arrived = False
            lock.release()
        
        return py_trees.common.Status.SUCCESS # used in a parallel node
    
# Updates the target with that of the desired marker
class SearchForTarget(py_trees.behaviour.Behaviour):
    def __init__(self, id, offset_position=None, name="Target Search"):
        super().__init__(name=name)
        self.blackboard = self.attach_blackboard_client(name=name)
        # self.blackboard.register_key(key="target_id", access=py_trees.common.Access.READ)
        self.blackboard.register_key(key="markers", access=py_trees.common.Access.READ)
        self.id = id
        self.offset_position = offset_position

    def update(self):
        markers = self.blackboard.get("markers")
        
        if markers is not None and self.id in markers:
            tmp = (robot.fkine(robot.q, end=robot.grippers[0].links[4]) * sm.SE3(markers[self.id]) * sm.SE3(-0.01,0,0)).A
            # print(markers[self.id])
            if self.offset_position is not None:
                tmp[:3,-1] += self.offset_position
            controller.ax_goal.T = tmp
            
            lock.acquire()
            controller.arrived = False
            lock.release()
        
        return py_trees.common.Status.RUNNING # running in parallel

# Makes the robot target one that enables it to retreat
class RobotRetreat(py_trees.behaviour.Behaviour):
    def __init__(self, x, y, z, name="Robot Retreat"):
        super().__init__(name=name)
        self.x = x
        self.y = y
        self.z = z

    def update(self):
        print("retreating")
        tmp = robot.fkine(robot.q) @ sm.SE3(self.x, self.y, self.z)
        controller.ax_goal.T = tmp
        
        # Require updating this when re-setting the target, else the behaviour tree exits
        lock.acquire()
        controller.arrived = False
        lock.release()
        
        return py_trees.common.Status.SUCCESS
        
class RobotRetreatAndRestoreTarget(py_trees.composites.Sequence):
    def __init__(self, name):
        super().__init__(name=name, memory=True)
        self.old_goal = None

    def initialise(self):
        self.old_goal = controller.ax_goal.T
    
    def terminate(self, new_status):
        print("terminate")
        controller.ax_goal.T = self.old_goal
        
        lock.acquire()
        controller.arrived = False
        lock.release()
        
# Makes the robot move to the target using the controller
class RobotReach(py_trees.behaviour.Behaviour):
    def __init__(self, name="Robot Reach"):
        super().__init__(name=name)
        self.blackboard = self.attach_blackboard_client(name=name)

    def update(self):
        if controller.failed:
            return py_trees.common.Status.FAILURE
        
        lock.acquire()
        arrived = controller.arrived
        lock.release()
        
        if arrived:
            blackboard.set("robot_action", "idle")
            return py_trees.common.Status.SUCCESS
        else:
            if blackboard.get("robot_action") != "move_to_target":
                blackboard.set("robot_action", "move_to_target")
            return py_trees.common.Status.RUNNING
        
# Grabs the target object
class CloseGripper(py_trees.behaviour.Behaviour):
    def __init__(self, name="Close Gripper"):
        super().__init__(name=name)
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key="gripper_status", access=py_trees.common.Access.READ)
        self.pub_time = None

    def initialise(self):
        print("Closing Gripper")
        # publish ROS message
        self.pub_time = time.time()
        
    def update(self):
        # 2 second grab delay
        if time.time() - self.pub_time >= 2.0:
            sta = blackboard.get("gripper_status")
            if sta == 0x01 or sta == 0x02:
                return py_trees.common.Status.SUCCESS
            else:
                return py_trees.common.Status.FAILURE
        else:
            return py_trees.common.Status.RUNNING
        
# Opens the gripper
class OpenGripper(py_trees.behaviour.Behaviour):
    def __init__(self, name="Open Gripper"):
        super().__init__(name=name)
        self.blackboard = self.attach_blackboard_client(name=name)
        self.pub_time = None

    def initialise(self):
        print("Opening Gripper")
        # publish ROS message
        self.pub_time = time.time()
        
    def update(self):
        # 2 second grab delay
        if time.time() - self.pub_time >= 2.0:
            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.RUNNING

def create_tree():
    root = py_trees.composites.Sequence("Root", memory=True)
     
    robot_ready = RobotReady()
    # target_search = SearchForTarget("1")
    # robot_reach = RobotReach()
    # robot_reach2 = RobotReach(name="Robot Reach 2")
    # retreat = RobotRetreat(-0.1, 0, 0.02)
    
    
    grab = py_trees.composites.Selector("Grab", memory=True)
    close_gripper = CloseGripper()
    # open_gripper = OpenGripper()
    retreat_restore = RobotRetreatAndRestoreTarget("Reposition Grab")
    retreat_restore.add_children([RobotRetreat(-0.3, 0, 0.02), RobotReach(), OpenGripper()])
    
    grab_recovery = py_trees.composites.Sequence("Grab Recovery", memory=True)
    grab_recovery.add_children([retreat_restore, RobotReach()])
    
    grab_recovery_fail = py_trees.decorators.SuccessIsFailure("Grab Recovery Decorator", grab_recovery)
    
    grab.add_children([close_gripper, grab_recovery_fail])
    
    retry_grab = py_trees.decorators.Retry(name="Retry Grab", child=grab, num_failures=2)
    
    search_and_move_pick = py_trees.composites.Parallel("Pick Search and Move", policy=py_trees.common.ParallelPolicy.SuccessOnOne())
    search_and_move_pick.add_children([SearchForTarget("1", [0,0,0.066]), RobotReach()])
    
    pick_task = py_trees.composites.Sequence("Pick Task", memory=True)
    pick_task.add_children([SetTargetPosition([-0.33, -3.4, 0.7]), search_and_move_pick, retry_grab, RobotRetreat(-0.1, 0, 0.02), RobotReach()])
    
    
    search_and_move_place = py_trees.composites.Parallel("Place Search and Move", policy=py_trees.common.ParallelPolicy.SuccessOnOne())
    search_and_move_place.add_children([SearchForTarget("2", [0,0,0.08]), RobotReach()])
    
    place_task = py_trees.composites.Sequence("Place Task", memory=True)
    place_task.add_children([SetTargetPosition([-0.22, -0.31, 0.7]), search_and_move_place, OpenGripper(), RobotRetreat(-0.1, 0, 0.02), RobotReach()])
    
    root.add_children([robot_ready, pick_task, place_task])
    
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
        enabled = blackboard.get("robot_enabled")
        
        # Stay idle
        if action == "idle" or not enabled:
            qd = np.zeros(8)
            robot.qd = qd
            controller.step_env()
        # Move to ready position
        elif action == "init":
            qd = controller.move_to_start_position()
            if qd is not None:
                robot.qd = qd
            if not controller.step_env():
                blackboard.set("robot_action", "idle")
        # Move to assigned target  
        elif action == "move_to_target":
            lock.acquire()
            qd = controller.step_robot()
            lock.release()
            if qd is not None:
                robot.qd = qd
            if not controller.step_env():
                blackboard.set("robot_action", "idle")
    
    controller.hold_env()


def get_user_input():
    while True:
        user_command = input("Command: ").split()
        blackboard = py_trees.blackboard.Blackboard()
        if len(user_command) == 1:
            if user_command[0] == "go":
                blackboard.set("robot_enabled", True)
            elif user_command[0] == "stop":
                blackboard.set("robot_enabled", False)
                

if __name__ == "__main__":
    print("Starting behavior tree and control loop...")
    robot.q[2:] = robot.qr[2:] * 1.2
    
    blackboard = py_trees.blackboard.Blackboard()
    blackboard.set("robot_action", "idle")
    blackboard.set("running", True)
    blackboard.set("robot_enabled", False)
    blackboard.set("gripper_status", 0x01) # will be set via ROS callback
    
    blackboard.set("markers", {"3": [1, 1, 0.7], "4": [-2, 0, 0.6]})
    
    input_thread = threading.Thread(target=get_user_input, daemon=True)
    input_thread.start()

    # Create and start behavior tree thread
    bt = create_tree()
    bt_thread = threading.Thread(target=run_bt, args=(bt,blackboard), daemon=True)
    bt_thread.start()
    
    
    dot_graph = py_trees.display.dot_tree(bt.root, with_blackboard_variables=True)
    dot_graph.set_name("my_behavior_tree")
    with io.open("pick-and-place-sim-blackboard.dot", "w", encoding="utf-8") as f:
        f.write(dot_graph.to_string())

    control_loop(blackboard)