import time
import threading
import py_trees

# ----------------------------------------
# Blackboard
# ----------------------------------------

blackboard = py_trees.blackboard.Blackboard()
blackboard.robot_action = "idle"  # Options: "move_to_target", "stop", etc.
blackboard.target_position = (5.0, 5.0)  # Dummy target position
blackboard.current_position = (0.0, 0.0)  # Will update during simulation

# ----------------------------------------
# Dummy Helpers
# ----------------------------------------

def simulate_get_distance_to_target():
    # Simulate the robot moving towards the target
    x, y = blackboard.current_position
    tx, ty = blackboard.target_position
    dx, dy = tx - x, ty - y
    distance = (dx**2 + dy**2)**0.5

    # Simulate movement by nudging position if moving
    if blackboard.robot_action == "move_to_target":
        step_size = 0.1
        if distance > step_size:
            new_x = x + step_size * dx / distance
            new_y = y + step_size * dy / distance
            blackboard.current_position = (new_x, new_y)
        else:
            blackboard.current_position = (tx, ty)  # Arrived

    return distance

# ----------------------------------------
# Behavior Tree Nodes
# ----------------------------------------

class DecideMove(py_trees.behaviour.Behaviour):
    def __init__(self, name):
        super().__init__(name)

    def update(self):
        distance = simulate_get_distance_to_target()
        if distance > 0.5:  # Arbitrary threshold
            blackboard.robot_action = "move_to_target"
            print("[BT] Decided to move to target")
            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.FAILURE

class StopMoving(py_trees.behaviour.Behaviour):
    def __init__(self, name):
        super().__init__(name)

    def update(self):
        blackboard.robot_action = "stop"
        print("[BT] Decided to stop")
        return py_trees.common.Status.SUCCESS

# ----------------------------------------
# Tree Construction
# ----------------------------------------

def create_tree():
    root = py_trees.composites.Selector("Root Selector", memory=True)
    move = DecideMove("Check if should move")
    stop = StopMoving("Fallback to stop")
    root.add_children([move, stop])
    return py_trees.trees.BehaviourTree(root)

# ----------------------------------------
# Behavior Tree Tick Loop
# ----------------------------------------

def run_bt(tree):
    while True:
        tree.tick()
        time.sleep(0.1)  # 10 Hz

# ----------------------------------------
# Control Loop (Runs fast)
# ----------------------------------------

def control_loop():
    while True:
        action = blackboard.robot_action
        if action == "move_to_target":
            print(f"[CONTROL] Moving towards {blackboard.target_position}, current: {blackboard.current_position}")
        elif action == "stop":
            print(f"[CONTROL] Stopped at {blackboard.current_position}")
        else:
            print(f"[CONTROL] Idle")
        time.sleep(0.01)  # Simulate fast control loop

# ----------------------------------------
# Main Entry
# ----------------------------------------

if __name__ == "__main__":
    print("Starting behavior tree and control loop...")

    # Create and start behavior tree thread
    bt = create_tree()
    bt_thread = threading.Thread(target=run_bt, args=(bt,), daemon=True)
    bt_thread.start()

    # Start control loop (blocking)
    control_loop()