import py_trees
import io

class CheckBattery(py_trees.behaviour.Behaviour):
    def __init__(self, name):
        super(CheckBattery, self).__init__(name)

    def update(self):
        # Simulate battery check
        battery_level = 0.7  # Assume we get this from a sensor
        if battery_level > 0.5:
            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.FAILURE

class MoveForward(py_trees.behaviour.Behaviour):
    def __init__(self, name):
        super(MoveForward, self).__init__(name)

    def update(self):
        print("Moving forward...")
        return py_trees.common.Status.SUCCESS

# Build the Behavior Tree
root = py_trees.composites.Sequence(name="Root Sequence", memory=True)
root.add_child(CheckBattery(name="Check Battery"))
root.add_child(MoveForward(name="Move Forward"))

# Visualize the tree
dot_graph = py_trees.display.dot_tree(root)
dot_graph.set_name("my_behavior_tree")
with io.open("root_sequence.dot", "w", encoding="utf-8") as f:
    f.write(dot_graph.to_string())
# dot_graph = py_trees.display.render_dot_tree(root)
# py_trees.display.render_dot_tree(root, py_trees.common.string_to_visibility_level("0"))