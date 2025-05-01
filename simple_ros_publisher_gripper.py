# terminal_gripper_command_publisher.py
import rospy
from std_msgs.msg import Float64MultiArray

def get_gripper_command_from_terminal():
    """Gets 3 gripper command values from the terminal."""
    try:
        command_str = input("Enter 3 gripper command values separated by spaces: ").split()
        if len(command_str) != 3:
            print("Please enter exactly 3 command values.")
            return None
        command_values = [float(c) for c in command_str]
        # Basic validation for the range [0, 100]
        for val in command_values:
            if not 0.0 <= val <= 100.0:
                print("Command values should be within the range [0.0, 100.0].")
                return None
        return command_values
    except ValueError:
        print("Invalid input. Please enter numeric values separated by spaces.")
        return None

def main():
    """Initializes the ROS node and publishes Float64MultiArray messages for the Robotiq gripper."""
    rospy.init_node('terminal_gripper_command_publisher')
    pub = rospy.Publisher('/robotiq_3f_gripper_modbus_tcp_node/robotiq_3f_hand_simple_controller/command', Float64MultiArray, queue_size=10)
    rate = rospy.Rate(10)  # Publish at 10 Hz

    print("Ready to publish gripper commands to /robotiq_3f_gripper_modbus_tcp_node/robotiq_3f_hand_simple_controller/command.")
    print("Enter 3 command values separated by spaces.")
    print("Press Ctrl+C to exit.")

    while not rospy.is_shutdown():
        gripper_command = get_gripper_command_from_terminal()
        if gripper_command:
            command_array = Float64MultiArray()
            command_array.data = [float(val) for val in gripper_command]  # Ensure they are float32
            pub.publish(command_array)
            rospy.loginfo(f"Published gripper command: {gripper_command[0]:.2f}, {gripper_command[1]:.2f}, {gripper_command[2]:.2f}")

        rate.sleep()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass