# terminal_joint_vel_publisher.py
import rospy
from std_msgs.msg import Float64MultiArray

def get_joint_velocities_from_terminal():
    """Gets 6 joint velocities from the terminal."""
    try:
        velocities_str = input("Enter 6 joint velocities (separated by spaces): ").split()
        if len(velocities_str) != 6:
            print("Please enter exactly 6 velocity values.")
            return None
        velocities = [float(v) for v in velocities_str]
        return velocities
    except ValueError:
        print("Invalid input. Please enter numeric values separated by spaces.")
        return None

def main():
    """Initializes the ROS node and publishes Float64MultiArray messages."""
    rospy.init_node('terminal_joint_vel_publisher')
    pub = rospy.Publisher('/joint_group_vel_controller/command', Float64MultiArray, queue_size=10)
    rate = rospy.Rate(10)  # Publish at 10 Hz

    print("Ready to publish joint velocities to /joint_group_vel_controller/command.")
    print("Enter 6 joint velocities separated by spaces when prompted.")
    print("Press Ctrl+C to exit.")

    while not rospy.is_shutdown():
        joint_velocities = get_joint_velocities_from_terminal()
        if joint_velocities:
            velocity_array = Float64MultiArray()
            velocity_array.data = joint_velocities
            pub.publish(velocity_array)
            rospy.loginfo(f"Published joint velocities: {joint_velocities}")

        rate.sleep()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass