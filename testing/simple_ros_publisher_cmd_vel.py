# terminal_input_publisher.py
import rospy
from geometry_msgs.msg import Twist

def get_twist_from_terminal():
    """Gets linear and angular velocities from the terminal."""
    try:
        linear_x = float(input("Enter linear velocity (x): "))
        angular_z = float(input("Enter angular velocity (z): "))
        return linear_x, angular_z
    except ValueError:
        print("Invalid input. Please enter numeric values.")
        return None

def main():
    """Initializes the ROS node and publishes Twist messages."""
    rospy.init_node('terminal_cmd_vel_publisher')
    pub = rospy.Publisher('cmd_vel', Twist, queue_size=10)
    rate = rospy.Rate(10)  # Publish at 10 Hz

    print("Ready to publish cmd_vel commands. Enter velocities when prompted.")
    print("Press Ctrl+C to exit.")

    while not rospy.is_shutdown():
        velocities = get_twist_from_terminal()
        if velocities:
            linear_x, angular_z = velocities

            twist_msg = Twist()
            twist_msg.linear.x = linear_x # min 0.05
            twist_msg.angular.z = angular_z # min 0.07

            pub.publish(twist_msg)
            rospy.loginfo(f"Published: Linear=({linear_x:.2f}), Angular=({angular_z:.2f})")

        rate.sleep()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass