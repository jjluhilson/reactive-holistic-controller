# terminal_input_publisher.py
import rospy
from geometry_msgs.msg import Twist

def get_twist_from_terminal():
    """Gets linear and angular velocities from the terminal."""
    try:
        linear_x = float(input("Enter linear velocity (x): "))
        linear_y = float(input("Enter linear velocity (y): "))
        linear_z = float(input("Enter linear velocity (z): "))
        angular_x = float(input("Enter angular velocity (x): "))
        angular_y = float(input("Enter angular velocity (y): "))
        angular_z = float(input("Enter angular velocity (z): "))
        return linear_x, linear_y, linear_z, angular_x, angular_y, angular_z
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
            linear_x, linear_y, linear_z, angular_x, angular_y, angular_z = velocities

            twist_msg = Twist()
            twist_msg.linear.x = linear_x
            twist_msg.linear.y = linear_y
            twist_msg.linear.z = linear_z
            twist_msg.angular.x = angular_x
            twist_msg.angular.y = angular_y
            twist_msg.angular.z = angular_z

            pub.publish(twist_msg)
            rospy.loginfo(f"Published: Linear=({linear_x:.2f}, {linear_y:.2f}, {linear_z:.2f}), Angular=({angular_x:.2f}, {angular_y:.2f}, {angular_z:.2f})")

        rate.sleep()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass