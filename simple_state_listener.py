import rospy
from std_msgs.msg import String
from nav_msgs.msg import Odometry
import threading
import time

# Global variable to hold the latest received ROS data
ros_data = None

def my_infinite_loop():
    """Your custom code that runs in an infinite loop."""
    global ros_data
    while True:
        if ros_data is not None:
            rospy.loginfo(f"Received: {ros_data.pose.pose.position.x}")
            # Process the latest ROS data here
            # print(f"Processing ROS data: {ros_data.data}")
            # Reset ros_data after processing if you only want to process new data
            # ros_data = None
        else:
            ...
            # print("No ROS data received yet...")
        time.sleep(0.1)  # Add a small delay to avoid busy-waiting

def callback(msg):
    """Callback function to receive ROS messages."""
    global ros_data
    ros_data = msg
    rospy.loginfo(f"Received 1: {msg.pose.pose.position.x}")

def main():
    """Main function to initialize ROS and start the threads."""
    rospy.init_node('data_processor', anonymous=True)
    rospy.Subscriber("/rtabmap/odom", Odometry, callback)

    # Create and start the thread for your infinite loop
    thread = threading.Thread(target=my_infinite_loop)
    thread.daemon = True  # Allow the main program to exit even if the thread is running
    thread.start()

    # Keep the main thread alive to allow the subscriber to receive messages
    rospy.spin()

if __name__ == '__main__':
    main()