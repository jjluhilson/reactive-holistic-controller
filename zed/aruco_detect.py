import cv2
import numpy as np
import sys
import pyzed.sl as sl  # ZED SDK

import signal
import sys

import threading

import rospy
# from std_msgs.msg import Float64MultiArray
from std_msgs.msg import String
import json

quit = False

def detect_aruco_with_zed(zed_image, marker_size, camera_params):
    """
    Detect ArUco markers and estimate their 3D pose using ZED camera parameters.
    
    Args:
        zed_image: ZED image (sl.Mat)
        marker_size: Physical size of the marker in meters (default: 0.05m or 5cm)
        show_output: Whether to display the output image with detections
        
    Returns:
        List of dictionaries containing marker info (id, corners, rvec, tvec)
    """
    
    # Get left camera parameters (you can use right camera if needed)
    left_cam = camera_params.left_cam
    
    # Create camera matrix from ZED parameters
    camera_matrix = np.array([
        [left_cam.fx, 0, left_cam.cx],
        [0, left_cam.fy, left_cam.cy],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # Get distortion coefficients
    dist_coeffs = np.array(left_cam.disto, dtype=np.float32)  # ZED provides 5 distortion coefficients
    
    # Convert ZED image to OpenCV format
    image_cv = zed_image.get_data()
    
    # Convert to grayscale for marker detection
    gray_img = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
    
    # Define the dictionary of ArUco markers we're using
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # this_aruco_parameters = cv2.aruco.DetectorParameters_create()
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
    
    # Detect markers
    corners, ids, rejected = detector.detectMarkers(gray_img)

    # Detect ArUco markers in the video frame
    # (corners, ids, rejected) = cv2.aruco.detectMarkers(
    #   gray_img, aruco_dict, parameters=parameters,
    #   cameraMatrix=camera_matrix, distCoeff=dist_coeffs)

    # print(f"Corners: {corners}")
    
    detected_markers = []
    
    # If markers are detected, estimate their pose
    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedMarkers(gray_img, corners, ids)
        # Estimate pose for each detected marker
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            corners, marker_size, camera_matrix, dist_coeffs)
        
        # Draw the detected markers and their axes
        output_img = image_cv.copy()
        for i in range(len(ids)):
            cv2.drawFrameAxes(gray_img, camera_matrix, dist_coeffs, 
                             rvecs[i], tvecs[i], marker_size * 0.5)
            
            # Store marker information
            marker_info = {
                'id': ids[i][0],
                'corners': corners[i][0],
                'rvec': rvecs[i][0],
                'tvec': tvecs[i][0],
                'position_3d': tvecs[i][0].tolist(),  # [x, y, z] in meters
                'rotation': cv2.Rodrigues(rvecs[i][0])[0]  # Convert to rotation matrix
            }
            detected_markers.append(marker_info)
            
            # Print the 3D position (translation vector)
            # print(f"\nMarker ID {ids[i][0]}:")
            # print(f"Position (x, y, z): {tvecs[i][0]} meters")
            # print(f"Rotation vector (rvec): {rvecs[i][0]}")
            # print(f"Rotation matrix:\n{marker_info['rotation']}")
        
            # output_path = f"aruco_{ids[i][0]}.png"
            # print(corners)
            # print((corners[i][0][0][0], corners[i][0][0][1] - 10))
            # cv2.putText(output_img, f"ID: {ids[i][0]}", (int(corners[i][0][2][0]), int(corners[i][0][2][1]) - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0, 255), 2)
            # cv2.putText(output_img, f"Position: [{tvecs[i][0][2]:.2f} {-tvecs[i][0][0]:.2f} {-tvecs[i][0][1]:.2f}]", (int(corners[i][0][2][0]), int(corners[i][0][2][1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0, 255), 2)
            # cv2.imwrite(output_path, output_img)
    else:
        ...
        # print("No ArUco markers detected in the image.")
    
    return detected_markers

def detection(zed, runtime_parameters, image, camera_params):
    detections = None
    # Grab a new frame
    if zed.grab(runtime_parameters) == sl.ERROR_CODE.SUCCESS:
        # Retrieve left image
        zed.retrieve_image(image, sl.VIEW.LEFT)
        
        # marker_size = 0.075
        marker_size = 0.080

        # Detect markers
        markers = detect_aruco_with_zed(image, marker_size, camera_params)
        # print(f"Markers: {markers} \n\n\n")
        if len(markers) > 0:
            # print(markers)
            detections = {}
            for marker in markers:
                # if (marker['id'] == 0):
                position = [marker['position_3d'][2], -marker['position_3d'][0], -marker['position_3d'][1]]
                # detection = {
                #     "id": int(marker['id']),
                #     "position": position
                # }
                # detections.append(detection)
                detections[str(marker['id'])] = position
        # print(detections, "\n\n\n")

    return detections


def main():
    rospy.init_node('object_position', anonymous=True)
    pos_publisher = rospy.Publisher("/zed/position", String, queue_size=10)

    rate = rospy.Rate(10)


    # Initialize ZED camera
    zed = sl.Camera()
    
    # Set configuration parameters
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD1080
    init_params.camera_fps = 30
    init_params.depth_mode = sl.DEPTH_MODE.PERFORMANCE
    init_params.coordinate_units = sl.UNIT.METER  # We want units in meters
    
    # Open the camera
    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"Error opening ZED camera: {err}")
        exit(1)
    
    # Create ZED image objects
    image = sl.Mat()
    runtime_parameters = sl.RuntimeParameters()

    camera_params = zed.get_camera_information().camera_configuration.calibration_parameters

    while not rospy.is_shutdown():
        detections = detection(zed, runtime_parameters, image, camera_params)
        # if detections is not None:
        print(detections)
        # pos_array = Float64MultiArray()
        # pos_array.data = position
        pos_publisher.publish(json.dumps(detections))
        rospy.loginfo(f"Published detections: {detections}")
        # else:
        #     pos_publisher.publish(json.dumps({}))

        rate.sleep()


    zed.close()
    cv2.destroyAllWindows()


def signal_handler(sig, frame):
    print("User killed program")
    global quit
    if not quit:
        quit = True
    else:
        sys.exit()

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    main()