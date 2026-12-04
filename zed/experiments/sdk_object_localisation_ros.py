########################################################################
#
# Copyright (c) 2022, STEREOLABS.
#
# All rights reserved.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
########################################################################

import pyzed.sl as sl
import cv2
import numpy as np

import rospy
from std_msgs.msg import Float64MultiArray

import threading

bounding_box = None
position = None
id = None

def detector():
    # Create a Camera object
    zed = sl.Camera()

    # Create a InitParameters object and set configuration parameters
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD
    init_params.depth_mode = sl.DEPTH_MODE.PERFORMANCE
    init_params.coordinate_units = sl.UNIT.METER
    init_params.sdk_verbose = 1

    # Open the camera
    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print("Camera Open : "+repr(err)+". Exit program.")
        exit()

    obj_param = sl.ObjectDetectionParameters()
    obj_param.enable_tracking=True
    obj_param.enable_segmentation=True
    obj_param.detection_model = sl.OBJECT_DETECTION_MODEL.MULTI_CLASS_BOX_MEDIUM

    if obj_param.enable_tracking :
        positional_tracking_param = sl.PositionalTrackingParameters()
        #positional_tracking_param.set_as_static = True
        zed.enable_positional_tracking(positional_tracking_param)

    print("Object Detection: Loading Module...")

    err = zed.enable_object_detection(obj_param)
    if err != sl.ERROR_CODE.SUCCESS :
        print("Enable object detection : "+repr(err)+". Exit program.")
        zed.close()
        exit()

    objects = sl.Objects()
    obj_runtime_param = sl.ObjectDetectionRuntimeParameters()
    obj_runtime_param.detection_confidence_threshold = 40

    iter = 0
    while iter < 100:
    # while True:
        zed.grab()
        zed.retrieve_objects(objects, obj_runtime_param)
        if objects.is_new :
            obj_array = objects.object_list
            # print(str(len(obj_array))+" Object(s) detected\n")
            if len(obj_array) > 0 :
                # first_object = obj_array[0]
                
                global id
                object = None
                if (id == None):
                    object = obj_array[0]
                    id = object.id
                else:
                    for obj in obj_array:
                        if (obj.id == id):
                            object = obj
                if object is not None:
                    # print("First object attributes:")
                    # print(" Label '"+repr(first_object.label)+"' (conf. "+str(int(first_object.confidence))+"/100)")
                    # if obj_param.enable_tracking :
                    #     print(" Tracking ID: "+str(int(first_object.id))+" tracking state: "+repr(first_object.tracking_state)+" / "+repr(first_object.action_state))
                    global position
                    position = object.position
                    velocity = object.velocity
                    dimensions = object.dimensions
                    # print(" 3D position: [{0},{1},{2}]\n Velocity: [{3},{4},{5}]\n 3D dimensions: [{6},{7},{8}]".format(position[0],position[1],position[2],velocity[0],velocity[1],velocity[2],dimensions[0],dimensions[1],dimensions[2]))
                    # if first_object.mask.is_init():
                    #     print(" 2D mask available")

                    # print(" Bounding Box 2D ")
                    bounding_box_2d = object.bounding_box_2d
                    # for it in bounding_box_2d :
                    #     print("    "+str(it),end='')
                    # print("\n Bounding Box 3D ")
                    global bounding_box
                    if (object.id == id):
                        bounding_box = object.bounding_box
                    # for it in bounding_box :
                    #     print("    "+str(it),end='')

        iter = iter +1
    
        # Retrieve left image
        image = sl.Mat()
        zed.retrieve_image(image, sl.VIEW.LEFT)
        image_np = image.get_data()

        # Draw bounding boxes
        for obj in obj_array:
            bbox = obj.bounding_box_2d
            pt1 = (int(bbox[0][0]), int(bbox[0][1]))
            pt2 = (int(bbox[2][0]), int(bbox[2][1]))
            cv2.rectangle(image_np, pt1, pt2, color=(0,255,0,255), thickness=2)
            label_text = str(obj.sublabel)
            cv2.putText(image_np, label_text, (pt1[0], pt1[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0, 255), 2)

        # Save image
        print(f"Writing image {iter}")
        cv2.imwrite(f"zed_detect_default_{iter}.png", image_np)
        

        # Close the camera
        # zed.disable_object_detection()
        # zed.close()

def main():
    rospy.init_node('bb_array_publisher')
    # pub = rospy.Publisher('/zed/bounding_box', Float64MultiArray, queue_size=10)
    pub = rospy.Publisher('/zed/position', Float64MultiArray, queue_size=10)
    rate = rospy.Rate(10)  # Publish at 10 Hz
    
    # Create and start the thread for your infinite loop
    thread = threading.Thread(target=detector)
    thread.daemon = True  # Allow the main program to exit even if the thread is running
    thread.start()

    global bounding_box
    global position

    while not rospy.is_shutdown():
        # print(bounding_box)
        if bounding_box is not None:
            # bb_array = Float64MultiArray()
            # bb_array.data = bounding_box.flatten()
            # pub.publish(bb_array)
            pos_array = Float64MultiArray()
            pos_array.data = position
            pub.publish(pos_array)

        rate.sleep()


if __name__ == "__main__":
    main()