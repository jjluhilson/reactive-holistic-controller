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
from ultralytics import YOLO
import cv2
import numpy as np
import time

def corners2fullbox(box):
    output = np.zeros((4, 2))

    # Center / Width / Height -> BBox corners coordinates
    x_min = box[1]
    x_max = box[3]
    y_min = box[0]
    y_max = box[2]

    # A ------ B
    # | Object |
    # D ------ C

    output[0][0] = x_min
    output[0][1] = y_min

    output[1][0] = x_max
    output[1][1] = y_min

    output[2][0] = x_min
    output[2][1] = y_max

    output[3][0] = x_max
    output[3][1] = y_max

    return output

def main():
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

    # Set the other initialization parameters
    detection_parameters = sl.ObjectDetectionParameters()
    detection_parameters.detection_model = sl.OBJECT_DETECTION_MODEL.CUSTOM_BOX_OBJECTS # Mandatory for this mode
    detection_parameters.enable_tracking = True # Objects will keep the same ID between frames

    if detection_parameters.enable_tracking:
        # Set positional tracking parameters
        positional_tracking_parameters = sl.PositionalTrackingParameters()
        # Enable positional tracking
        zed.enable_positional_tracking(positional_tracking_parameters)

    # Enable object detection with initialization parameters
    zed_error = zed.enable_object_detection(detection_parameters)
    if zed_error != sl.ERROR_CODE.SUCCESS :
        print("enable_object_detection", zed_error, "\nExit program.")
        zed.close()
        exit(-1)

    obj_runtime_param = sl.ObjectDetectionRuntimeParameters()
        
    while True:
        # take image
        zed.grab()

        # Retrieve left image
        image = sl.Mat()
        zed.retrieve_image(image, sl.VIEW.LEFT)
        image_np = image.get_data()[:,:,:3].copy()

        # print(image_np.shape)

        model_n = YOLO("yolo11l.pt")
        results = model_n(image_np, conf=0.6)
        # print(results)
        # print(results)
        if results:
            result = results[0]  # Get the Results object for the first image

            if result.boxes is not None:
                bounding_boxes = result.boxes.xyxy.tolist()
                confidence_scores = result.boxes.conf.tolist()
                class_indices = result.boxes.cls.tolist()

                objects_in = []

                for box, conf, cls_idx in zip(bounding_boxes, confidence_scores, class_indices):
                    # class_name = result.names[int(cls_idx)]
                    # print(f"Detected {class_name} at {box} with confidence {conf:.2f}")
                    x_min, y_min, x_max, y_max = map(int, box)
                    confidence = float(conf)
                    class_id = int(cls_idx)
                    class_name = result.names[class_id]
                    label = f"{class_name}: {confidence:.2f}"

                    # Draw bounding box
                    cv2.rectangle(image_np, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                    # Display label
                    text_x = x_min
                    text_y = y_min - 10 if y_min - 10 > 10 else y_min + 10
                    cv2.putText(image_np, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    

                    tmp = sl.CustomBoxObjectData()
                    # Fill the detections into the correct SDK format
                    tmp.unique_object_id = sl.generate_unique_id()
                    tmp.probability = confidence
                    tmp.label = class_id
                    # print("Box: ", box)
                    # print("Test: ", np.array(box, dtype=int), "\n")
                    # tmp.bounding_box_2d = xywh2abcd(box)
                    tmp.bounding_box_2d = corners2fullbox(box)
                    tmp.is_grounded = False # objects are moving on the floor plane and tracked in 2D only
                    objects_in.append(tmp)
                print("Objects before: ", objects_in)
                zed.ingest_custom_box_objects(objects_in)
                
                objects = sl.Objects() # Structure containing all the detected objects
                zed.retrieve_objects(objects, obj_runtime_param) # Retrieve the 3D tracked objects

                print("Objects: ", objects.object_list)
                for object in objects.object_list:
                    print("help")
                    print("{} {} {}".format(object.id, object.position, object.raw_label))
                print("\n")        

        # Save image
        cv2.imwrite(f"testYOLORGBA.png", image_np)

    

    # Close the camera
    zed.disable_object_detection()
    zed.close()


if __name__ == "__main__":
    main()