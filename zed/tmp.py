import pyzed.sl as sl
import cv2
import numpy as np
import os

import time

def main():
    # Create a Camera object
    zed = sl.Camera()

    # Create a InitParameters object and set configuration parameters
    init_params = sl.InitParameters()
    init_params.depth_mode = sl.DEPTH_MODE.PERFORMANCE
    init_params.coordinate_units = sl.UNIT.METER
    init_params.sdk_verbose = 1

    # Open the camera
    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print("Camera Open : "+repr(err)+". Exit program.")
        exit()

    obj_param = sl.ObjectDetectionParameters()
    obj_param.enable_tracking = True
    obj_param.enable_segmentation = True
    obj_param.detection_model = sl.OBJECT_DETECTION_MODEL.MULTI_CLASS_BOX_MEDIUM

    if obj_param.enable_tracking:
        positional_tracking_param = sl.PositionalTrackingParameters()
        zed.enable_positional_tracking(positional_tracking_param)

    print("Object Detection: Loading Module...")

    err = zed.enable_object_detection(obj_param)
    if err != sl.ERROR_CODE.SUCCESS:
        print("Enable object detection : "+repr(err)+". Exit program.")
        zed.close()
        exit()

    objects = sl.Objects()
    obj_runtime_param = sl.ObjectDetectionRuntimeParameters()
    obj_runtime_param.detection_confidence_threshold = 40

    # Create a directory to save images
    output_dir = "output_images"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    iter = 0
    while True:
        # Grab an image
        if zed.grab() == sl.ERROR_CODE.SUCCESS:
            # Retrieve the left image
            image = sl.Mat()
            zed.retrieve_image(image, sl.VIEW.LEFT)

            # Convert the image to a numpy array
            image_ocv = image.get_data()

            # Retrieve objects
            zed.retrieve_objects(objects, obj_runtime_param)

            if objects.is_new:
                obj_array = objects.object_list
                print(str(len(obj_array))+" Object(s) detected\n")

                for obj in obj_array:
                    print("Object attributes:")
                    print(" Label '"+repr(obj.label)+"' (conf. "+str(int(obj.confidence))+"/100)")
                    if obj_param.enable_tracking:
                        print(" Tracking ID: "+str(int(obj.id))+" tracking state: "+repr(obj.tracking_state)+" / "+repr(obj.action_state))
                    position = obj.position
                    velocity = obj.velocity
                    dimensions = obj.dimensions
                    print(" 3D position: [{0},{1},{2}]\n Velocity: [{3},{4},{5}]\n 3D dimensions: [{6},{7},{8}]".format(position[0],position[1],position[2],velocity[0],velocity[1],velocity[2],dimensions[0],dimensions[1],dimensions[2]))
                    if obj.mask.is_init():
                        print(" 2D mask available")

                    # Draw bounding box
                    bounding_box_2d = obj.bounding_box_2d
                    cv2.rectangle(image_ocv, (int(bounding_box_2d[0][0]), int(bounding_box_2d[0][1])), (int(bounding_box_2d[2][0]), int(bounding_box_2d[2][1])), (0, 255, 0), 2)

            # Save the image with bounding boxes
            output_path = os.path.join(output_dir, f"image_0.jpg")
            cv2.imwrite(output_path, image_ocv)
            print(f"Saved image {iter} with bounding boxes")

            time.sleep(2)

            iter += 1

        # Exit loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Close the camera
    zed.disable_object_detection()
    zed.close()

if __name__ == "__main__":
    main()
