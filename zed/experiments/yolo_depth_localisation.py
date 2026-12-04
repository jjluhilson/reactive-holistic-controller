#!/usr/bin/env python3

import sys
import numpy as np

import argparse
import torch
import cv2
import pyzed.sl as sl
from ultralytics import YOLO

from threading import Lock, Thread
from time import sleep

# import ogl_viewer.viewer as gl
# import cv_viewer.tracking_viewer as cv_viewer

lock = Lock()
run_signal = False
exit_signal = False


def xywh2abcd(xywh):
    output = np.zeros((4, 2))

    xywh[2:] *= 0.5

    # Center / Width / Height -> BBox corners coordinates
    x_min = (xywh[0] - 0.5*xywh[2]) #* im_shape[1]
    x_max = (xywh[0] + 0.5*xywh[2]) #* im_shape[1]
    y_min = (xywh[1] - 0.5*xywh[3]) #* im_shape[0]
    y_max = (xywh[1] + 0.5*xywh[3]) #* im_shape[0]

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

def torch_thread(model, img_size, conf_thres=0.2, iou_thres=0.45):
    global image_net, exit_signal, run_signal, detections

    print("Initializing Network...")

    while not exit_signal:
        if run_signal:
            lock.acquire()

            img = cv2.cvtColor(image_net, cv2.COLOR_BGRA2RGB)
            detections = model.predict(img, save=False, imgsz=img_size, conf=conf_thres, iou=iou_thres)[0].cpu().numpy().boxes
            # print(detections)
            lock.release()
            run_signal = False
        sleep(0.01)

def render_2D(image, image_scale, detections, depth_image, camera_params, model):
    for det in detections:
        # Scale bounding box coordinates
        bbox = xywh2abcd(det.xywh[0])
        x_min = int(bbox[0][0] * image_scale[0])
        y_min = int(bbox[0][1] * image_scale[1])
        x_max = int(bbox[1][0] * image_scale[0])
        y_max = int(bbox[3][1] * image_scale[1])
        
        x_min_unscaled = int(bbox[0][0])
        y_min_unscaled = int(bbox[0][1])
        x_max_unscaled = int(bbox[1][0])
        y_max_unscaled = int(bbox[3][1])


        depth_box = depth_image[y_min_unscaled:y_max_unscaled, x_min_unscaled:x_max_unscaled]
        obj_depth = np.median(depth_box)

        if (model.names[det.cls[0]] == "teddy bear"):
            output_path = f"output_frame_test_depth_crop.png"
            cv2.imwrite(output_path, depth_box)

        fx, fy, cx, cy = camera_params.left_cam.fx, camera_params.left_cam.fy, camera_params.left_cam.cx, camera_params.left_cam.cy

        center_x = det.xywh[0][0]
        center_y = det.xywh[0][1]
        x = (center_x - cx) * obj_depth / fx
        y = (center_y - cy) * obj_depth / fy
        z = obj_depth

        position = [x / 1000, y / 1000, z / 1000]

        # Draw bounding box
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0, 255), 2)
        # print("id: ", obj.id, "label raw: ", obj.raw_label, "label: ", label)
        # Put label and confidence
        label_text = f"{model.names[det.cls[0]]} {position} {det.conf[0]:.2f}"
        cv2.putText(image, label_text, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0, 255), 2)

def main():
    global image_net, exit_signal, run_signal, detections

    model = YOLO(opt.weights)

    capture_thread = Thread(target=torch_thread, kwargs={'model': model, 'img_size': opt.img_size, "conf_thres": opt.conf_thres})
    capture_thread.start()

    print("Initializing Camera...")

    zed = sl.Camera()

    input_type = sl.InputType()
    if opt.svo is not None:
        input_type.set_from_svo_file(opt.svo)

    # Create a InitParameters object and set configuration parameters
    init_params = sl.InitParameters(input_t=input_type, svo_real_time_mode=True)
    init_params.coordinate_units = sl.UNIT.METER
    init_params.depth_minimum_distance = 0.3 * 1000
    init_params.depth_maximum_distance = 5.0 * 1000
    init_params.camera_fps = 30
    init_params.depth_mode = sl.DEPTH_MODE.ULTRA  # QUALITY
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    init_params.depth_maximum_distance = 50

    runtime_params = sl.RuntimeParameters()
    status = zed.open(init_params)

    if status != sl.ERROR_CODE.SUCCESS:
        print(repr(status))
        exit()

    image_left_tmp = sl.Mat()

    print("Initialized Camera")

    positional_tracking_parameters = sl.PositionalTrackingParameters()
    # If the camera is static, uncomment the following line to have better performances and boxes sticked to the ground.
    # positional_tracking_parameters.set_as_static = True
    zed.enable_positional_tracking(positional_tracking_parameters)

    obj_param = sl.ObjectDetectionParameters()
    obj_param.detection_model = sl.OBJECT_DETECTION_MODEL.CUSTOM_BOX_OBJECTS
    obj_param.enable_tracking = False
    zed.enable_object_detection(obj_param)

    # Display
    camera_infos = zed.get_camera_information()
    camera_res = camera_infos.camera_configuration.resolution

    camera_params = zed.get_camera_information().camera_configuration.calibration_parameters
    
    image_left = sl.Mat()
    depth = sl.Mat()

    # Utilities for 2D display
    display_resolution = sl.Resolution(min(camera_res.width, 1280), min(camera_res.height, 720))
    image_scale = [display_resolution.width / camera_res.width, display_resolution.height / camera_res.height]
    image_left_ocv = np.full((display_resolution.height, display_resolution.width, 4), [245, 239, 239, 255], np.uint8)



    frame_count = 0

    while not exit_signal:
        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            # -- Get the image
            lock.acquire()
            zed.retrieve_image(image_left, sl.VIEW.LEFT)
            zed.retrieve_measure(depth, sl.MEASURE.DEPTH)

            image_net = image_left.get_data()
            lock.release()
            run_signal = True


            depth_image = depth.get_data()
            depth_image = np.nan_to_num(depth_image, nan=50000, posinf=50000, neginf=0)

            if (depth_image.shape != image_net.shape[:3]):
                print(f"depth: {depth_image.shape}\tim: {image_net.shape}")

            # -- Detection running on the other thread
            while run_signal:
                sleep(0.001)

            # Wait for detections
            lock.acquire()
            det = detections
            lock.release()

            # 2D rendering
            np.copyto(image_left_ocv, image_left.get_data())
            render_2D(image_left_ocv, image_scale, det, depth_image, camera_params, model)
            # global_image = cv2.hconcat([image_left_ocv, image_track_ocv])

            output_path = f"output_frame_test_{frame_count}.png"
            cv2.imwrite(output_path, image_left_ocv)
            print(f"Saved frame {frame_count} to {output_path}")

            output_path = f"output_frame_test_depth_{frame_count}.png"
            cv2.imwrite(output_path, depth_image)
            # print(f"Saved frame {frame_count} to {output_path}")
            frame_count += 1

            # cv2.imshow("ZED | 2D View and Birds View", global_image)
            # key = cv2.waitKey(10)
            # if key == 27:
            #     exit_signal = True
        else:
            exit_signal = True

    # viewer.exit()
    exit_signal = True
    zed.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # parser.add_argument('--weights', type=str, default='yolov8m.pt', help='model.pt path(s)')
    parser.add_argument('--weights', type=str, default='yolo11l.pt', help='model.pt path(s)')
    parser.add_argument('--svo', type=str, default=None, help='optional svo file')
    parser.add_argument('--img_size', type=int, default=416, help='inference size (pixels)')
    parser.add_argument('--conf_thres', type=float, default=0.4, help='object confidence threshold')
    opt = parser.parse_args()

    with torch.no_grad():
        main()