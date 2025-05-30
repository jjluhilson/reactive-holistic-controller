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


def xywh2abcd(xywh, im_shape):
    output = np.zeros((4, 2))

    # xywh[2:] *= 0.5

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

def detections_to_custom_box(detections, im0):
    output = []
    for i, det in enumerate(detections):
        xywh = det.xywh[0]

        # Creating ingestable objects for the ZED SDK
        obj = sl.CustomBoxObjectData()
        obj.unique_object_id = sl.generate_unique_id()
        obj.bounding_box_2d = xywh2abcd(xywh, im0.shape)
        obj.label = det.cls[0]

        obj.probability = det.conf
        # obj.probability = 0.8
        obj.is_grounded = False
        # 
        output.append(obj)
    return output


def torch_thread(model, img_size, conf_thres=0.2, iou_thres=0.45):
    global image_net, exit_signal, run_signal, detections

    print("Initializing Network...")

    while not exit_signal:
        if run_signal:
            lock.acquire()

            img = cv2.cvtColor(image_net, cv2.COLOR_BGRA2RGB)
            # https://docs.ultralytics.com/modes/predict/#video-suffixes
            det = model.predict(img, save=False, imgsz=img_size, conf=conf_thres, iou=iou_thres)[0].cpu().numpy().boxes
            # print("T: ", det[0].cls[0])
            # print("TEST325: ", model.names[det[0].cls[0]])

            # ZED CustomBox format (with inverse letterboxing tf applied)
            for det1 in det:
                print("actual id: ", det1.id, "actual cls: ", det1.cls[0], "actual label: ", model.names[det1.cls[0]])
            detections = detections_to_custom_box(det, image_net)
            
            for det1 in detections:
                print("outputted cls: ", det1.label, "outputted label: ", model.names[det1.label])
            lock.release()
            run_signal = False
        sleep(0.01)

def render_2D(image, image_scale, objects, enable_tracking, model):
    i = 0
    for obj in objects.object_list:
        print("i: ", i)
        i = i+1
        bbox = obj.bounding_box_2d
        label = model.names[obj.raw_label]


        # Scale bounding box coordinates
        x_min = int(bbox[0][0] * image_scale[0])
        y_min = int(bbox[0][1] * image_scale[1])
        x_max = int(bbox[1][0] * image_scale[0])
        y_max = int(bbox[3][1] * image_scale[1])
        
        if (obj.raw_label == 77):
            for attribute in dir(obj):
                value = getattr(obj, attribute)
                print(f"{attribute}: {value}")

        if label == "teddy bear" and obj.position[0] < 1.6:
            # Draw bounding box
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0, 255), 2)
            print("label raw: ", obj.raw_label, "label: ", label, "position", obj.position, "conf", obj.confidence)
            # Put label and confidence
            # label_text = f"{label} {obj.position_covariance[5]} {obj.confidence:.2f} {obj.position[2]:.2f}"
            label_text = f"{label} {obj.confidence:.2f}"
            cv2.putText(image, label_text, (x_min, y_min - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0, 255), 2)

            if enable_tracking and obj.tracking_state:
                # Draw tracking ID
                track_id = obj.id
                cv2.putText(image, f"ID: {track_id}", (x_min, y_min - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255, 255), 2)
                cv2.putText(image, f"Position: [{obj.position[0]:.3f} {obj.position[1]:.3f} {obj.position[2]:.3f}]", (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0, 255), 2)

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
    init_params.depth_mode = sl.DEPTH_MODE.ULTRA  # QUALITY
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD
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
    obj_param.enable_tracking = True
    zed.enable_object_detection(obj_param)

    objects = sl.Objects()
    obj_runtime_param = sl.ObjectDetectionRuntimeParameters()

    # Display
    camera_infos = zed.get_camera_information()
    camera_res = camera_infos.camera_configuration.resolution
    # Create OpenGL viewer
    # viewer = gl.GLViewer()
    point_cloud_res = sl.Resolution(min(camera_res.width, 720), min(camera_res.height, 404))
    point_cloud_render = sl.Mat()
    # viewer.init(camera_infos.camera_model, point_cloud_res, obj_param.enable_tracking)
    point_cloud = sl.Mat(point_cloud_res.width, point_cloud_res.height, sl.MAT_TYPE.F32_C4, sl.MEM.CPU)
    image_left = sl.Mat()



    image_right = sl.Mat()



    # Utilities for 2D display
    display_resolution = sl.Resolution(min(camera_res.width, 1280), min(camera_res.height, 720))
    image_scale = [display_resolution.width / camera_res.width, display_resolution.height / camera_res.height]
    image_left_ocv = np.full((display_resolution.height, display_resolution.width, 4), [245, 239, 239, 255], np.uint8)


    image_right_ocv = np.full((display_resolution.height, display_resolution.width, 4), [245, 239, 239, 255], np.uint8)

    # Utilities for tracks view
    camera_config = camera_infos.camera_configuration
    tracks_resolution = sl.Resolution(400, display_resolution.height)
    # track_view_generator = cv_viewer.TrackingViewer(tracks_resolution, camera_config.fps, init_params.depth_maximum_distance)
    # track_view_generator.set_camera_calibration(camera_config.calibration_parameters)
    image_track_ocv = np.zeros((tracks_resolution.height, tracks_resolution.width, 4), np.uint8)
    # Camera pose
    cam_w_pose = sl.Pose()

    frame_count = 0

    while not exit_signal:
        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            # -- Get the image
            lock.acquire()
            zed.retrieve_image(image_left_tmp, sl.VIEW.LEFT)
            image_net = image_left_tmp.get_data()
            lock.release()
            run_signal = True

            # -- Detection running on the other thread
            while run_signal:
                sleep(0.001)

            # Wait for detections
            print(f"ingesting {len(detections)} objects")
            lock.acquire()
            # -- Ingest detections

            # for det1 in detections:
            #     print("outputted cls2: ", det1.label, "outputted label2: ", model.names[det1.label])
            zed.ingest_custom_box_objects(detections)
            lock.release()
            zed.retrieve_objects(objects, obj_runtime_param)
            print(f"retrieved {len(objects.object_list)} objects. Test {objects.is_new}")

            # for det1 in objects.object_list:
            #     print("outputted cls3: ", det1.raw_label, "outputted label3: ", model.names[det1.raw_label])
            # -- Display
            # Retrieve display data
            zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA, sl.MEM.CPU, point_cloud_res)
            point_cloud.copy_to(point_cloud_render)
            zed.retrieve_image(image_left, sl.VIEW.LEFT, sl.MEM.CPU, display_resolution)
            zed.get_position(cam_w_pose, sl.REFERENCE_FRAME.WORLD)


            zed.retrieve_image(image_right, sl.VIEW.RIGHT, sl.MEM.CPU, display_resolution)

            # 2D rendering
            np.copyto(image_left_ocv, image_left.get_data())


            np.copyto(image_right_ocv, image_right.get_data())


            render_2D(image_left_ocv, image_scale, objects, obj_param.enable_tracking, model)
            global_image = cv2.hconcat([image_left_ocv, image_track_ocv])
            # Tracking view
            # track_view_generator.generate_view(objects, cam_w_pose, image_track_ocv, objects.is_tracked)

            output_path = f"detection_img_{frame_count}.png"
            cv2.imwrite(output_path, global_image)
            output_path = f"detection_img_{frame_count}_right.png"
            cv2.imwrite(output_path, image_right_ocv)
            print(f"Saved frame {frame_count} to {output_path}")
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
    parser.add_argument('--conf_thres', type=float, default=0.6, help='object confidence threshold')
    opt = parser.parse_args()

    with torch.no_grad():
        main()