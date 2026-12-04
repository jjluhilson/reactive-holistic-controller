# ZED object localisation

Localisation scripts for the project's ZED stereoscopic camera, using Stereolabs' ZED SDK through its `pyzed.sl` Python API. The retained implementations show the approaches explored during development: the ZED SDK's built-in detector, YOLO with stereo depth, and the final single-lens ArUco approach.

## Final approach

[`aruco_detect.py`](./aruco_detect.py) is the localisation script used for the physical pick-and-place experiments. It uses the left camera image, calibrated camera parameters, and the known marker size to estimate 3D ArUco marker positions. The `DICT_4X4_50` marker dictionary is used with an 80 mm marker size.

Detections are published on `/zed/position` as `std_msgs/String` messages containing a JSON mapping from marker IDs to 3D positions in metres, or `null` when no markers are detected. The physical pick-and-place scripts consume these messages.

Earlier experiments combined YOLO detection with stereo depth for 3D object localisation. As discussed in the [thesis](../thesis/thesis.pdf), localisation became unreliable when the object was too close to the camera during grasping. The final approach therefore uses single-lens ArUco detection.

## Earlier approaches

The scripts in `experiments/` preserve distinct localisation methods and diagnostics from development. All YOLO implementations targeted the lab's teddy bear.

| Script | Purpose |
| --- | --- |
| [`sdk_object_localisation_ros.py`](./experiments/sdk_object_localisation_ros.py) | Uses Stereolabs' built-in object detector and tracking to publish a target's 3D position over ROS |
| [`yolo_sdk_localisation_ros.py`](./experiments/yolo_sdk_localisation_ros.py) | Supplies YOLO detections to the SDK for 3D localisation and publishes the target's position over ROS |
| [`yolo_sdk_diagnostics.py`](./experiments/yolo_sdk_diagnostics.py) | Inspects YOLO-to-SDK detections and tracking, saving annotated left images and corresponding right images |
| [`capture_stereo_depth.py`](./experiments/capture_stereo_depth.py) | Captures the raw stereo depth map for inspection independently of object detection |
| [`yolo_depth_localisation.py`](./experiments/yolo_depth_localisation.py) | Computes positions directly from median stereo depth within YOLO bounding boxes and the camera calibration |

The ROS experiments publish `Float64MultiArray` messages; the final pick-and-place scripts use the marker-ID JSON messages from `aruco_detect.py`.

The YOLO weights (`yolo11l.pt`, `yolo11n.pt`, and `yolov8m.pt`) remain beside the experimental scripts. They are public pretrained models from Ultralytics ([YOLO11](https://docs.ultralytics.com/models/yolo11/), [YOLOv8](https://docs.ultralytics.com/models/yolov8/)). `yolo11l.pt` is the default; alternatives can be selected with `--weights`. [`output_images/`](./output_images/) contains captured examples from development, including classification failures, close-range stereo results, and ArUco detections.

Example of successful YOLO detection and 3D localisation of the lab’s teddy bear:

![Successful YOLO detection and 3D localisation of the lab's teddy bear](./output_images/teddy_0_512_true.png)

## Running

The scripts require the physical camera and its configured environment, including the ZED SDK Python bindings and OpenCV. The final ArUco script also requires ROS and OpenCV's ArUco support. From the repository root:

```bash
python3 zed/aruco_detect.py
```

The YOLO experiments additionally use Ultralytics/PyTorch. Run them from `zed/experiments/` so their relative model-weight paths resolve. For example, to inspect the direct depth-map approach without ROS:

```bash
cd zed/experiments
python3 yolo_depth_localisation.py
```
