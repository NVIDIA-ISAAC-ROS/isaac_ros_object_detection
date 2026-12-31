# Isaac ROS Object Detection

NVIDIA-accelerated, deep learned model support for object detection including DetectNet.

<div align="center"><img alt="original image" src="https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/.github/release-5.2/resources/isaac_ros_docs/repositories_and_packages/isaac_ros_object_detection/isaac_ros_object_detection_example.png/" width="300px"/>
<img alt="bounding box predictions using DetectNet" src="https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/.github/release-5.2/resources/isaac_ros_docs/repositories_and_packages/isaac_ros_object_detection/isaac_ros_object_detection_example_bbox.png/" width="300px"/></div>

## Overview

Isaac ROS Object Detection contains ROS 2 packages to perform object
detection.
`isaac_ros_rtdetr`, `isaac_ros_rfdetr`, `isaac_ros_detectnet`, `isaac_ros_yolov8`, and `isaac_ros_grounding_dino` each provide a method for spatial
classification using bounding boxes with an input image. Classification
is performed by a GPU-accelerated model of the appropriate architecture:

- `isaac_ros_rtdetr`: [RT-DETR models](https://nvidia-isaac-ros.github.io/concepts/object_detection/rtdetr/index.html)
- `isaac_ros_rfdetr`: [RF-DETR models](https://github.com/roboflow/rf-detr)
- `isaac_ros_detectnet`: [DetectNet models](https://nvidia-isaac-ros.github.io/concepts/object_detection/detectnet/index.html)
- `isaac_ros_yolov8`: [YOLOv8 models](https://nvidia-isaac-ros.github.io/concepts/object_detection/yolov8/index.html)
- `isaac_ros_grounding_dino`: [Grounding DINO models](https://nvidia-isaac-ros.github.io/concepts/object_detection/grounding_dino/index.html)

The output prediction can be used by perception functions to
understand the presence and spatial location of an object in an image.

<div align="center"><a class="reference internal image-reference" href="https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/.github/release-5.2/resources/isaac_ros_docs/repositories_and_packages/isaac_ros_object_detection/isaac_ros_object_detection_nodegraph.png/"><img alt="image" src="https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/.github/release-5.2/resources/isaac_ros_docs/repositories_and_packages/isaac_ros_object_detection/isaac_ros_object_detection_nodegraph.png/" width="800px"/></a></div>

Each Isaac ROS Object Detection package is used in a graph of nodes to provide a
bounding box detection array with object classes from an input image. A
trained model of the appropriate architecture is required to produce the detection array.

Input images may need to be cropped and resized to maintain the aspect ratio and match the
input resolution of the specific object detection model; image resolution may be reduced to
improve DNN inference performance, which typically scales directly with
the number of pixels in the image. `isaac_ros_dnn_image_encoder`
provides DNN encoder utilities to process the input image into Tensors for the
object detection models.
Prediction results are decoded in model-specific ways,
often involving clustering and thresholding to group multiple detections
on the same object and reduce spurious detections.
Output is provided as a detection array with object classes.

DNNs have a minimum number of pixels that need to be visible on the
object to provide a classification prediction. If a person cannot see
the object in the image, it’s unlikely the DNN will. Reducing input
resolution to reduce compute may reduce what is detected in the image.
For example, a 1920x1080 image containing a distant person occupying 1k
pixels (64x16) would have 0.25K pixels (32x8) when downscaled by 1/2 in
both X and Y. The DNN may detect the person with the original input
image, which provides 1K pixels for the person, and fail to detect the
same person in the downscaled resolution, which only provides 0.25K
pixels for the person.

<div align="center"><a class="reference internal image-reference" href="https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/.github/release-5.2/resources/isaac_ros_docs/repositories_and_packages/isaac_ros_object_detection/isaac_ros_object_detection_example_bboxseg.png/"><img alt="image" src="https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/.github/release-5.2/resources/isaac_ros_docs/repositories_and_packages/isaac_ros_object_detection/isaac_ros_object_detection_example_bboxseg.png/" width="800px"/></a></div>

Object detection classifies a rectangle of pixels as containing an
object, whereas image segmentation provides more information and uses
more compute to produce a classification per pixel. Object detection is
used to know if, and where in a 2D image, the object exists. If a 3D
spacial understanding or size of an object in pixels is required, use
image segmentation.

## ROS 2 Native `rosidl::Buffer` Acceleration

This package uses `rosidl::Buffer`, a feature built into ROS 2 Lyrical, to
avoid unnecessary copies of large payloads between CPU and accelerator
memory. The CUDA buffer backend builds on this native ROS 2 feature to provide
CUDA memory storage and transport. Most applications can use standard ROS
messages and conversion packages without depending directly on a buffer
backend. See [rosidl::Buffer and Buffer Backends](https://nvidia-isaac-ros.github.io/concepts/rosidl_buffer/index.html) for details.

## Performance

| Sample Graph<br/><br/>                                                                                                                                                                                                    | Input Size<br/><br/>   | AGX Thor T5000<br/><br/>                                                                                                                                                  | AGX Thor T4000<br/><br/>                                                                                                                                                    | AGX Orin<br/><br/>                                                                                                                                                        | Orin Nano Super 8GB<br/><br/>                                                                                                                                           | DGX Spark<br/><br/>                                                                                                                                                       | x86_64 w/ RTX 5090<br/><br/>                                                                                                                                                   | x86_64 w/ RTX 5070<br/><br/>                                                                                                                                                      |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [DetectNet Object Detection Graph](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/benchmarks/isaac_ros_detectnet_benchmark/scripts/isaac_ros_detectnet_graph.py)<br/><br/>                      | 544p<br/><br/>         | [214 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_detectnet_graph-agx_thor.json)<br/><br/><br/>7.4 ms @ 30Hz<br/><br/> | [158 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_detectnet_graph-thor-t4000.json)<br/><br/><br/>8.8 ms @ 30Hz<br/><br/> | [74.0 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_detectnet_graph-agx_orin.json)<br/><br/><br/>16 ms @ 30Hz<br/><br/> | [27.2 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_detectnet_graph-orin_nano.json)<br/><br/>                         | [110 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_detectnet_graph-dgx_spark.json)<br/><br/><br/>10 ms @ 30Hz<br/><br/> | [295 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_detectnet_graph-x86-5090.json)<br/><br/><br/>4.5 ms @ 30Hz<br/><br/>      | [166 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_detectnet_graph-x86-rtx5070.json)<br/><br/><br/>7.0 ms @ 30Hz<br/><br/>      |
| [Grounding DINO Object Detection Graph](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/benchmarks/isaac_ros_grounding_dino_benchmark/scripts/isaac_ros_grounding_dino_graph.py)<br/><br/>       | 544p<br/><br/>         | [25.0 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_grounding_dino_graph-agx_thor.json)<br/><br/>                       | [17.5 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_grounding_dino_graph-thor-t4000.json)<br/><br/>                       | [13.6 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_grounding_dino_graph-agx_orin.json)<br/><br/>                       | [5.70 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_grounding_dino_graph-orin_nano.json)<br/><br/>                    | [18.5 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_grounding_dino_graph-dgx_spark.json)<br/><br/>                      | [156 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_grounding_dino_graph-x86-5090.json)<br/><br/><br/>7.8 ms @ 30Hz<br/><br/> | [65.4 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_grounding_dino_graph-x86-rtx5070.json)<br/><br/><br/>17 ms @ 30Hz<br/><br/> |
| [RT-DETR Object Detection Graph](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/benchmarks/isaac_ros_rtdetr_benchmark/scripts/isaac_ros_rtdetr_graph.py)<br/><br/><br/>SyntheticaDETR<br/><br/> | 720p<br/><br/>         | [248 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_rtdetr_graph-agx_thor.json)<br/><br/><br/>6.4 ms @ 30Hz<br/><br/>    | [178 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_rtdetr_graph-thor-t4000.json)<br/><br/><br/>8.6 ms @ 30Hz<br/><br/>    | [87.1 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_rtdetr_graph-agx_orin.json)<br/><br/><br/>13 ms @ 30Hz<br/><br/>    | [39.5 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_rtdetr_graph-orin_nano.json)<br/><br/><br/>27 ms @ 30Hz<br/><br/> | [173 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_rtdetr_graph-dgx_spark.json)<br/><br/><br/>6.7 ms @ 30Hz<br/><br/>   | [718 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_rtdetr_graph-x86-5090.json)<br/><br/><br/>2.3 ms @ 30Hz<br/><br/>         | [374 fps](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_benchmark/blob/release-5.2/results/isaac_ros_rtdetr_graph-x86-rtx5070.json)<br/><br/><br/>3.6 ms @ 30Hz<br/><br/>         |

---

## Documentation

Please visit the [Isaac ROS Documentation](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/index.html) to learn how to use this repository.

---

## Packages

* [`isaac_ros_detectnet`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_detectnet/index.html)
  * [Quickstart](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_detectnet/index.html#quickstart)
  * [Try More Examples](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_detectnet/index.html#try-more-examples)
  * [ROS 2 Graph Configuration](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_detectnet/index.html#ros-2-graph-configuration)
  * [Troubleshooting](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_detectnet/index.html#troubleshooting)
  * [API](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_detectnet/index.html#api)
* [`isaac_ros_grounding_dino`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_grounding_dino/index.html)
  * [Quickstart](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_grounding_dino/index.html#quickstart)
  * [Troubleshooting](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_grounding_dino/index.html#troubleshooting)
  * [API](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_grounding_dino/index.html#api)
* [`isaac_ros_grounding_dino_interfaces`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_grounding_dino_interfaces/index.html)
* [`isaac_ros_rtdetr`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_rtdetr/index.html)
  * [Quickstart](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_rtdetr/index.html#quickstart)
  * [Try More Examples](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_rtdetr/index.html#try-more-examples)
  * [Troubleshooting](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_rtdetr/index.html#troubleshooting)
  * [API](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_rtdetr/index.html#api)
* [`isaac_ros_yolov8`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_yolov8/index.html)
  * [Quickstart](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_yolov8/index.html#quickstart)
  * [Troubleshooting](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_yolov8/index.html#troubleshooting)
  * [API](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_yolov8/index.html#api)
  * [Usage](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_yolov8/index.html#usage)

## Latest

Update 2026-12-18: Compatibility and integration updates for the Isaac ROS 5.2.0 release
