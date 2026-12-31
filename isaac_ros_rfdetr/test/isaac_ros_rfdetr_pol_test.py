# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""
Proof-Of-Life test for the Isaac ROS RF-DETR package.

    1. Sets up the image preprocessing nodes, TensorRTNode, and RfDetrDecoderNode
    2. Loads a sample image and publishes it
    3. Subscribes to the relevant topics, waiting for an output from RfDetrDecoderNode
    4. Verifies that a detection array with the input timestamp is received

    Note: the data is not verified because the model is initialized with random weights
"""


import os
import pathlib
import time

from isaac_ros_test import IsaacROSBaseTest, JSONConversion, MockModelGenerator
from launch_ros.actions.composable_node_container import ComposableNodeContainer
from launch_ros.descriptions.composable_node import ComposableNode
import pytest
import rclpy
from sensor_msgs.msg import CameraInfo, Image
import torch
from vision_msgs.msg import Detection2DArray


MODEL_ONNX_PATH = '/tmp/rfdetr_model.onnx'
MODEL_GENERATION_TIMEOUT_SEC = 300
INIT_WAIT_SEC = 10
MODEL_PLAN_PATH = '/tmp/rfdetr_model.plan'

INPUT_IMAGE_WIDTH = 640
INPUT_IMAGE_HEIGHT = 480
MODEL_INPUT_SIZE = 384  # Input size of RF-DETR Nano
MODEL_NUM_CHANNELS = 3
MODEL_NUM_QUERIES = 300
MODEL_NUM_CLASSES = 91


@pytest.mark.rostest
def generate_test_description():
    """Generate launch description for testing relevant nodes."""
    # Generate a dummy model with RF-DETR-like I/O
    MockModelGenerator.generate(
        input_bindings=[
            MockModelGenerator.Binding(
                'input', [-1, MODEL_NUM_CHANNELS, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE],
                torch.float32)
        ],
        output_bindings=[
            MockModelGenerator.Binding('dets', [-1, MODEL_NUM_QUERIES, 4], torch.float32),
            MockModelGenerator.Binding(
                'labels', [-1, MODEL_NUM_QUERIES, MODEL_NUM_CLASSES], torch.float32)
        ],
        output_onnx_path=MODEL_ONNX_PATH
    )

    resize_node = ComposableNode(
        name='resize_node',
        package='isaac_ros_image_proc',
        plugin='nvidia::isaac_ros::image_proc::ResizeNode',
        namespace=IsaacROSRfDetrPOLTest.generate_namespace(),
        parameters=[{
            'input_width': INPUT_IMAGE_WIDTH,
            'input_height': INPUT_IMAGE_HEIGHT,
            'output_width': MODEL_INPUT_SIZE,
            'output_height': MODEL_INPUT_SIZE,
            'keep_aspect_ratio': False,
            'encoding_desired': 'rgb8',
            'disable_padding': False,
        }]
    )

    image_to_tensor_node = ComposableNode(
        name='image_to_tensor_node',
        package='isaac_ros_tensor_proc',
        plugin='nvidia::isaac_ros::dnn_inference::ImageToTensorNode',
        namespace=IsaacROSRfDetrPOLTest.generate_namespace(),
        parameters=[{
            'scale': True,
            'tensor_name': 'image',
        }],
        remappings=[
            ('image', 'resize/image'),
            ('tensor', 'image_tensor'),
        ]
    )

    normalize_node = ComposableNode(
        name='normalize_node',
        package='isaac_ros_tensor_proc',
        plugin='nvidia::isaac_ros::dnn_inference::ImageTensorNormalizeNode',
        namespace=IsaacROSRfDetrPOLTest.generate_namespace(),
        parameters=[{
            'mean': [0.485, 0.456, 0.406],
            'stddev': [0.229, 0.224, 0.225],
            'input_tensor_name': 'image',
            'output_tensor_name': 'image',
        }],
        remappings=[
            ('tensor', 'image_tensor'),
        ]
    )

    interleave_to_planar_node = ComposableNode(
        name='interleaved_to_planar_node',
        package='isaac_ros_tensor_proc',
        plugin='nvidia::isaac_ros::dnn_inference::InterleavedToPlanarNode',
        namespace=IsaacROSRfDetrPOLTest.generate_namespace(),
        parameters=[{
            'input_tensor_shape': [
                MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, MODEL_NUM_CHANNELS],
        }],
        remappings=[
            ('interleaved_tensor', 'normalized_tensor'),
        ]
    )

    reshape_node = ComposableNode(
        name='reshape_node',
        package='isaac_ros_tensor_proc',
        plugin='nvidia::isaac_ros::dnn_inference::ReshapeNode',
        namespace=IsaacROSRfDetrPOLTest.generate_namespace(),
        parameters=[{
            'output_tensor_name': 'input_tensor',
            'input_tensor_layout': 'CHW',
            'output_tensor_layout': 'NCHW',
            'input_tensor_shape': [
                MODEL_NUM_CHANNELS, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE],
            'output_tensor_shape': [
                1, MODEL_NUM_CHANNELS, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE],
        }],
        remappings=[
            ('tensor', 'planar_tensor'),
            ('reshaped_tensor', 'tensor_pub'),
        ]
    )

    tensor_rt_node = ComposableNode(
        name='tensor_rt',
        package='isaac_ros_tensor_rt',
        plugin='nvidia::isaac_ros::dnn_inference::TensorRTNode',
        namespace=IsaacROSRfDetrPOLTest.generate_namespace(),
        parameters=[{
            'model_file_path': MODEL_ONNX_PATH,
            'engine_file_path': MODEL_PLAN_PATH,
            'input_tensor_names': ['input_tensor'],
            'input_binding_names': ['input'],
            'output_binding_names': ['dets', 'labels'],
            'output_tensor_names': ['dets', 'labels'],
            'verbose': False,
            'force_engine_update': True,
        }]
    )

    rfdetr_decoder_node = ComposableNode(
        name='rfdetr_decoder',
        package='isaac_ros_rfdetr',
        plugin='nvidia::isaac_ros::rfdetr::RfDetrDecoderNode',
        namespace=IsaacROSRfDetrPOLTest.generate_namespace(),
        parameters=[{
            'image_width': INPUT_IMAGE_WIDTH,
            'image_height': INPUT_IMAGE_HEIGHT,
        }]
    )

    container = ComposableNodeContainer(
        name='rfdetr_container',
        namespace='rfdetr_container',
        package='rclcpp_components',
        executable='component_container_mt',
        composable_node_descriptions=[
            resize_node, image_to_tensor_node, normalize_node,
            interleave_to_planar_node, reshape_node, tensor_rt_node, rfdetr_decoder_node
        ],
        output='screen'
    )

    return IsaacROSRfDetrPOLTest.generate_test_description([container])


class IsaacROSRfDetrPOLTest(IsaacROSBaseTest):
    """Validates that the inference pipeline produces outputs using a RF-DETR-like dummy model."""

    # filepath is required by IsaacROSBaseTest
    filepath = pathlib.Path(os.path.dirname(__file__))
    INIT_WAIT_SEC = 10

    @IsaacROSBaseTest.for_each_test_case()
    def test_object_detection(self, test_folder):
        """Expect the node to produce detection array given image."""
        self.node._logger.info(f'Generating model (timeout={MODEL_GENERATION_TIMEOUT_SEC}s)')
        start_time = time.time()
        wait_cycles = 1
        while not os.path.isfile(MODEL_PLAN_PATH):
            time_diff = time.time() - start_time
            if time_diff > MODEL_GENERATION_TIMEOUT_SEC:
                self.fail('Model generation timed out')
            if time_diff > wait_cycles*10:
                self.node._logger.info(
                    f'Waiting for model generation to finish... ({time_diff:.0f}s passed)')
                wait_cycles += 1
            time.sleep(1)

        self.node._logger.info(
            f'Model generation was finished (took {(time.time() - start_time)}s)')

        received_messages = {}

        self.generate_namespace_lookup(['image', 'camera_info', 'detections_output'])

        image_pub = self.node.create_publisher(
            Image, self.namespaces['image'], self.DEFAULT_QOS)
        camera_info_pub = self.node.create_publisher(
            CameraInfo, self.namespaces['camera_info'], self.DEFAULT_QOS)
        subs = self.create_logging_subscribers(
            [('detections_output', Detection2DArray)], received_messages)

        try:
            image = JSONConversion.load_image_from_json(
                test_folder / 'image.json')
            camera_info = JSONConversion.load_camera_info_from_json(
                test_folder / 'camera_info.json')
            timestamp = self.node.get_clock().now().to_msg()
            image.header.stamp = timestamp
            camera_info.header.stamp = timestamp

            TIMEOUT = 60
            end_time = time.time() + TIMEOUT
            done = False

            while time.time() < end_time:
                image_pub.publish(image)
                camera_info_pub.publish(camera_info)
                rclpy.spin_once(self.node, timeout_sec=0.1)

                if 'detections_output' in received_messages:
                    done = True
                    break

            self.assertTrue(
                done, "Didn't receive output on detections_output topic!")
            self.assertEqual(
                received_messages['detections_output'].header.stamp, timestamp)

        finally:
            self.node.destroy_subscription(subs)
            self.node.destroy_publisher(image_pub)
            self.node.destroy_publisher(camera_info_pub)
