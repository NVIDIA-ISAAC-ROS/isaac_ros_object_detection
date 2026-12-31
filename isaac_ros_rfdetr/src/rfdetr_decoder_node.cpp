// SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

#include "isaac_ros_rfdetr/rfdetr_decoder_node.hpp"
#include "isaac_ros_rfdetr/rfdetr_decoder_utils.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_buffer/cuda_buffer_api.hpp"
#include "isaac_ros_common/cuda_stream.hpp"
#include "isaac_ros_tensor_msgs/tensor_utils.hpp"

namespace nvidia
{
namespace isaac_ros
{
namespace rfdetr
{
namespace
{

size_t ElementCount(const Tensor & tensor)
{
  size_t count = 1;
  for (const int64_t dim : tensor.shape) {
    if (dim < 0) {
      throw std::invalid_argument("[RfDetrDecoderNode] Negative tensor dimension");
    }
    const size_t extent = static_cast<size_t>(dim);
    if (extent != 0 && count > std::numeric_limits<size_t>::max() / extent) {
      throw std::overflow_error("[RfDetrDecoderNode] Tensor element count overflow");
    }
    count *= extent;
  }
  return count;
}

const Tensor & GetTensor(const TensorList & tensor_list, const std::string & tensor_name)
{
  const Tensor * tensor_ptr =
    isaac_ros_tensor_msgs::FindTensorByName(tensor_list, tensor_name);
  if (tensor_ptr == nullptr) {
    throw std::runtime_error("[RfDetrDecoderNode] Tensor '" + tensor_name + "' is not found");
  }
  constexpr uint8_t kDLPackFloat = 2;
  if (tensor_ptr->dtype_code != kDLPackFloat || tensor_ptr->dtype_bits != 32 ||
    tensor_ptr->dtype_lanes != 1)
  {
    throw std::invalid_argument(
            "[RfDetrDecoderNode] Tensor '" + tensor_name + "' must have data type float32");
  }
  if (!isaac_ros_tensor_msgs::IsContiguousRowMajor(*tensor_ptr)) {
    throw std::invalid_argument(
            "[RfDetrDecoderNode] Tensor '" + tensor_name + "' must be contiguous");
  }
  return *tensor_ptr;
}

// The copy is asynchronous: the stream must be synchronized before the result is read
std::vector<float> TensorToVector(
  const Tensor & tensor, const std::string & tensor_name, cudaStream_t stream)
{
  const size_t element_count = ElementCount(tensor);
  if (element_count > std::numeric_limits<size_t>::max() / sizeof(float)) {
    throw std::overflow_error("[RfDetrDecoderNode] Tensor byte size overflow");
  }
  const size_t byte_count = element_count * sizeof(float);
  if (tensor.byte_offset > tensor.data.size() ||
    byte_count > tensor.data.size() - static_cast<size_t>(tensor.byte_offset))
  {
    throw std::invalid_argument(
            "[RfDetrDecoderNode] Tensor '" + tensor_name + "' data buffer is too small");
  }

  std::vector<float> vector(element_count);
  auto input_handle = cuda_buffer_backend::from_input_buffer(tensor.data, stream);
  const cudaError_t err = cudaMemcpyAsync(
    vector.data(), input_handle.get_ptr() + tensor.byte_offset,
    byte_count, cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) {
    throw std::runtime_error(
            "[RfDetrDecoderNode] Failed to copy tensor '" + tensor_name +
            "': " + cudaGetErrorString(err));
  }
  return vector;
}

}  // namespace

RfDetrDecoderNode::RfDetrDecoderNode(const rclcpp::NodeOptions & options)
: rclcpp::Node("rfdetr_decoder_node", options),
  input_queue_size_(declare_parameter<int16_t>("input_queue_size", 10)),
  output_queue_size_(declare_parameter<int16_t>("output_queue_size", 10)),
  boxes_tensor_name_{declare_parameter<std::string>("boxes_tensor_name", "dets")},
  logits_tensor_name_{declare_parameter<std::string>("logits_tensor_name", "labels")},
  confidence_threshold_{declare_parameter<double>("confidence_threshold", 0.5)},
  image_width_{declare_parameter<int64_t>("image_width", 640)},
  image_height_{declare_parameter<int64_t>("image_height", 480)}
{
  if (image_width_ <= 0 || image_height_ <= 0) {
    throw std::invalid_argument(
            "[RfDetrDecoderNode] image_width and image_height must be positive");
  }

  cuda_stream_ = ::nvidia::isaac_ros::common::createCudaStream("RfDetrDecoderNode");

  const rclcpp::QoS input_qos = ::isaac_ros::common::AddQosParameter(
    *this, "DEFAULT", "input_qos").keep_last(input_queue_size_);
  const rclcpp::QoS output_qos = ::isaac_ros::common::AddQosParameter(
    *this, "DEFAULT", "output_qos").keep_last(output_queue_size_);

  // Create subscribers for input and output tensors
  rclcpp::SubscriptionOptions sub_options;
  sub_options.use_intra_process_comm = rclcpp::IntraProcessSetting::Enable;
  sub_options.acceptable_buffer_backends = "any";
  rclcpp::PublisherOptions pub_options;
  pub_options.use_intra_process_comm = rclcpp::IntraProcessSetting::Enable;
  tensor_sub_ = create_subscription<TensorList>(
    "tensor_sub", input_qos,
    std::bind(&RfDetrDecoderNode::InputCallback, this, std::placeholders::_1),
    sub_options);
  detections_pub_ = create_publisher<vision_msgs::msg::Detection2DArray>(
    "detections_output", output_qos, pub_options);

  RCLCPP_DEBUG(get_logger(), "[RfDetrDecoderNode] Setup complete");
}

RfDetrDecoderNode::~RfDetrDecoderNode() {}

void RfDetrDecoderNode::InputCallback(
  const TensorList::ConstSharedPtr msg)
{
  RCLCPP_DEBUG(get_logger(), "[RfDetrDecoderNode] InputCallback called");

  std::vector<DecodedDetection> decoded_detections;
  try {
    const Tensor & boxes_tensor = GetTensor(*msg, boxes_tensor_name_);
    const Tensor & logits_tensor = GetTensor(*msg, logits_tensor_name_);
    const OutputDimensions dimensions = GetOutputDimensions(
      {boxes_tensor.shape.begin(), boxes_tensor.shape.end()},
      {logits_tensor.shape.begin(), logits_tensor.shape.end()});

    const std::vector<float> boxes = TensorToVector(
      boxes_tensor, boxes_tensor_name_, *cuda_stream_);
    const std::vector<float> logits = TensorToVector(
      logits_tensor, logits_tensor_name_, *cuda_stream_);
    const cudaError_t err = cudaStreamSynchronize(*cuda_stream_);
    if (err != cudaSuccess) {
      throw std::runtime_error(
              std::string("[RfDetrDecoderNode] Failed to synchronize CUDA stream: ") +
              cudaGetErrorString(err));
    }

    decoded_detections = DecodeDetections(
      boxes, logits, dimensions, static_cast<float>(image_width_),
      static_cast<float>(image_height_), confidence_threshold_);
  } catch (const std::exception & error) {
    RCLCPP_ERROR(get_logger(), "%s", error.what());
    return;
  }

  vision_msgs::msg::Detection2DArray detections;
  detections.header = msg->header;
  detections.detections.reserve(decoded_detections.size());

  for (const DecodedDetection & decoded : decoded_detections) {
    vision_msgs::msg::Detection2D detection;
    detection.header = msg->header;

    vision_msgs::msg::ObjectHypothesisWithPose hyp;
    hyp.hypothesis.class_id = std::to_string(decoded.class_id);
    hyp.hypothesis.score = decoded.score;
    detection.results.push_back(hyp);

    detection.bbox.center.position.x = decoded.center_x;
    detection.bbox.center.position.y = decoded.center_y;
    detection.bbox.size_x = decoded.size_x;
    detection.bbox.size_y = decoded.size_y;

    detections.detections.push_back(detection);
  }

  detections_pub_->publish(detections);
}

}  // namespace rfdetr
}  // namespace isaac_ros
}  // namespace nvidia

// Register as component
#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(nvidia::isaac_ros::rfdetr::RfDetrDecoderNode)
