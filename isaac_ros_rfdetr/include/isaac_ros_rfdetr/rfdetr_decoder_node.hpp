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

#ifndef ISAAC_ROS_RFDETR__RFDETR_DECODER_NODE_HPP_
#define ISAAC_ROS_RFDETR__RFDETR_DECODER_NODE_HPP_

#include <cstdint>
#include <memory>
#include <string>

#include "isaac_ros_common/cuda_stream.hpp"
#include "isaac_ros_common/qos.hpp"
#include "isaac_ros_tensor_msgs/msg/tensor_list.hpp"
#include "rclcpp/rclcpp.hpp"
#include "tensor_msgs/msg/experimental_tensor.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"

namespace nvidia
{
namespace isaac_ros
{
namespace rfdetr
{

using Tensor = tensor_msgs::msg::ExperimentalTensor;
using TensorList = isaac_ros_tensor_msgs::msg::TensorList;

class RfDetrDecoderNode : public rclcpp::Node
{
public:
  explicit RfDetrDecoderNode(const rclcpp::NodeOptions & options);

  ~RfDetrDecoderNode();

private:
  void InputCallback(const TensorList::ConstSharedPtr msg);

  // QOS settings
  const int16_t input_queue_size_;
  const int16_t output_queue_size_;
  std::string boxes_tensor_name_{};
  std::string logits_tensor_name_{};
  double confidence_threshold_{};

  // Dimensions of the original image, before it was resized to the network input size
  const int64_t image_width_;
  const int64_t image_height_;

  // Subscriber and publisher for CUDA-backed tensor messages and detections.
  rclcpp::Subscription<TensorList>::SharedPtr tensor_sub_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr detections_pub_;

  // CUDA Resources
  ::nvidia::isaac_ros::common::CudaStreamPtr cuda_stream_;
};

}  // namespace rfdetr
}  // namespace isaac_ros
}  // namespace nvidia

#endif  // ISAAC_ROS_RFDETR__RFDETR_DECODER_NODE_HPP_
