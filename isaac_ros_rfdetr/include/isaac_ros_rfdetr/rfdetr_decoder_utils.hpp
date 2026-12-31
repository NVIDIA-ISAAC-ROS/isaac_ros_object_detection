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

#ifndef ISAAC_ROS_RFDETR__RFDETR_DECODER_UTILS_HPP_
#define ISAAC_ROS_RFDETR__RFDETR_DECODER_UTILS_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nvidia
{
namespace isaac_ros
{
namespace rfdetr
{

constexpr std::size_t kBoundingBoxElementCount = 4;

struct OutputDimensions
{
  std::size_t num_queries;
  std::size_t num_classes;
};

struct DecodedDetection
{
  std::size_t class_id;
  float score;
  // Bounding box center and size, in pixels of the original image
  float center_x;
  float center_y;
  float size_x;
  float size_y;
};

// Validates the shapes of the RF-DETR output tensors and extracts the query and class counts.
// Boxes must be [1, Q, 4] and logits must be [1, Q, C]. The batch dimension may be omitted.
inline OutputDimensions GetOutputDimensions(
  const std::vector<int64_t> & boxes_shape, const std::vector<int64_t> & logits_shape)
{
  const std::size_t rank = boxes_shape.size();
  if (logits_shape.size() != rank || (rank != 2 && rank != 3)) {
    throw std::invalid_argument("Boxes and logits must both have shape [1, Q, N] or [Q, N]");
  }
  if (rank == 3 && (boxes_shape[0] != 1 || logits_shape[0] != 1)) {
    throw std::invalid_argument("Only a batch size of 1 is supported");
  }
  if (boxes_shape[rank - 1] != static_cast<int64_t>(kBoundingBoxElementCount)) {
    throw std::invalid_argument("The last dimension of boxes must be 4");
  }
  if (boxes_shape[rank - 2] != logits_shape[rank - 2]) {
    throw std::invalid_argument("Boxes and logits must have the same number of queries");
  }
  if (logits_shape[rank - 2] <= 0 || logits_shape[rank - 1] <= 0) {
    throw std::invalid_argument("The number of queries and classes must be positive");
  }
  return {
    static_cast<std::size_t>(logits_shape[rank - 2]),
    static_cast<std::size_t>(logits_shape[rank - 1])};
}

// Converts raw RF-DETR outputs into detections, ordered by descending score.
//
// RF-DETR scores every class independently with a sigmoid, so a single query can yield more than
// one detection. As in the reference post-processing, at most num_queries of the highest scoring
// (query, class) pairs are kept. No non-maximum suppression is needed.
//
// boxes:  num_queries * 4 values, as (cx, cy, w, h) normalized to [0, 1]
// logits: num_queries * num_classes values
inline std::vector<DecodedDetection> DecodeDetections(
  const std::vector<float> & boxes, const std::vector<float> & logits,
  const OutputDimensions & dimensions, const float image_width, const float image_height,
  const double confidence_threshold)
{
  struct Candidate
  {
    std::size_t index;
    float score;
  };

  std::vector<Candidate> candidates;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const float score = 1.0f / (1.0f + std::exp(-logits[i]));
    // NaN scores fail this comparison and are dropped
    if (score > confidence_threshold) {
      candidates.push_back({i, score});
    }
  }

  const std::size_t num_selected = std::min(candidates.size(), dimensions.num_queries);
  std::partial_sort(
    candidates.begin(), candidates.begin() + num_selected, candidates.end(),
    [](const Candidate & a, const Candidate & b) {
      return a.score != b.score ? a.score > b.score : a.index < b.index;
    });
  candidates.resize(num_selected);

  std::vector<DecodedDetection> detections;
  detections.reserve(num_selected);
  for (const Candidate & candidate : candidates) {
    const std::size_t query = candidate.index / dimensions.num_classes;
    const float * box = &boxes[query * kBoundingBoxElementCount];
    if (!std::all_of(
        box, box + kBoundingBoxElementCount, [](const float v) {return std::isfinite(v);}))
    {
      continue;
    }

    // Scale to the original image, and clip to its borders
    const float x1 = std::clamp((box[0] - box[2] / 2) * image_width, 0.0f, image_width);
    const float y1 = std::clamp((box[1] - box[3] / 2) * image_height, 0.0f, image_height);
    const float x2 = std::clamp((box[0] + box[2] / 2) * image_width, 0.0f, image_width);
    const float y2 = std::clamp((box[1] + box[3] / 2) * image_height, 0.0f, image_height);

    detections.push_back(
      {candidate.index % dimensions.num_classes, candidate.score,
        (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1});
  }
  return detections;
}

}  // namespace rfdetr
}  // namespace isaac_ros
}  // namespace nvidia

#endif  // ISAAC_ROS_RFDETR__RFDETR_DECODER_UTILS_HPP_
