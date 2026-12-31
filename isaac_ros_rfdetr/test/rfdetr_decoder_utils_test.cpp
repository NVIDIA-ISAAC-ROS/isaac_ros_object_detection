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

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

#include "isaac_ros_rfdetr/rfdetr_decoder_utils.hpp"

namespace nvidia
{
namespace isaac_ros
{
namespace rfdetr
{

TEST(RfDetrDecoderUtilsTest, ReadsOutputDimensions)
{
  const OutputDimensions batched = GetOutputDimensions({1, 300, 4}, {1, 300, 91});
  EXPECT_EQ(batched.num_queries, 300u);
  EXPECT_EQ(batched.num_classes, 91u);

  const OutputDimensions unbatched = GetOutputDimensions({300, 4}, {300, 91});
  EXPECT_EQ(unbatched.num_queries, 300u);
  EXPECT_EQ(unbatched.num_classes, 91u);
}

TEST(RfDetrDecoderUtilsTest, RejectsInvalidOutputDimensions)
{
  EXPECT_THROW(GetOutputDimensions({4}, {91}), std::invalid_argument);
  EXPECT_THROW(GetOutputDimensions({300, 4}, {1, 300, 91}), std::invalid_argument);
  EXPECT_THROW(GetOutputDimensions({2, 300, 4}, {2, 300, 91}), std::invalid_argument);
  EXPECT_THROW(GetOutputDimensions({1, 300, 5}, {1, 300, 91}), std::invalid_argument);
  EXPECT_THROW(GetOutputDimensions({1, 299, 4}, {1, 300, 91}), std::invalid_argument);
  EXPECT_THROW(GetOutputDimensions({1, 300, 4}, {1, 300, 0}), std::invalid_argument);
}

TEST(RfDetrDecoderUtilsTest, ScalesBoxesToOriginalImage)
{
  const auto detections = DecodeDetections(
    {0.5f, 0.5f, 0.25f, 0.5f}, {-9.0f, 0.0f, 2.0f}, {1, 3}, 640.0f, 480.0f, 0.5);
  ASSERT_EQ(detections.size(), 1u);
  EXPECT_EQ(detections[0].class_id, 2u);
  EXPECT_NEAR(detections[0].score, 0.880797f, 1e-5);
  EXPECT_FLOAT_EQ(detections[0].center_x, 320.0f);
  EXPECT_FLOAT_EQ(detections[0].center_y, 240.0f);
  EXPECT_FLOAT_EQ(detections[0].size_x, 160.0f);
  EXPECT_FLOAT_EQ(detections[0].size_y, 240.0f);
}

TEST(RfDetrDecoderUtilsTest, ClipsBoxesToImageBorders)
{
  const auto detections = DecodeDetections(
    {0.0f, 1.0f, 0.5f, 0.5f}, {5.0f}, {1, 1}, 100.0f, 200.0f, 0.5);
  ASSERT_EQ(detections.size(), 1u);
  EXPECT_FLOAT_EQ(detections[0].center_x, 12.5f);
  EXPECT_FLOAT_EQ(detections[0].center_y, 175.0f);
  EXPECT_FLOAT_EQ(detections[0].size_x, 25.0f);
  EXPECT_FLOAT_EQ(detections[0].size_y, 50.0f);
}

TEST(RfDetrDecoderUtilsTest, KeepsHighestScoringQueryClassPairs)
{
  // Three pairs pass the threshold, but at most num_queries = 2 are kept. Both come from query 1.
  const auto detections = DecodeDetections(
    {0.2f, 0.2f, 0.1f, 0.1f, 0.8f, 0.8f, 0.1f, 0.1f}, {1.0f, -9.0f, 2.0f, 3.0f},
    {2, 2}, 100.0f, 100.0f, 0.5);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_EQ(detections[0].class_id, 1u);
  EXPECT_EQ(detections[1].class_id, 0u);
  EXPECT_GT(detections[0].score, detections[1].score);
  EXPECT_FLOAT_EQ(detections[0].center_x, 80.0f);
  EXPECT_FLOAT_EQ(detections[1].center_x, 80.0f);
}

TEST(RfDetrDecoderUtilsTest, DropsNonFiniteValues)
{
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(
    DecodeDetections({0.5f, 0.5f, 0.5f, 0.5f}, {kNaN}, {1, 1}, 100.0f, 100.0f, 0.5).empty());
  EXPECT_TRUE(
    DecodeDetections({kNaN, 0.5f, 0.5f, 0.5f}, {5.0f}, {1, 1}, 100.0f, 100.0f, 0.5).empty());
}

}  // namespace rfdetr
}  // namespace isaac_ros
}  // namespace nvidia
