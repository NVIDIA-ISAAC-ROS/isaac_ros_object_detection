#!/bin/bash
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

# Download RF-DETR weights pretrained on COCO, export them to ONNX and convert them to a TensorRT engine
# Set ISAAC_ROS_RFDETR_VARIANT to nano (default), small, medium or large to choose the model
# Models will be stored in the isaac_ros_assets directory
# Setup paths
set -e
if [ -n "$TENSORRT_COMMAND" ]; then
  # If a custom tensorrt is used, ensure it's lib directory is added to the LD_LIBRARY_PATH
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:$(readlink -f $(dirname ${TENSORRT_COMMAND})/../../../lib/$(uname -p)-linux-gnu/)"
fi
if [ -z "$ISAAC_ROS_WS" ] && [ -n "$ISAAC_ROS_ASSET_MODEL_PATH" ]; then
  ISAAC_ROS_WS="$(readlink -f $(dirname ${ISAAC_ROS_ASSET_MODEL_PATH})/../../..)"
fi

RFDETR_VERSION="1.14.3"
RFDETR_VARIANT="${ISAAC_ROS_RFDETR_VARIANT:-nano}"
RFDETR_WEIGHTS_BASE_URL="https://repo.roboflow.com/rfdetr"
case "${RFDETR_VARIANT}" in
  nano)
    RFDETR_CLASS="RFDETRNano"
    RFDETR_URL="${RFDETR_WEIGHTS_BASE_URL}/nano_coco/checkpoint_best_regular.pth"
    RFDETR_MD5="fb6504cce7fbdc783f7a46991f07639f"
    ;;
  small)
    RFDETR_CLASS="RFDETRSmall"
    RFDETR_URL="${RFDETR_WEIGHTS_BASE_URL}/small_coco/checkpoint_best_regular.pth"
    RFDETR_MD5="fb37061c1af7bace359c91b723a8d5c1"
    ;;
  medium)
    RFDETR_CLASS="RFDETRMedium"
    RFDETR_URL="${RFDETR_WEIGHTS_BASE_URL}/medium_coco/checkpoint_best_regular.pth"
    RFDETR_MD5="7223f764a87b863f02eb8d52bf0ce2ee"
    ;;
  large)
    RFDETR_CLASS="RFDETRLarge"
    RFDETR_URL="${RFDETR_WEIGHTS_BASE_URL}/rf-detr-large-2026.pth"
    RFDETR_MD5="5cb72153541cbcb9aa6efa26222acc75"
    ;;
  *)
    echo "ERROR: Unknown RF-DETR variant '${RFDETR_VARIANT}'. Use nano, small, medium or large."
    exit 1
    ;;
esac

ASSET_NAME="rfdetr"
MODELS_DIR="${ISAAC_ROS_WS}/isaac_ros_assets/models/${ASSET_NAME}"
EULA_URL="https://github.com/roboflow/rf-detr/blob/${RFDETR_VERSION}/LICENSE"
ASSET_DIR="${MODELS_DIR}"
RFDETR_NAME="rf-detr-${RFDETR_VARIANT}"
RFDETR_WEIGHTS="${MODELS_DIR}/${RFDETR_NAME}.pth"
RFDETR_ONNX="${MODELS_DIR}/${RFDETR_NAME}.onnx"
RFDETR_ENGINE="${MODELS_DIR}/${RFDETR_NAME}.plan"
ASSET_INSTALL_PATHS="${RFDETR_ENGINE}"

source "${ISAAC_ROS_ASSET_EULA_SH:-isaac_ros_asset_eula.sh}"

# Create directories if they don't exist
mkdir -p "${MODELS_DIR}"

# Download RF-DETR weights
RFDETR_DOWNLOAD_RESULT=0
isaac_ros_common_download_asset --url "${RFDETR_URL}" --output-path "${RFDETR_WEIGHTS}" --cache-path "${ISAAC_ROS_RFDETR_MODEL}" || RFDETR_DOWNLOAD_RESULT=$?
if [[ -n ${ISAAC_ROS_ASSETS_TEST} ]]; then
  exit ${RFDETR_DOWNLOAD_RESULT}
elif [[ ${RFDETR_DOWNLOAD_RESULT} -ne 0 ]]; then
  echo "ERROR: Failed to download RF-DETR weights."
  exit 1
fi
echo "${RFDETR_MD5}  ${RFDETR_WEIGHTS}" | md5sum --check

# Export to ONNX in a temporary virtual environment, to leave the system Python packages untouched
EXPORT_VENV="$(mktemp -d)"
trap 'rm -rf "${EXPORT_VENV}"' EXIT
python3 -m venv "${EXPORT_VENV}"
# The CPU build of PyTorch is sufficient for the export, and a much smaller download
"${EXPORT_VENV}/bin/pip" install --extra-index-url https://download.pytorch.org/whl/cpu \
    "rfdetr[onnx]==${RFDETR_VERSION}"
"${EXPORT_VENV}/bin/python" - "${RFDETR_CLASS}" "${RFDETR_WEIGHTS}" "${MODELS_DIR}" "${RFDETR_NAME}" <<'PYTHON'
import sys

import rfdetr

class_name, weights, output_dir, output_name = sys.argv[1:]
model = getattr(rfdetr, class_name)(pretrain_weights=weights, device='cpu')
model.export(output_dir=output_dir, output_name=output_name, verbose=False)
PYTHON

${TENSORRT_COMMAND:-/usr/src/tensorrt/bin/trtexec} \
    --onnx="${RFDETR_ONNX}" \
    --saveEngine="${RFDETR_ENGINE}"
