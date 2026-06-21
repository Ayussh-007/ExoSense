# Copyright 2018 The TensorFlow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configurations for model building, training and evaluation.

Available configurations:
  * base: One time series feature per input example. Default is "global_view".
  * local_global: Two time series features per input example.
      - A "global" view of the entire orbital period.
      - A "local" zoomed-in view of the transit event.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from astronet.astro_model import configurations as parent_configs


def base():
  """Base configuration for a CNN model with a single global view."""
  config = parent_configs.base()

  # Add configuration for the convolutional layers of the global_view feature.
  config["hparams"]["time_series_hidden"] = {
      "global_view": {
          "cnn_num_blocks": 5,
          "cnn_block_size": 2,
          "cnn_initial_num_filters": 16,
          "cnn_block_filter_factor": 2,
          "cnn_kernel_size": 5,
          "convolution_padding": "same",
          "pool_size": 5,
          "pool_strides": 2,
      },
  }
  config["hparams"]["num_pre_logits_hidden_layers"] = 4
  config["hparams"]["pre_logits_hidden_layer_size"] = 1024
  return config


def local_global():
  """Base configuration for a CNN model with separate local/global views."""
  config = parent_configs.base()

  # Override the model features to be local_view and global_view time series.
  config["inputs"]["features"] = {
      "local_view": {
          "length": 61,
          "is_time_series": True,
      },
      "global_view": {
          "length": 201,
          "is_time_series": True,
      },
      "secondary_view": {
          "length": 61,
          "is_time_series": True,
      },
      # "tce_steff": {
      #     "length": 1,
      #     "is_time_series": False,
      # },
      # "Transit_Depth": {
      #     "length": 1,
      #     "is_time_series": False,
      # },
      # "Tmag": {
      #     "length": 1,
      #     "is_time_series": False,
      # },
      "depth_change": {
          "length": 1,
          "is_time_series": False,
      },
  }

  # Add configurations for the convolutional layers of time series features.
  # need fine tuning!
  config["hparams"]["time_series_hidden"] = {
      "local_view": {
          "cnn_num_blocks": 2,
          "cnn_block_size": 2,
          "cnn_initial_num_filters": 16,
          "cnn_block_filter_factor": 2,
          "cnn_kernel_size": 5,
          "convolution_padding": "same",
          "pool_size": 7,
          "pool_strides": 2,
      },
      "global_view": {
          "cnn_num_blocks": 5,
          "cnn_block_size": 2,
          "cnn_initial_num_filters": 16,
          "cnn_block_filter_factor": 2,
          "cnn_kernel_size": 5,
          "convolution_padding": "same",
          "pool_size": 5,
          "pool_strides": 2,
      },
      "secondary_view": {
          "cnn_num_blocks": 2,
          "cnn_block_size": 2,
          "cnn_initial_num_filters": 16,
          "cnn_block_filter_factor": 2,
          "cnn_kernel_size": 5,
          "convolution_padding": "same",
          "pool_size": 7,
          "pool_strides": 2,
      },
  }
  config["hparams"]["num_pre_logits_hidden_layers"] = 4
  config["hparams"]["pre_logits_hidden_layer_size"] = 512
  return config


def local_global_metadata():
  """CNN model with local/global views PLUS physics metadata features.

  Extends local_global() by adding an 8-element 'metadata_features' auxiliary
  input containing physically meaningful transit parameters extracted by the
  PhysicsFeatureExtractor (e.g., Rp/Rs, impact parameter, limb darkening
  coefficients, period, SNR).

  This configuration requires TFRecords generated with the
  --enable_physics_features flag in generate_input_records.py.

  The metadata_features tensor flows through the existing aux_features pathway
  and is concatenated with the CNN-encoded time series features at the
  pre_logits_concat layer. No new model architecture code is needed.
  """
  config = local_global()

  # Import feature config to get the canonical length and name.
  from astronet.physics_features.feature_config import METADATA_FEATURE_LENGTH
  from astronet.physics_features.feature_config import METADATA_FEATURE_NAME

  # Add metadata_features as an auxiliary (non-time-series) input.
  # This will be routed to aux_features in dataset_ops.py and concatenated
  # at the pre_logits_concat layer in astro_model.py.
  config["inputs"]["features"][METADATA_FEATURE_NAME] = {
      "length": METADATA_FEATURE_LENGTH,
      "is_time_series": False,
  }

  return config
