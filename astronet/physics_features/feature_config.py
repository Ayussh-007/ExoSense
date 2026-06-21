# Copyright 2024 The AstroNet Authors.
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

"""Configuration constants for the physics feature extraction pipeline.

This module defines the fixed feature vector layout, normalization constants,
and default values used by the PhysicsFeatureExtractor.

The feature vector is a fixed-length float32 tensor of METADATA_FEATURE_LENGTH
elements. Each element corresponds to a specific physical quantity derived from
the transit light curve and/or the TCE catalog.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

# Total number of physics features in the metadata tensor.
METADATA_FEATURE_LENGTH = 8

# Name used in TFRecord Example protos and model configurations.
METADATA_FEATURE_NAME = "metadata_features"

# Ordered names of each feature in the metadata tensor.
# The order here defines the index mapping and MUST NOT be changed
# without regenerating all TFRecords.
FEATURE_NAMES = [
    "transit_depth",          # Index 0: log10(depth_ppm) / 6.0
    "transit_duration",       # Index 1: duration_days / 1.0
    "rp_over_rs",             # Index 2: planet-to-star radius ratio
    "impact_parameter",       # Index 3: impact parameter b
    "limb_darkening_coeff_1", # Index 4: LDC quadratic coefficient 1
    "limb_darkening_coeff_2", # Index 5: LDC quadratic coefficient 2
    "period",                 # Index 6: log10(period_days) / 3.0
    "snr",                    # Index 7: log10(snr) / 3.0
]

# Default values used when feature extraction fails.
# These are chosen to be "neutral" — near-zero normalized values that
# the model can learn to ignore.
DEFAULT_VALUES = {
    "transit_depth": 0.0,
    "transit_duration": 0.0,
    "rp_over_rs": 0.0,
    "impact_parameter": 0.5,       # Geometrically average impact parameter
    "limb_darkening_coeff_1": 0.0,  # Zero = no limb darkening info available
    "limb_darkening_coeff_2": 0.0,
    "period": 0.0,
    "snr": 0.0,
}

# Normalization constants.
# These map raw physical values to approximately [-1, 1] range.
NORM_CONSTANTS = {
    "transit_depth_log_scale": 6.0,   # log10(1e6 ppm) = 6
    "transit_duration_scale": 1.0,    # Duration in days, most transits < 1 day
    "period_log_scale": 3.0,          # log10(1000 days) = 3
    "snr_log_scale": 3.0,            # log10(1000) = 3
}

# Clamp range for normalized features to prevent extreme outliers.
CLAMP_MIN = -5.0
CLAMP_MAX = 5.0

# TESS photometric filter identifier for limb darkening computation.
TESS_FILTER = "TESS"

# Default stellar parameters for limb darkening fallback.
# Solar-like values used when catalog values are missing.
DEFAULT_TEFF = 5778.0   # Solar effective temperature (K)
DEFAULT_LOGG = 4.44     # Solar surface gravity (log cgs)
DEFAULT_MET = 0.0       # Solar metallicity
