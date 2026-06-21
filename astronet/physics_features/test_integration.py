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

"""Integration tests for the physics feature pipeline.

These tests verify that:
  1. Physics features can be serialized into TFRecord Example protos
  2. Existing TFRecords without physics features still parse correctly
  3. The local_global_metadata configuration correctly routes metadata
     features to aux_features
  4. Backward compatibility is maintained
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import unittest

import numpy as np

# NOTE: This test file is written against the TensorFlow 1.x API
# (tf.Session, tf.FixedLenFeature, tf.parse_single_example, etc.), matching
# the rest of this codebase (train.py, evaluate.py, dataset_ops.py, ...),
# which all predate TF2. Plain `import tensorflow as tf` against an
# installed TF2.x package (e.g. 2.21.0) does not expose those symbols and
# every test below would fail with AttributeError before this fix.
# tensorflow.compat.v1 provides the same TF1 surface on top of a TF2
# installation; disable_v2_behavior() is also required so that tf.Session()
# actually builds/runs a graph instead of raising under TF2's default eager
# execution.
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

from astronet.physics_features import feature_config as fc
from astronet.physics_features.feature_extractor import PhysicsFeatureExtractor
from astronet.util import configdict


def _set_float_feature(ex, name, value):
    """Sets a float feature in a tf.train.Example proto."""
    ex.features.feature[name].float_list.value.extend(
        [float(v) for v in value])


def _set_bytes_feature(ex, name, value):
    """Sets a bytes feature in a tf.train.Example proto."""
    ex.features.feature[name].bytes_list.value.extend(
        [str(v).encode("latin-1") for v in value])


def _set_int64_feature(ex, name, value):
    """Sets an int64 feature in a tf.train.Example proto."""
    ex.features.feature[name].int64_list.value.extend(
        [int(v) for v in value])


def _create_mock_example(include_metadata=False):
    """Create a mock TFRecord Example proto matching AstroNet-Vetting format.

    Args:
        include_metadata: If True, include metadata_features field.

    Returns:
        Serialized tf.train.Example string.
    """
    ex = tf.train.Example()

    # Time series features
    _set_float_feature(ex, "global_view", np.random.randn(201).tolist())
    _set_float_feature(ex, "local_view", np.random.randn(61).tolist())
    _set_float_feature(ex, "secondary_view", np.random.randn(61).tolist())

    # Auxiliary features
    _set_float_feature(ex, "depth_change", [0.5])

    # Label
    _set_bytes_feature(ex, "Disposition", ["PC"])

    # Catalog columns
    _set_int64_feature(ex, "tic_id", [123456789])
    _set_int64_feature(ex, "Sectors", [1])
    _set_float_feature(ex, "Period", [5.0])
    _set_float_feature(ex, "Duration", [0.2])

    # Physics metadata features (optional)
    if include_metadata:
        extractor = PhysicsFeatureExtractor(cache_dir=None)
        features_dict = {
            "transit_depth": 0.5,
            "transit_duration": 0.2,
            "rp_over_rs": 0.03,
            "impact_parameter": 0.4,
            "limb_darkening_coeff_1": 0.3,
            "limb_darkening_coeff_2": 0.1,
            "period": 0.23,
            "snr": 0.39,
        }
        tensor = extractor.to_tensor(features_dict)
        _set_float_feature(ex, fc.METADATA_FEATURE_NAME, tensor.tolist())

    return ex.SerializeToString()


class TestTFRecordWithMetadata(unittest.TestCase):
    """Test serialization and deserialization of metadata features."""

    def test_metadata_present_in_example(self):
        """Verify metadata_features field is present when included."""
        serialized = _create_mock_example(include_metadata=True)
        ex = tf.train.Example.FromString(serialized)

        self.assertIn(fc.METADATA_FEATURE_NAME, ex.features.feature)

        values = list(
            ex.features.feature[fc.METADATA_FEATURE_NAME].float_list.value)
        self.assertEqual(len(values), fc.METADATA_FEATURE_LENGTH)

        # All values should be finite
        for v in values:
            self.assertTrue(np.isfinite(v), "Non-finite value: %s" % v)

    def test_metadata_absent_without_flag(self):
        """Verify metadata_features field is absent when not included."""
        serialized = _create_mock_example(include_metadata=False)
        ex = tf.train.Example.FromString(serialized)

        self.assertNotIn(fc.METADATA_FEATURE_NAME, ex.features.feature)

    def test_metadata_values_match(self):
        """Verify metadata values survive serialization roundtrip."""
        serialized = _create_mock_example(include_metadata=True)
        ex = tf.train.Example.FromString(serialized)

        values = np.array(
            ex.features.feature[fc.METADATA_FEATURE_NAME].float_list.value)

        # The input was: transit_depth=0.5 → clamped and stored as float32
        self.assertAlmostEqual(values[0], 0.5, places=4)
        # rp_over_rs=0.03
        self.assertAlmostEqual(values[2], 0.03, places=4)


class TestBackwardCompatibleParsing(unittest.TestCase):
    """Test that existing TFRecords parse correctly with old configs."""

    def test_parse_without_metadata(self):
        """Verify parsing Example without metadata using local_global config."""
        serialized = _create_mock_example(include_metadata=False)

        # Build a parser matching the original local_global config
        features = {
            "global_view": tf.FixedLenFeature([201], tf.float32),
            "local_view": tf.FixedLenFeature([61], tf.float32),
            "secondary_view": tf.FixedLenFeature([61], tf.float32),
            "depth_change": tf.FixedLenFeature([1], tf.float32),
            "Disposition": tf.FixedLenFeature([], tf.string),
        }

        with tf.Session() as sess:
            parsed = sess.run(
                tf.parse_single_example(serialized, features=features))

        self.assertEqual(parsed["global_view"].shape, (201,))
        self.assertEqual(parsed["local_view"].shape, (61,))
        self.assertEqual(parsed["secondary_view"].shape, (61,))
        self.assertEqual(parsed["depth_change"].shape, (1,))
        self.assertEqual(parsed["Disposition"], b"PC")

    def test_parse_with_metadata_using_extended_config(self):
        """Verify parsing Example with metadata using local_global_metadata config."""
        serialized = _create_mock_example(include_metadata=True)

        features = {
            "global_view": tf.FixedLenFeature([201], tf.float32),
            "local_view": tf.FixedLenFeature([61], tf.float32),
            "secondary_view": tf.FixedLenFeature([61], tf.float32),
            "depth_change": tf.FixedLenFeature([1], tf.float32),
            fc.METADATA_FEATURE_NAME: tf.FixedLenFeature(
                [fc.METADATA_FEATURE_LENGTH], tf.float32),
            "Disposition": tf.FixedLenFeature([], tf.string),
        }

        with tf.Session() as sess:
            parsed = sess.run(
                tf.parse_single_example(serialized, features=features))

        self.assertEqual(
            parsed[fc.METADATA_FEATURE_NAME].shape,
            (fc.METADATA_FEATURE_LENGTH,))
        self.assertTrue(
            np.all(np.isfinite(parsed[fc.METADATA_FEATURE_NAME])))

    def test_old_config_ignores_metadata(self):
        """Verify that parsing with old config ignores extra metadata field."""
        # Create an Example WITH metadata
        serialized = _create_mock_example(include_metadata=True)

        # Parse with old config (no metadata_features spec)
        features = {
            "global_view": tf.FixedLenFeature([201], tf.float32),
            "local_view": tf.FixedLenFeature([61], tf.float32),
            "secondary_view": tf.FixedLenFeature([61], tf.float32),
            "depth_change": tf.FixedLenFeature([1], tf.float32),
            "Disposition": tf.FixedLenFeature([], tf.string),
        }

        with tf.Session() as sess:
            parsed = sess.run(
                tf.parse_single_example(serialized, features=features))

        # Should parse fine — extra fields are silently ignored by TF
        self.assertEqual(parsed["global_view"].shape, (201,))
        self.assertEqual(parsed["depth_change"].shape, (1,))


class TestConfigurationIntegration(unittest.TestCase):
    """Test the local_global_metadata configuration."""

    def test_local_global_metadata_config_structure(self):
        """Verify the metadata config has the correct feature specification."""
        from astronet.astro_cnn_model.configurations import local_global_metadata

        config = local_global_metadata()
        config = configdict.ConfigDict(config)

        # Should contain all original features
        self.assertIn("global_view", config.inputs.features)
        self.assertIn("local_view", config.inputs.features)
        self.assertIn("secondary_view", config.inputs.features)
        self.assertIn("depth_change", config.inputs.features)

        # Should also contain metadata_features
        self.assertIn(fc.METADATA_FEATURE_NAME, config.inputs.features)
        meta_config = config.inputs.features[fc.METADATA_FEATURE_NAME]
        self.assertEqual(meta_config.length, fc.METADATA_FEATURE_LENGTH)
        self.assertFalse(meta_config.is_time_series)

    def test_local_global_config_unchanged(self):
        """Verify the original local_global config is NOT modified."""
        from astronet.astro_cnn_model.configurations import local_global

        config = local_global()
        config = configdict.ConfigDict(config)

        # Should NOT contain metadata_features
        self.assertNotIn(fc.METADATA_FEATURE_NAME, config.inputs.features)

        # Should still contain the original features
        self.assertIn("global_view", config.inputs.features)
        self.assertIn("local_view", config.inputs.features)
        self.assertIn("secondary_view", config.inputs.features)
        self.assertIn("depth_change", config.inputs.features)

    def test_metadata_routed_to_aux_features(self):
        """Verify metadata_features is routed to aux_features (not time_series)."""
        from astronet.astro_cnn_model.configurations import local_global_metadata

        config = local_global_metadata()
        config = configdict.ConfigDict(config)

        meta = config.inputs.features[fc.METADATA_FEATURE_NAME]
        self.assertFalse(meta.is_time_series,
                         "metadata_features should not be a time series")


class TestExistingTFRecords(unittest.TestCase):
    """Test that existing pre-built TFRecords still parse correctly.

    This test reads from the actual TFRecord files shipped with the project
    (astronet/tfrecords/) and verifies they can still be parsed with the
    original local_global configuration.
    """

    TFRECORD_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "astronet", "tfrecords")

    @unittest.skipUnless(
        os.path.exists(os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "astronet", "tfrecords", "test-00000-of-00001")),
        "Pre-built TFRecords not found — skipping existing data test")
    def test_existing_test_tfrecord_parses(self):
        """Verify existing test TFRecord parses with local_global config."""
        test_file = os.path.join(self.TFRECORD_DIR, "test-00000-of-00001")

        # Read first record
        record_iterator = tf.python_io.tf_record_iterator(test_file)
        serialized = next(record_iterator)
        ex = tf.train.Example.FromString(serialized)

        # Verify expected fields are present
        self.assertIn("global_view", ex.features.feature)
        self.assertIn("local_view", ex.features.feature)
        self.assertIn("secondary_view", ex.features.feature)
        self.assertIn("depth_change", ex.features.feature)
        self.assertIn("Disposition", ex.features.feature)

        # Verify field lengths
        self.assertEqual(
            len(ex.features.feature["global_view"].float_list.value), 201)
        self.assertEqual(
            len(ex.features.feature["local_view"].float_list.value), 61)

        # Verify metadata_features is NOT present (old format)
        self.assertNotIn(fc.METADATA_FEATURE_NAME, ex.features.feature)


if __name__ == "__main__":
    unittest.main()
