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

"""Unit tests for the PhysicsFeatureExtractor."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import shutil
import tempfile
import unittest

import numpy as np

from astronet.physics_features import feature_config as fc
from astronet.physics_features.feature_extractor import PhysicsFeatureExtractor


class MockTCERow(object):
    """Mock TCE catalog row for testing without Pandas dependency."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __getitem__(self, key):
        return getattr(self, key)

    def __contains__(self, key):
        return hasattr(self, key)


def _make_synthetic_transit(period=5.0, duration=0.2, depth=0.01,
                            n_points=500, noise_level=0.001, seed=42):
    """Generate a synthetic phase-folded transit light curve.

    Args:
        period: Orbital period in days.
        duration: Transit duration in days.
        depth: Fractional transit depth.
        n_points: Number of data points.
        noise_level: Standard deviation of Gaussian noise.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (time, flux) arrays. Time is phase-folded and sorted,
        centered on the transit at t=0.
    """
    rng = np.random.RandomState(seed)
    time = np.linspace(-period / 2, period / 2, n_points)
    flux = np.ones(n_points)

    # Add box-shaped transit
    in_transit = np.abs(time) < duration / 2
    flux[in_transit] -= depth

    # Add noise
    flux += rng.normal(0, noise_level, n_points)

    return time, flux


def _make_default_tce(**overrides):
    """Create a default mock TCE row with sensible defaults."""
    defaults = dict(
        tic_id=123456789,
        Sectors=1,
        Transit_Depth=1000.0,  # ppm
        Duration=0.2,  # days
        Period=5.0,
        Epoc=1325.5,
        SN=15.0,
        Qingress=0.15,
        teff=5778.0,
        logg=4.44,
        star_rad=1.0,
        star_mass=1.0,
        Tmag=10.0,
    )
    defaults.update(overrides)
    return MockTCERow(**defaults)


class TestPhysicsFeatureExtractor(unittest.TestCase):
    """Unit tests for PhysicsFeatureExtractor."""

    def setUp(self):
        """Create extractor without cache and without PyLightcurve dependency."""
        self.extractor = PhysicsFeatureExtractor(cache_dir=None)
        self.time, self.flux = _make_synthetic_transit()
        self.tce = _make_default_tce()

    def test_extract_returns_all_features(self):
        """Verify extract() returns a dict with all 8 expected feature keys."""
        features = self.extractor.extract(
            self.time, self.flux,
            self.tce.Period, self.tce.Duration, self.tce.Epoc, self.tce)

        self.assertIsInstance(features, dict)
        for name in fc.FEATURE_NAMES:
            self.assertIn(name, features,
                          "Missing feature: %s" % name)
            self.assertIsInstance(features[name], float,
                                 "Feature %s is not float" % name)

    def test_extract_with_synthetic_transit(self):
        """Verify extracted features are physically reasonable for a known transit."""
        features = self.extractor.extract(
            self.time, self.flux,
            self.tce.Period, self.tce.Duration, self.tce.Epoc, self.tce)

        # Transit depth: 1000 ppm → log10(1000)/6 ≈ 0.5
        self.assertAlmostEqual(features["transit_depth"], 0.5, places=1)

        # Period: 5 days → log10(5)/3 ≈ 0.233
        self.assertAlmostEqual(features["period"],
                               np.log10(5.0) / 3.0, places=2)

        # SNR should use catalog SN=15 → log10(15)/3 ≈ 0.392
        self.assertAlmostEqual(features["snr"],
                               np.log10(15.0) / 3.0, places=2)

        # Rp/Rs from depth: sqrt(1000/1e6) ≈ 0.0316
        self.assertGreater(features["rp_over_rs"], 0.01)
        self.assertLess(features["rp_over_rs"], 0.2)

        # Impact parameter should be in [0, 1.5]
        self.assertGreaterEqual(features["impact_parameter"], 0.0)
        self.assertLessEqual(features["impact_parameter"], 1.5)

    def test_extract_with_missing_stellar_params(self):
        """Verify graceful fallback when teff/logg are NaN."""
        tce = _make_default_tce(teff=float('nan'), logg=float('nan'))
        features = self.extractor.extract(
            self.time, self.flux,
            tce.Period, tce.Duration, tce.Epoc, tce)

        # LDC should fall back to [0, 0]
        self.assertEqual(features["limb_darkening_coeff_1"], 0.0)
        self.assertEqual(features["limb_darkening_coeff_2"], 0.0)

        # Other features should still be extracted
        self.assertNotEqual(features["transit_depth"], 0.0)
        self.assertNotEqual(features["period"], 0.0)

    def test_limb_darkening_fallback(self):
        """Verify [0, 0] returned when stellar params out of range."""
        # Temperature out of valid range
        tce = _make_default_tce(teff=100.0, logg=0.01)
        features = self.extractor.extract(
            self.time, self.flux,
            tce.Period, tce.Duration, tce.Epoc, tce)

        self.assertEqual(features["limb_darkening_coeff_1"], 0.0)
        self.assertEqual(features["limb_darkening_coeff_2"], 0.0)

    def test_to_tensor_shape_and_dtype(self):
        """Verify to_tensor() returns correct shape and dtype."""
        features = self.extractor.extract(
            self.time, self.flux,
            self.tce.Period, self.tce.Duration, self.tce.Epoc, self.tce)
        tensor = self.extractor.to_tensor(features)

        self.assertEqual(tensor.shape, (fc.METADATA_FEATURE_LENGTH,))
        self.assertEqual(tensor.dtype, np.float32)

    def test_to_tensor_all_finite(self):
        """Verify all tensor values are finite after normalization."""
        features = self.extractor.extract(
            self.time, self.flux,
            self.tce.Period, self.tce.Duration, self.tce.Epoc, self.tce)
        tensor = self.extractor.to_tensor(features)

        self.assertTrue(np.all(np.isfinite(tensor)),
                        "Tensor contains non-finite values: %s" % tensor)

    def test_to_tensor_clamped(self):
        """Verify all tensor values are within clamp range."""
        features = self.extractor.extract(
            self.time, self.flux,
            self.tce.Period, self.tce.Duration, self.tce.Epoc, self.tce)
        tensor = self.extractor.to_tensor(features)

        self.assertTrue(np.all(tensor >= fc.CLAMP_MIN),
                        "Values below CLAMP_MIN: %s" % tensor)
        self.assertTrue(np.all(tensor <= fc.CLAMP_MAX),
                        "Values above CLAMP_MAX: %s" % tensor)

    def test_to_tensor_nan_handling(self):
        """Verify NaN values in features dict are replaced with defaults."""
        features = {name: float('nan') for name in fc.FEATURE_NAMES}
        tensor = self.extractor.to_tensor(features)

        self.assertTrue(np.all(np.isfinite(tensor)),
                        "NaN not replaced: %s" % tensor)

    def test_to_tensor_missing_keys(self):
        """Verify missing keys in features dict use defaults."""
        features = {"transit_depth": 0.5}  # Only one feature
        tensor = self.extractor.to_tensor(features)

        self.assertEqual(tensor.shape, (fc.METADATA_FEATURE_LENGTH,))
        self.assertTrue(np.all(np.isfinite(tensor)))

    def test_snr_from_catalog(self):
        """Verify SNR uses catalog SN when available."""
        tce = _make_default_tce(SN=25.0)
        features = self.extractor.extract(
            self.time, self.flux,
            tce.Period, tce.Duration, tce.Epoc, tce)

        expected_snr = np.log10(25.0) / fc.NORM_CONSTANTS["snr_log_scale"]
        self.assertAlmostEqual(features["snr"], expected_snr, places=3)

    def test_snr_from_light_curve(self):
        """Verify SNR estimated from LC when catalog SN is NaN."""
        tce = _make_default_tce(SN=float('nan'))
        # Use a transit with good SNR
        time, flux = _make_synthetic_transit(depth=0.01, noise_level=0.0005)
        features = self.extractor.extract(
            time, flux, tce.Period, tce.Duration, tce.Epoc, tce)

        # Should have a positive SNR
        self.assertGreater(features["snr"], 0.0)


class TestFeatureCache(unittest.TestCase):
    """Tests for the disk caching functionality."""

    def setUp(self):
        """Create a temporary cache directory."""
        self.cache_dir = tempfile.mkdtemp(prefix="physics_cache_test_")
        self.extractor = PhysicsFeatureExtractor(cache_dir=self.cache_dir)
        self.time, self.flux = _make_synthetic_transit()
        self.tce = _make_default_tce()

    def tearDown(self):
        """Clean up temporary cache directory."""
        shutil.rmtree(self.cache_dir, ignore_errors=True)

    def test_cache_roundtrip(self):
        """Verify features survive a cache write/read roundtrip."""
        # First extraction: computes and caches
        features1 = self.extractor.extract(
            self.time, self.flux,
            self.tce.Period, self.tce.Duration, self.tce.Epoc, self.tce)

        # Verify cache file was created
        cache_path = self.extractor._get_cache_key(
            self.tce.tic_id, self.tce.Sectors)
        self.assertTrue(os.path.exists(cache_path),
                        "Cache file not created at %s" % cache_path)

        # Second extraction: should load from cache
        features2 = self.extractor.extract(
            self.time, self.flux,
            self.tce.Period, self.tce.Duration, self.tce.Epoc, self.tce)

        # Values should match
        for name in fc.FEATURE_NAMES:
            self.assertAlmostEqual(
                features1[name], features2[name], places=6,
                msg="Cache mismatch for %s" % name)

    def test_cache_miss(self):
        """Verify None returned for non-existent cache entry."""
        result = self.extractor._load_from_cache(999999999, 99)
        self.assertIsNone(result)

    def test_no_cache_when_dir_is_none(self):
        """Verify no caching when cache_dir is None."""
        extractor = PhysicsFeatureExtractor(cache_dir=None)
        cache_key = extractor._get_cache_key(123, 1)
        self.assertIsNone(cache_key)


class TestAnalyticalFallback(unittest.TestCase):
    """Tests for the analytical transit parameter estimation."""

    def setUp(self):
        self.extractor = PhysicsFeatureExtractor(cache_dir=None)

    def test_rp_rs_from_depth(self):
        """Verify Rp/Rs analytical estimate from transit depth."""
        # 10000 ppm depth → Rp/Rs = sqrt(0.01) = 0.1
        tce = _make_default_tce(Transit_Depth=10000.0)
        rp_rs, _ = self.extractor._analytical_transit_params(
            tce, tce.Duration, tce.Period)
        self.assertAlmostEqual(rp_rs, 0.1, places=2)

    def test_rp_rs_zero_depth(self):
        """Verify Rp/Rs is 0 for zero depth."""
        tce = _make_default_tce(Transit_Depth=0.0)
        rp_rs, _ = self.extractor._analytical_transit_params(
            tce, tce.Duration, tce.Period)
        self.assertEqual(rp_rs, 0.0)

    def test_impact_parameter_range(self):
        """Verify impact parameter is in valid range."""
        for qingress in [0.05, 0.1, 0.2, 0.3, 0.4]:
            tce = _make_default_tce(Qingress=qingress)
            _, impact_b = self.extractor._analytical_transit_params(
                tce, tce.Duration, tce.Period)
            self.assertGreaterEqual(impact_b, 0.0,
                                    "b < 0 for Qingress=%s" % qingress)
            self.assertLessEqual(impact_b, 1.5,
                                 "b > 1.5 for Qingress=%s" % qingress)


class TestEdgeCases(unittest.TestCase):
    """Tests for edge cases and error handling."""

    def setUp(self):
        self.extractor = PhysicsFeatureExtractor(cache_dir=None)

    def test_empty_light_curve(self):
        """Verify extraction handles very short light curves."""
        time = np.array([0.0, 0.1])
        flux = np.array([1.0, 1.0])
        tce = _make_default_tce()

        # Should not raise, should return default-ish features
        features = self.extractor.extract(
            time, flux, tce.Period, tce.Duration, tce.Epoc, tce)
        tensor = self.extractor.to_tensor(features)

        self.assertEqual(tensor.shape, (fc.METADATA_FEATURE_LENGTH,))
        self.assertTrue(np.all(np.isfinite(tensor)))

    def test_zero_period(self):
        """Verify extraction handles zero period gracefully."""
        time, flux = _make_synthetic_transit()
        tce = _make_default_tce(Period=0.0)

        features = self.extractor.extract(
            time, flux, 0.0, tce.Duration, tce.Epoc, tce)

        # Period feature should use default
        self.assertEqual(features["period"], fc.DEFAULT_VALUES["period"])

    def test_negative_duration(self):
        """Verify extraction handles negative duration gracefully."""
        time, flux = _make_synthetic_transit()
        tce = _make_default_tce(Duration=-1.0)

        features = self.extractor.extract(
            time, flux, tce.Period, -1.0, tce.Epoc, tce)

        self.assertEqual(features["transit_duration"],
                         fc.DEFAULT_VALUES["transit_duration"])

    def test_all_nan_tce(self):
        """Verify extraction handles all-NaN TCE catalog row."""
        time, flux = _make_synthetic_transit()
        tce = _make_default_tce(
            Transit_Depth=float('nan'),
            SN=float('nan'),
            teff=float('nan'),
            logg=float('nan'),
            Qingress=float('nan'),
        )

        features = self.extractor.extract(
            time, flux, tce.Period, tce.Duration, tce.Epoc, tce)
        tensor = self.extractor.to_tensor(features)

        self.assertTrue(np.all(np.isfinite(tensor)),
                        "NaN in output tensor: %s" % tensor)


class TestFeatureConfig(unittest.TestCase):
    """Tests for the feature configuration module."""

    def test_feature_length_matches_names(self):
        """Verify METADATA_FEATURE_LENGTH matches number of FEATURE_NAMES."""
        self.assertEqual(fc.METADATA_FEATURE_LENGTH, len(fc.FEATURE_NAMES))

    def test_default_values_cover_all_features(self):
        """Verify DEFAULT_VALUES has an entry for every feature."""
        for name in fc.FEATURE_NAMES:
            self.assertIn(name, fc.DEFAULT_VALUES,
                          "Missing default for: %s" % name)

    def test_clamp_range_valid(self):
        """Verify clamp range is sensible."""
        self.assertLess(fc.CLAMP_MIN, 0)
        self.assertGreater(fc.CLAMP_MAX, 0)
        self.assertLess(fc.CLAMP_MIN, fc.CLAMP_MAX)


if __name__ == "__main__":
    unittest.main()
