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

"""PyLightcurve-based physics feature extraction for AstroNet-Vetting.

This module extracts physically meaningful transit parameters from TESS light
curves and TCE catalog data. Features are computed using PyLightcurve for
transit model fitting and limb darkening coefficient calculation.

The extractor implements a hybrid approach:
  1. Attempt full transit model fit via PyLightcurve
  2. Fall back to analytical estimates if the fit fails

Results are cached to disk to avoid recomputation across runs.

Usage:
    extractor = PhysicsFeatureExtractor(cache_dir="/path/to/cache")
    features = extractor.extract(time, flux, period, duration, epoch, tce_row)
    tensor = extractor.to_tensor(features)  # shape (8,), normalized
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging
import os

import numpy as np

from astronet.physics_features import feature_config as fc

logger = logging.getLogger(__name__)


def _safe_log10(value, floor=1e-10):
    """Compute log10 with a floor to avoid log(0) or log(negative).

    Args:
        value: Scalar or array of positive values.
        floor: Minimum value to clamp to before taking log.

    Returns:
        log10 of max(value, floor).
    """
    return np.log10(max(float(value), floor))


def _clamp(value, vmin=fc.CLAMP_MIN, vmax=fc.CLAMP_MAX):
    """Clamp a scalar to [vmin, vmax]."""
    return float(np.clip(value, vmin, vmax))


def _is_finite_and_positive(value):
    """Check if a value is finite and positive."""
    return np.isfinite(value) and value > 0


class PhysicsFeatureExtractor(object):
    """Extracts physics-based features from TESS transit light curves.

    This class computes 8 physical features from transit light curve data
    and TCE catalog parameters:

        0: transit_depth          - Normalized log transit depth
        1: transit_duration       - Transit duration in days
        2: rp_over_rs             - Planet-to-star radius ratio
        3: impact_parameter       - Transit impact parameter b
        4: limb_darkening_coeff_1 - Quadratic limb darkening coefficient 1
        5: limb_darkening_coeff_2 - Quadratic limb darkening coefficient 2
        6: period                 - Normalized log orbital period
        7: snr                    - Normalized log signal-to-noise ratio

    Features are extracted using a hybrid approach: PyLightcurve transit model
    fitting is attempted first, with analytical fallbacks for robustness.
    Results can be cached to disk to avoid recomputation.
    """

    def __init__(self, cache_dir=None):
        """Initialize the physics feature extractor.

        Args:
            cache_dir: Optional directory path for caching extracted features.
                If None, no caching is performed. The directory is created
                if it does not exist.
        """
        self._cache_dir = cache_dir
        self._plc_available = False

        if cache_dir is not None:
            if not os.path.exists(cache_dir):
                os.makedirs(cache_dir)

        # Try to import pylightcurve
        try:
            import pylightcurve as plc
            self._plc = plc
            self._plc_available = True
            logger.info("PyLightcurve loaded successfully.")
        except ImportError:
            logger.warning(
                "PyLightcurve not installed. Using analytical fallbacks for "
                "all transit parameter estimates. Install with: "
                "pip install pylightcurve")

    def extract(self, time, flux, period, duration, epoch, tce_row):
        """Extract physics features from a TCE light curve.

        Args:
            time: 1D NumPy array of time values (BJD), phase-folded and sorted.
            flux: 1D NumPy array of normalized flux values.
            period: Orbital period in days.
            duration: Transit duration in days.
            epoch: Transit epoch (t0) in BJD.
            tce_row: Pandas Series or dict-like object containing TCE catalog
                columns. Expected columns: tic_id, Sectors, Transit_Depth,
                SN, teff, logg, star_rad, Qingress.

        Returns:
            Dictionary mapping feature names to float values.
        """
        tic_id = int(tce_row.tic_id) if hasattr(tce_row, 'tic_id') else 0
        sector = int(tce_row.Sectors) if hasattr(tce_row, 'Sectors') else 0

        # Check cache first
        cached = self._load_from_cache(tic_id, sector)
        if cached is not None:
            logger.debug("Cache hit for TIC %d sector %d", tic_id, sector)
            return cached

        features = {}

        # --- Feature 0: Transit Depth ---
        transit_depth_ppm = self._safe_get_float(tce_row, 'Transit_Depth', 0.0)
        if _is_finite_and_positive(transit_depth_ppm):
            features["transit_depth"] = (
                _safe_log10(transit_depth_ppm)
                / fc.NORM_CONSTANTS["transit_depth_log_scale"])
        else:
            features["transit_depth"] = fc.DEFAULT_VALUES["transit_depth"]

        # --- Feature 1: Transit Duration ---
        if np.isfinite(duration) and duration > 0:
            features["transit_duration"] = (
                float(duration) / fc.NORM_CONSTANTS["transit_duration_scale"])
        else:
            features["transit_duration"] = fc.DEFAULT_VALUES["transit_duration"]

        # --- Features 2-3: Rp/Rs and Impact Parameter ---
        rp_rs, impact_b = self._estimate_transit_params(
            time, flux, period, duration, epoch, tce_row)
        features["rp_over_rs"] = rp_rs
        features["impact_parameter"] = impact_b

        # --- Features 4-5: Limb Darkening Coefficients ---
        ldc1, ldc2 = self._estimate_limb_darkening(tce_row)
        features["limb_darkening_coeff_1"] = ldc1
        features["limb_darkening_coeff_2"] = ldc2

        # --- Feature 6: Period ---
        if np.isfinite(period) and period > 0:
            features["period"] = (
                _safe_log10(period) / fc.NORM_CONSTANTS["period_log_scale"])
        else:
            features["period"] = fc.DEFAULT_VALUES["period"]

        # --- Feature 7: SNR ---
        snr = self._compute_snr(time, flux, period, duration, epoch, tce_row)
        if _is_finite_and_positive(snr):
            features["snr"] = (
                _safe_log10(snr) / fc.NORM_CONSTANTS["snr_log_scale"])
        else:
            features["snr"] = fc.DEFAULT_VALUES["snr"]

        # Save to cache
        self._save_to_cache(tic_id, sector, features)

        return features

    def to_tensor(self, features_dict):
        """Convert a features dictionary to a normalized numpy array.

        Args:
            features_dict: Dictionary mapping feature names (from
                feature_config.FEATURE_NAMES) to float values.

        Returns:
            1D NumPy array of shape (METADATA_FEATURE_LENGTH,) with
            dtype float32. All values are finite and clamped to
            [CLAMP_MIN, CLAMP_MAX].
        """
        tensor = np.zeros(fc.METADATA_FEATURE_LENGTH, dtype=np.float32)

        for i, name in enumerate(fc.FEATURE_NAMES):
            value = features_dict.get(name, fc.DEFAULT_VALUES.get(name, 0.0))

            # Replace NaN/Inf with default
            if not np.isfinite(value):
                value = fc.DEFAULT_VALUES.get(name, 0.0)

            # Clamp to prevent extreme outliers
            tensor[i] = _clamp(value)

        return tensor

    # -------------------------------------------------------------------------
    # Transit parameter estimation
    # -------------------------------------------------------------------------

    def _estimate_transit_params(self, time, flux, period, duration, epoch,
                                 tce_row):
        """Estimate Rp/Rs and impact parameter from the light curve.

        Uses a hybrid approach: attempts PyLightcurve model fitting first,
        falls back to analytical estimates on failure.

        Args:
            time: Phase-folded time array.
            flux: Normalized flux array.
            period: Orbital period in days.
            duration: Transit duration in days.
            epoch: Transit epoch.
            tce_row: TCE catalog row.

        Returns:
            Tuple of (rp_over_rs, impact_parameter) as floats.
        """
        # Try PyLightcurve fit first
        if self._plc_available:
            try:
                rp_rs, impact_b = self._fit_transit_model(
                    time, flux, period, duration, epoch, tce_row)
                if (np.isfinite(rp_rs) and np.isfinite(impact_b)
                        and 0 < rp_rs < 1.0 and 0 <= impact_b <= 1.5):
                    return float(rp_rs), float(impact_b)
            except Exception as e:
                logger.debug("PyLightcurve fit failed: %s. Using analytical "
                             "fallback.", str(e))

        # Analytical fallback
        return self._analytical_transit_params(tce_row, duration, period)

    def _fit_transit_model(self, time, flux, period, duration, epoch, tce_row):
        """Fit a transit model using PyLightcurve.

        Args:
            time: Phase-folded time array.
            flux: Normalized flux array.
            period: Orbital period in days.
            duration: Transit duration in days.
            epoch: Transit epoch.
            tce_row: TCE catalog row.

        Returns:
            Tuple of (rp_over_rs, impact_parameter).

        Raises:
            RuntimeError: If the fit does not converge.
        """
        from scipy.optimize import minimize

        # Get initial estimates
        rp_rs_init, b_init = self._analytical_transit_params(
            tce_row, duration, period)

        # Estimate semi-major axis over stellar radius from Kepler's third law
        # Using simplified: a/Rs ~ (P/pi/dur) for circular orbits
        if duration > 0 and period > 0:
            a_over_rs_init = max(period / (np.pi * duration), 2.0)
        else:
            a_over_rs_init = 10.0

        # Inclination from impact parameter: cos(i) = b / (a/Rs)
        if a_over_rs_init > 0:
            cos_i = min(b_init / a_over_rs_init, 1.0)
            inclination_init = np.degrees(np.arccos(cos_i))
        else:
            inclination_init = 89.0

        # Get limb darkening coefficients for the model
        ldc1, ldc2 = self._estimate_limb_darkening(tce_row)

        # Select in-transit and near-transit points for fitting
        half_dur = duration / 2.0
        fit_mask = np.abs(time) < 3.0 * half_dur
        if np.sum(fit_mask) < 10:
            raise RuntimeError("Too few points for transit fit")

        fit_time = time[fit_mask]
        fit_flux = flux[fit_mask]

        plc = self._plc

        def model_residuals(params):
            rp_rs_p, a_rs_p, incl_p = params
            # Clamp parameters to physical range
            rp_rs_p = np.clip(rp_rs_p, 0.001, 0.5)
            a_rs_p = np.clip(a_rs_p, 1.5, 200.0)
            incl_p = np.clip(incl_p, 60.0, 90.0)

            try:
                # NOTE: PyLightcurve 4.x signature is:
                #   transit(limb_darkening_coefficients, rp_over_rs, period,
                #           sma_over_rs, eccentricity, inclination, periastron,
                #           mid_time, time_array, method='claret', precision=3)
                # (older versions took `method` as the first positional arg --
                # passing it that way here silently miscomputes every fit.)
                model_flux = plc.transit(
                    [ldc1, ldc2, 0.0, 0.0],  # limb_darkening_coefficients
                    rp_rs_p,                 # rp_over_rs
                    period,                  # period
                    a_rs_p,                  # sma_over_rs
                    0.0,                     # eccentricity
                    incl_p,                  # inclination
                    0.0,                     # periastron
                    0.0,                     # mid_time (transit centered at 0)
                    fit_time,                # time_array
                    method='claret'
                )
                return np.sum((fit_flux - model_flux) ** 2)
            except Exception:
                return 1e10

        x0 = [rp_rs_init, a_over_rs_init, inclination_init]
        result = minimize(
            model_residuals, x0,
            method='Nelder-Mead',
            options={'maxiter': 500, 'xatol': 1e-5, 'fatol': 1e-8}
        )

        if not result.success:
            raise RuntimeError("Transit fit did not converge: %s" % result.message)

        rp_rs_fit = np.clip(result.x[0], 0.001, 0.5)
        a_rs_fit = np.clip(result.x[1], 1.5, 200.0)
        incl_fit = np.clip(result.x[2], 60.0, 90.0)

        # Compute impact parameter: b = (a/Rs) * cos(i)
        impact_b_fit = a_rs_fit * np.cos(np.radians(incl_fit))

        return float(rp_rs_fit), float(impact_b_fit)

    def _analytical_transit_params(self, tce_row, duration, period):
        """Compute analytical estimates of Rp/Rs and impact parameter.

        These are fast, always-available fallbacks that don't require
        PyLightcurve.

        Args:
            tce_row: TCE catalog row with Transit_Depth and Qingress columns.
            duration: Transit duration in days.
            period: Orbital period in days.

        Returns:
            Tuple of (rp_over_rs, impact_parameter).
        """
        # Rp/Rs from transit depth: depth ~ (Rp/Rs)^2
        transit_depth_ppm = self._safe_get_float(tce_row, 'Transit_Depth', 0.0)
        if _is_finite_and_positive(transit_depth_ppm):
            depth_frac = transit_depth_ppm / 1e6
            rp_rs = float(np.sqrt(max(depth_frac, 0.0)))
        else:
            rp_rs = 0.0

        # Impact parameter from ingress fraction:
        # For a circular orbit: b ≈ sqrt(1 - (T_full/T_total)^2) * (a/Rs)
        # Simplified using Qingress: b ≈ 1 - 2*Qingress (rough approximation)
        qingress = self._safe_get_float(tce_row, 'Qingress', 0.25)
        if not np.isfinite(qingress):
            qingress = 0.25
        qingress = np.clip(qingress, 0.01, 0.49)

        # More refined estimate using transit geometry
        # T_full/T_total = 1 - 2*Qingress
        ratio = 1.0 - 2.0 * qingress
        if ratio > 0 and rp_rs > 0 and rp_rs < 1.0:
            # b = sqrt((1 - sqrt(depth)*ratio)^2 - ...) -- simplified
            # Use simpler: b ≈ cos(arcsin(ratio)) for approximate geometry
            impact_b = float(np.sqrt(max(1.0 - ratio ** 2, 0.0)))
        else:
            impact_b = 0.5

        impact_b = float(np.clip(impact_b, 0.0, 1.5))
        rp_rs = float(np.clip(rp_rs, 0.0, 0.5))

        return rp_rs, impact_b

    # -------------------------------------------------------------------------
    # Limb darkening
    # -------------------------------------------------------------------------

    def _estimate_limb_darkening(self, tce_row):
        """Estimate quadratic limb darkening coefficients.

        Attempts to use PyLightcurve's exotethys() with stellar parameters
        from the TCE catalog. Falls back to [0.0, 0.0] if parameters are
        unavailable or computation fails.

        Args:
            tce_row: TCE catalog row with teff and logg columns.

        Returns:
            Tuple of (ldc1, ldc2) as floats.
        """
        teff = self._safe_get_float(tce_row, 'teff', np.nan)
        logg = self._safe_get_float(tce_row, 'logg', np.nan)

        # Check if stellar params are available
        if not (np.isfinite(teff) and np.isfinite(logg)
                and teff > 2500 and teff < 50000
                and logg > 0 and logg < 6):
            return 0.0, 0.0

        if not self._plc_available:
            return 0.0, 0.0

        try:
            # NOTE: PyLightcurve 4.x renamed/replaced clablimb() with
            # exotethys(). Signature is:
            #   exotethys(stellar_logg, stellar_temperature, stellar_metallicity,
            #             filter_name, method='claret', stellar_model='phoenix')
            # It always returns 4 coefficients (claret-style); for the
            # quadratic law we only need the first two.
            ldc = self._plc.exotethys(
                float(logg),
                float(teff),
                fc.DEFAULT_MET,
                fc.TESS_FILTER,
                method='quad'
            )
            if ldc is not None and len(ldc) >= 2:
                ldc1 = float(np.clip(ldc[0], -1.0, 2.0))
                ldc2 = float(np.clip(ldc[1], -1.0, 2.0))
                if np.isfinite(ldc1) and np.isfinite(ldc2):
                    return ldc1, ldc2
        except Exception as e:
            logger.debug("Limb darkening computation failed: %s", str(e))

        return 0.0, 0.0

    # -------------------------------------------------------------------------
    # SNR estimation
    # -------------------------------------------------------------------------

    def _compute_snr(self, time, flux, period, duration, epoch, tce_row):
        """Compute signal-to-noise ratio of the transit signal.

        Uses the catalog SN value if available, otherwise estimates from
        the light curve data by comparing in-transit to out-of-transit flux.

        Args:
            time: Phase-folded time array.
            flux: Normalized flux array.
            period: Orbital period in days.
            duration: Transit duration in days.
            epoch: Transit epoch.
            tce_row: TCE catalog row.

        Returns:
            SNR as a positive float, or 0.0 if estimation fails.
        """
        # Prefer catalog SN if available
        catalog_sn = self._safe_get_float(tce_row, 'SN', np.nan)
        if _is_finite_and_positive(catalog_sn):
            return float(catalog_sn)

        # Estimate from light curve
        if len(time) < 10 or duration <= 0:
            return 0.0

        try:
            half_dur = duration / 2.0
            in_transit = np.where(np.abs(time) < half_dur)[0]
            out_transit = np.where(np.abs(time) >= half_dur)[0]

            if len(in_transit) < 3 or len(out_transit) < 3:
                return 0.0

            depth = np.median(flux[out_transit]) - np.median(flux[in_transit])
            noise = np.std(flux[out_transit])

            if noise > 0 and np.isfinite(depth):
                # Scale by sqrt of number of in-transit points
                snr = (depth / noise) * np.sqrt(len(in_transit))
                return max(float(snr), 0.0)
        except Exception:
            pass

        return 0.0

    # -------------------------------------------------------------------------
    # Caching
    # -------------------------------------------------------------------------

    def _get_cache_key(self, tic_id, sector):
        """Generate a cache filename for a specific TIC ID and sector.

        Args:
            tic_id: Integer TIC ID.
            sector: Integer sector number.

        Returns:
            Absolute path to the cache file.
        """
        if self._cache_dir is None:
            return None
        filename = "physics_tic%d_s%d.npz" % (int(tic_id), int(sector))
        return os.path.join(self._cache_dir, filename)

    def _load_from_cache(self, tic_id, sector):
        """Load cached features for a TIC ID and sector.

        Args:
            tic_id: Integer TIC ID.
            sector: Integer sector number.

        Returns:
            Dictionary of features if cache hit, or None if cache miss.
        """
        cache_path = self._get_cache_key(tic_id, sector)
        if cache_path is None or not os.path.exists(cache_path):
            return None

        try:
            data = np.load(cache_path, allow_pickle=True)
            features = {}
            for name in fc.FEATURE_NAMES:
                if name in data:
                    features[name] = float(data[name])
                else:
                    features[name] = fc.DEFAULT_VALUES.get(name, 0.0)
            return features
        except Exception as e:
            logger.debug("Failed to load cache for TIC %d: %s", tic_id, e)
            return None

    def _save_to_cache(self, tic_id, sector, features):
        """Save extracted features to the disk cache.

        Args:
            tic_id: Integer TIC ID.
            sector: Integer sector number.
            features: Dictionary mapping feature names to float values.
        """
        cache_path = self._get_cache_key(tic_id, sector)
        if cache_path is None:
            return

        try:
            np.savez(cache_path, **{
                name: np.float64(features.get(name, 0.0))
                for name in fc.FEATURE_NAMES
            })
        except Exception as e:
            logger.debug("Failed to save cache for TIC %d: %s", tic_id, e)

    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------

    @staticmethod
    def _safe_get_float(obj, attr_name, default=np.nan):
        """Safely get a float attribute from a Pandas Series or dict-like.

        Args:
            obj: Pandas Series, dict, or object with attributes.
            attr_name: Name of the attribute/key to look up.
            default: Value to return if lookup fails or value is not finite.

        Returns:
            Float value, or default if unavailable/invalid.
        """
        try:
            if hasattr(obj, attr_name):
                val = getattr(obj, attr_name)
            elif hasattr(obj, '__getitem__'):
                val = obj[attr_name]
            else:
                return default
            return float(val) if np.isfinite(float(val)) else default
        except (KeyError, AttributeError, ValueError, TypeError):
            return default
