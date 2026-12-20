from __future__ import annotations

import sys
import unittest
import copy
import hashlib
import json
import os
import tempfile
from unittest import mock
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_bpass_composite_v3 import integration_weights
from inference_v3 import Artifacts, FluxPosterior, build_flux_observation, calzetti00_k, lognormal_flux_covariance, marginal_prior_probabilities, one_ensemble
from monitor_survey_v3 import process_is_alive
from production_grid_v3 import EMULATOR_FEATURES, TIMEOUT_RETRY_MULTIPLIER, design_frame, load_config as load_production_config, model_input as production_input
from provenance_v3 import atomic_replace
from run_scientific_pilots_v3 import anchors, load_config, model_input
from source_hardness_v3 import HardnessInterpolator, build_source_support, tied_stellar_logz
from summarize_scientific_validation_v3 import (
    ADVERSARIAL_SYSTEMATIC_GROUPS,
    COVARIANCE_SYSTEMATIC_GROUPS,
    MODELED_SENSITIVITY_GROUPS,
    atomic_deterministic_npz,
)
from systematic_recovery_v3 import VARIANTS as OUT_OF_FAMILY_VARIANTS
from synthetic_recovery_v3 import synthetic_row
from train_emulator_v3 import reusable_emulator


class IdentityScaler:
    def transform(self, values):
        return np.asarray(values, dtype=float)

    def inverse_transform(self, values):
        return np.asarray(values, dtype=float)


class ConstantModel:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def predict(self, values):
        return np.repeat(self.values[None, :], len(values), axis=0)


class GaussianPosterior:
    bounds = np.asarray([[-5.0, 5.0]])

    def log_prior(self, theta):
        return 0.0 if self.bounds[0, 0] <= theta[0] <= self.bounds[0, 1] else -np.inf

    def __call__(self, theta):
        return self.log_prior(theta) - 0.5 * float(theta[0]) ** 2


class V3ScientificTests(unittest.TestCase):
    def inference_config(self):
        return {
            "grid": {"axes": {"x": [-1.0, 1.0]}},
            "inference": {
                "ebv_bounds": [0.0, 1.5],
                "ebv_halfnormal_sigma": 0.3,
                "extinction_law_id": "CCM89",
                "extinction_rv": 3.1,
                "calibration_fractional_floor": 0.0,
                "log_amplitude_relative_bounds": [-2.0, 4.0],
                "likelihood_family": "gaussian",
            },
        }

    def test_constant_sfr_weights_are_normalized_and_causal(self):
        ages = np.asarray([1e6, 2e6, 4e6, 8e6])
        weights = integration_weights(ages, 3e6)
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertTrue(np.all(weights >= 0))
        self.assertEqual(weights[-1], 0.0)

    def test_raw_flux_observation_retains_negative_weak_line(self):
        config = self.inference_config()
        row = {
            "Hb_flux": 10.0,
            "Hb_err": 1.0,
            "Ha_flux": 30.0,
            "Ha_err": 2.0,
            "OIII5007_flux": -1.0,
            "OIII5007_err": 0.5,
        }
        observation = build_flux_observation(
            row, ["Ha_Hb", "OIII5007_Hb"], 3, config
        )
        np.testing.assert_allclose(observation.fluxes, [10.0, 30.0, -1.0])
        np.testing.assert_allclose(np.diag(observation.covariance), [1.0, 4.0, 0.25])

    def test_catalog_error_inflation_is_applied_before_likelihood(self):
        config = self.inference_config()
        config["inference"]["formal_error_scale_by_line"] = {"Hb": 2.0, "Ha_Hb": 3.0}
        row = {"Hb_flux": 10.0, "Hb_err": 1.0, "Ha_flux": 30.0, "Ha_err": 2.0}
        observation = build_flux_observation(row, ["Ha_Hb"], 2, config)
        np.testing.assert_allclose(np.diag(observation.covariance), [4.0, 36.0])

    def test_flux_posterior_uses_positive_amplitude_and_absolute_attenuation(self):
        config = self.inference_config()
        row = {"Hb_flux": 10.0, "Hb_err": 1.0, "Ha_flux": 30.0, "Ha_err": 2.0}
        observation = build_flux_observation(row, ["Ha_Hb"], 2, config)
        artifacts = Artifacts(
            model=ConstantModel([np.log10(3.0)]),
            x_scaler=IdentityScaler(),
            y_scaler=IdentityScaler(),
            metrics={},
            features=["x"],
            targets=["Ha_Hb"],
            residual_covariance=np.zeros((1, 1)),
        )
        posterior = FluxPosterior(observation, artifacts, config)
        model = posterior.model_fluxes(np.asarray([0.0, 0.0, 1.0]))
        np.testing.assert_allclose(model, [10.0, 30.0], rtol=1e-12)
        self.assertTrue(np.isfinite(posterior(np.asarray([0.0, 0.0, 1.0]))))
        prior = marginal_prior_probabilities(posterior, bins=10)
        np.testing.assert_allclose(prior.sum(axis=1), 1.0)
        self.assertGreater(prior[-2, 0], prior[-2, -1])

    def test_calzetti_curve_is_finite_and_bluer_lines_are_more_attenuated(self):
        values = calzetti00_k(np.asarray([6562.8, 4861.32, 3727.0]))
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(values[0] < values[1] < values[2])

    def test_dex_discrepancy_uses_exact_lognormal_flux_moments(self):
        covariance = np.asarray([[0.04, 0.01], [0.01, 0.09]])
        fluxes = np.asarray([2.0, 4.0])
        actual = lognormal_flux_covariance(fluxes, covariance)
        expected = np.outer(fluxes, fluxes) * np.expm1(np.log(10.0) ** 2 * covariance)
        np.testing.assert_allclose(actual, expected, rtol=1e-14)
        self.assertGreater(actual[0, 0], np.log(10.0) ** 2 * fluxes[0] ** 2 * covariance[0, 0])

    def test_pilot_design_is_matched_and_dust_is_compensated(self):
        config = load_config(Path("config/scientific_validation_v3.yaml"))
        design = anchors(config)
        self.assertEqual(len(design), 8)
        row = design.iloc[0].to_dict()
        variant = {"source": "burst_binary", "dust_fstar": 0.5}
        compensation = {
            "0.500": {
                "metal_scale_compensation_dex": 0.123,
                "nitrogen_compensation_dex": -0.014,
            }
        }
        text, metadata = model_input(row, variant, config, "test", compensation)
        self.assertIn("Fstar=0.500", text)
        self.assertIn("grains ISM", text)
        self.assertAlmostEqual(metadata["metal_scale_compensation_dex"], 0.123)
        self.assertAlmostEqual(metadata["nitrogen_compensation_dex"], -0.014)

    def test_hardness_interpolation_and_conditional_physical_support(self):
        path = Path(
            "runs/ionrad_v3_20260910/validation/source_hardness/bpass_burst_hardness.csv"
        )
        interpolator = HardnessInterpolator.from_csv(path, "binary_burst")
        stellar_logz = tied_stellar_logz(8.3, -0.2)
        value = interpolator.evaluate(np.asarray([6.5]), np.asarray([stellar_logz]))
        self.assertTrue(np.isfinite(value.to_numpy()).all())
        frame, support = build_source_support(
            interpolator,
            (7.3, 9.0),
            (6.0, 6.9),
            (-0.6, 0.2),
            samples_per_axis=8,
        )
        row = frame.iloc[len(frame) // 2]
        self.assertTrue(support.contains(row.oh12, row.h_He, row.h_Oplus))
        self.assertFalse(support.contains(row.oh12, row.h_He + 20.0, row.h_Oplus))

    def test_v3_design_is_disjoint_physical_and_nonduplicated(self):
        config = load_production_config(Path("config/galaxy_v3.yaml"))
        frame = design_frame(config)
        self.assertEqual(len(frame), 4877)
        self.assertEqual((frame.role == "training").sum(), 4109)
        self.assertEqual((frame.validation_purpose == "emulator_validation").sum(), 512)
        self.assertEqual((frame.validation_purpose == "posterior_recovery").sum(), 256)
        self.assertFalse(frame.duplicated(EMULATOR_FEATURES).any())

    def test_production_input_uses_fixed_gas_abundance_dust_convention(self):
        config = load_production_config(Path("config/galaxy_v3.yaml"))
        config = copy.deepcopy(config)
        config["grid"]["scientific_design_status"] = "ACCEPTED_FOR_PRODUCTION"
        config["grid"]["density_law"] = "constant_density"
        row = {
            "model_id": "test", "role": "training", "oh12": 8.3,
            "logU": -2.5, "logNO": -1.0, "lognH": 2.0,
            "source_logAgeYr": 6.5, "stellar_logZ_absolute": -2.4,
        }
        text = production_input(row, config)
        self.assertIn("Fstar=0.500", text)
        self.assertIn("metals -0.26720000 log", text)
        self.assertIn('3162277.66 -2.40000000', text)

    def test_synthetic_recovery_can_draw_correlated_structural_discrepancy(self):
        config = load_production_config(Path("config/galaxy_v3.yaml"))
        targets = ["Ha_Hb", "OIII5007_Hb"]
        grid_row = {"Ha_Hb": np.log10(2.86), "OIII5007_Hb": 0.2}
        row = synthetic_row(
            grid_row,
            targets,
            ebv=0.2,
            log_amplitude=2.0,
            config=config,
            rng=np.random.default_rng(42),
            structural_covariance=np.asarray([[0.01, 0.004], [0.004, 0.02]]),
        )
        discrepancy = np.asarray(row.attrs["structural_discrepancy_dex"])
        self.assertEqual(discrepancy.shape, (2,))
        self.assertTrue(np.isfinite(discrepancy).all())
        self.assertGreater(float(np.linalg.norm(discrepancy)), 0.0)

    def test_structural_covariance_archive_is_byte_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.npz"
            second = Path(directory) / "second.npz"
            values = {
                "targets": np.asarray(["a", "b"]),
                "covariance_dex2": np.asarray([[1.0, 0.2], [0.2, 2.0]]),
            }
            atomic_deterministic_npz(first, **values)
            atomic_deterministic_npz(second, **values)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_in_family_stellar_metallicity_is_not_double_counted(self):
        stellar_variants = {
            value
            for variants in MODELED_SENSITIVITY_GROUPS.values()
            for value in variants
        }
        covariance_variants = {
            value
            for variants in COVARIANCE_SYSTEMATIC_GROUPS.values()
            for value in variants
        }
        self.assertTrue(stellar_variants)
        self.assertTrue(stellar_variants.isdisjoint(covariance_variants))
        self.assertTrue(stellar_variants.isdisjoint(OUT_OF_FAMILY_VARIANTS))

    def test_extreme_optical_depth_is_adversarial_not_nominal(self):
        nominal = {
            value
            for variants in COVARIANCE_SYSTEMATIC_GROUPS.values()
            for value in variants
        }
        adversarial = {
            value
            for variants in ADVERSARIAL_SYSTEMATIC_GROUPS.values()
            for value in variants
        }
        self.assertIn("lyman_tau_1", adversarial)
        self.assertNotIn("lyman_tau_1", nominal)

    def test_emulator_uses_generator_coordinates_not_raw_hardness(self):
        self.assertEqual(
            EMULATOR_FEATURES,
            ["oh12", "logU", "logNO", "lognH", "source_logAgeYr", "stellar_logZ_absolute"],
        )
        self.assertNotIn("h_He", EMULATOR_FEATURES)
        self.assertNotIn("h_Oplus", EMULATOR_FEATURES)

    def test_frozen_emulator_reuse_requires_every_artifact_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = {
                "model": "emulator.joblib",
                "x_scaler": "x_scaler.joblib",
                "y_scaler": "y_scaler.joblib",
                "local_residual_model": "local_residual_model.npz",
            }
            hashes = {}
            for key, filename in names.items():
                payload = key.encode("utf-8")
                (root / filename).write_bytes(payload)
                hashes[f"{key}_sha256"] = hashlib.sha256(payload).hexdigest().upper()
            metadata = {
                "artifact_schema_version": 4,
                "scientific_use_allowed": True,
                "config_sha256": "CONFIG",
                "code_manifest_sha256": "CODE",
                "grid_sha256": "GRID",
                "artifacts": hashes,
            }
            (root / "emulator_metrics.json").write_text(json.dumps(metadata), encoding="utf-8")
            self.assertTrue(reusable_emulator(root, "CONFIG", "CODE", "GRID")[0])
            (root / "emulator.joblib").write_bytes(b"changed")
            self.assertFalse(reusable_emulator(root, "CONFIG", "CODE", "GRID")[0])

    def test_process_liveness_check_is_non_destructive(self):
        self.assertTrue(process_is_alive(os.getpid()))

    def test_atomic_replace_retries_transient_windows_reader_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            temporary, destination = root / "state.tmp", root / "state.json"
            temporary.write_text("new", encoding="utf-8")
            destination.write_text("old", encoding="utf-8")
            real_replace = os.replace
            effects = [PermissionError("reader lock"), PermissionError("reader lock")]

            def transient_replace(source, target):
                if effects:
                    raise effects.pop(0)
                return real_replace(source, target)

            with mock.patch("provenance_v3.os.replace", side_effect=transient_replace):
                atomic_replace(
                    temporary,
                    destination,
                    attempts=3,
                    initial_delay_seconds=0.0,
                    maximum_delay_seconds=0.0,
                )
            self.assertEqual(destination.read_text(encoding="utf-8"), "new")

    def test_timeout_retry_is_extended_without_changing_scientific_config(self):
        self.assertEqual(TIMEOUT_RETRY_MULTIPLIER, 3)

    def test_emcee_proposal_sequence_is_seeded(self):
        config = {
            "inference": {
                "sampler": {
                    "walkers": 4,
                    "check_interval_steps": 10,
                    "minimum_steps": 20,
                    "maximum_steps": 20,
                    "burn_in_tau_multiplier": 3.0,
                    "minimum_postburn_tau_multiples": 50.0,
                    "minimum_ess_per_parameter": 400,
                    "minimum_acceptance_fraction": 0.0,
                    "maximum_acceptance_fraction": 1.0,
                }
            }
        }
        first = one_ensemble(GaussianPosterior(), np.asarray([0.0]), config, 1234)
        second = one_ensemble(GaussianPosterior(), np.asarray([0.0]), config, 1234)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])


if __name__ == "__main__":
    unittest.main()
