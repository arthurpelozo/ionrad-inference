import unittest

from expanded_recovery_v406 import evaluate_records


def record(case_id, variant, biases, valid=True):
    names = ["oh12", "logU", "logNO", "ebv", "lognH"]
    truth = {name: 0.0 for name in names}
    q50 = [biases[name] for name in names]
    return {
        "case_id": case_id,
        "variant_id": variant,
        "anchor_id": "a00",
        "case_kind": "test",
        "status": "success",
        "sampler_valid": valid,
        "truth": truth,
        "posterior": {
            "parameter_names": names,
            "q16": [-1.0] * len(names),
            "q50": q50,
            "q84": [1.0] * len(names),
        },
    }


class ExpandedRecoveryV406Tests(unittest.TestCase):
    def settings(self):
        return {
            "scientific_role": "test",
            "expected_cases": 2,
            "gate": {
                "minimum_success_fraction": 0.95,
                "minimum_sampler_valid_fraction": 0.90,
                "robust_primary_parameters": ["oh12", "logU", "logNO", "ebv"],
                "model_dependent_diagnostics": ["lognH"],
                "maximum_absolute_nonadversarial_variant_median_bias": {
                    "oh12": 0.20,
                    "logU": 0.30,
                    "logNO": 0.25,
                    "ebv": 0.12,
                    "lognH": 0.35,
                },
                "adversarial_variants_excluded_from_nominal_bias_gate": [
                    "tauLy1_adversarial"
                ],
            },
        }

    def test_density_failure_does_not_promote_density_or_fail_primary_gate(self):
        biases = {"oh12": 0.02, "logU": 0.03, "logNO": 0.04, "ebv": 0.01, "lognH": 0.50}
        records = [record("a", "pressure", biases), record("b", "pressure", biases)]
        result, _ = evaluate_records(self.settings(), records)
        self.assertTrue(result["expanded_recovery_primary_gate_passed"])
        self.assertFalse(result["diagnostic_population_reportability"]["lognH"])

    def test_primary_failure_stops_advancement(self):
        biases = {"oh12": 0.25, "logU": 0.03, "logNO": 0.04, "ebv": 0.01, "lognH": 0.10}
        records = [record("a", "pressure", biases), record("b", "pressure", biases)]
        result, _ = evaluate_records(self.settings(), records)
        self.assertFalse(result["expanded_recovery_primary_gate_passed"])

    def test_adversarial_variant_is_not_used_to_relax_nominal_gate(self):
        nominal = {"oh12": 0.02, "logU": 0.03, "logNO": 0.04, "ebv": 0.01, "lognH": 0.10}
        extreme = {"oh12": 1.0, "logU": 1.0, "logNO": 1.0, "ebv": 1.0, "lognH": 1.0}
        records = [
            record("a", "pressure", nominal),
            record("b", "tauLy1_adversarial", extreme),
        ]
        result, _ = evaluate_records(self.settings(), records)
        self.assertTrue(result["expanded_recovery_primary_gate_passed"])


if __name__ == "__main__":
    unittest.main()

