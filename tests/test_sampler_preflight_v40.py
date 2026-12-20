import unittest

from sampler_preflight_v40 import summarize


class SamplerPreflightV40Tests(unittest.TestCase):
    def test_summary_prefers_more_converged_cases_before_tau(self):
        records = []
        for strategy, passed, tau, ess in (
            ("local_stretch", False, 20.0, 1000.0),
            ("mixed_differential_evolution", True, 40.0, 500.0),
        ):
            records.append(
                {
                    "candidate": "candidate",
                    "strategy": strategy,
                    "status": "success",
                    "maximum_tau": tau,
                    "minimum_ess": ess,
                    "diagnostics": {
                        "ensemble_passed": passed,
                        "acceptance_fraction": 0.3,
                    },
                }
            )
        summary = summarize(
            records, ["local_stretch", "mixed_differential_evolution"]
        )
        self.assertEqual(
            summary["candidate"]["preferred_for_sbc_preflight"],
            "mixed_differential_evolution",
        )


if __name__ == "__main__":
    unittest.main()
