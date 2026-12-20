import unittest
from pathlib import Path

import yaml

from confirm_hardness_v401 import confirmation_cases, load_context


class HardnessConfirmationV401Tests(unittest.TestCase):
    def test_confirmation_is_128_unique_models_disjoint_from_calibration(self):
        path = Path("config/hardness_calibration_v401.yaml")
        settings, recovery, _, _, _, _ = load_context(path)
        cases = confirmation_cases(settings, recovery)
        confirmation_ids = {str(row.model_id) for _, row in cases}
        calibration_ids = {
            str(row.model_id)
            for _, row, _ in __import__("recovery_v40").recovery_cases(recovery)
        }
        self.assertEqual(len(cases), 128)
        self.assertEqual(len(confirmation_ids), 128)
        self.assertFalse(confirmation_ids & calibration_ids)


if __name__ == "__main__":
    unittest.main()
