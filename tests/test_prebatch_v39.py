import unittest

import numpy as np
import pandas as pd

from audit_prebatch_v39 import DisjointSet, canonical_spectra


class PrebatchPopulationTests(unittest.TestCase):
    def test_connected_components_are_transitive(self):
        groups = DisjointSet(np.asarray([1, 2, 3, 9]))
        groups.union(1, 2)
        groups.union(2, 3)
        self.assertEqual(groups.find(1), groups.find(3))
        self.assertNotEqual(groups.find(1), groups.find(9))

    def test_canonical_spectrum_uses_declared_quality_order(self):
        frame = pd.DataFrame(
            {
                "source_row": [10, 11, 20],
                "plate": [1, 1, 2],
                "mjd": [1, 2, 1],
                "fiber": [1, 1, 2],
                "Ha_flux": [10.0, 20.0, 10.0],
                "Ha_err": [1.0, 1.0, 1.0],
                "Hb_flux": [10.0, 20.0, 10.0],
                "Hb_err": [1.0, 1.0, 1.0],
                "OIII5007_flux": [10.0, 20.0, 10.0],
                "OIII5007_err": [1.0, 1.0, 1.0],
                "NII6584_flux": [10.0, 20.0, 10.0],
                "NII6584_err": [1.0, 1.0, 1.0],
                "spectrum_median_sn": [50.0, 10.0, 30.0],
            }
        )
        selected = canonical_spectra(frame, {10: 10, 11: 10, 20: 20})
        self.assertEqual(set(selected.source_row), {11, 20})
        self.assertEqual(int(selected.loc[selected.object_group_id == 10, "repeat_count"].iloc[0]), 2)


if __name__ == "__main__":
    unittest.main()
