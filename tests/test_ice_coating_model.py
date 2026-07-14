from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


BACKEND_MODEL_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_MODEL_DIR))

from model_packages.icing_prediction import IceCoatingModel


class IceCoatingModelTests(unittest.TestCase):
    def test_rime_classification_and_positive_increment(self) -> None:
        model = IceCoatingModel()
        result = model.run_fields(
            np.array([263.15]),
            np.array([262.15]),
            np.array([5.0]),
            np.array([1.0]),
            np.array([0.0]),
        )
        self.assertEqual(3, int(result["ice_type"][0]))
        self.assertGreater(float(result["increment_m"][0]), 0.0)

    def test_non_icing_cells_do_not_divide_by_zero(self) -> None:
        model = IceCoatingModel()
        result = model.run_fields(
            np.array([278.15]),
            np.array([277.15]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([0.0]),
        )
        self.assertEqual(0, int(result["ice_type"][0]))
        self.assertEqual(0.0, float(result["increment_m"][0]))


if __name__ == "__main__":
    unittest.main()
