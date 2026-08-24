from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr


BACKEND_MODEL_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_MODEL_DIR))

from services.icing_prediction.input_contract import apply_input_contract, canonical_mapping_template
from services.icing_prediction.result_writer import ICING_LEVEL_POLICY_VERSION, icing_level, write_icing_result


def canonical_input() -> xr.Dataset:
    shape = (2, 3, 3)
    values = np.full(shape, 273.15, dtype=np.float64)
    fields = {
        "t2m": (("valid_time", "latitude", "longitude"), values.copy()),
        "d2m": (("valid_time", "latitude", "longitude"), values.copy() - 1.0),
        "u10": (("valid_time", "latitude", "longitude"), np.full(shape, 3.0)),
        "v10": (("valid_time", "latitude", "longitude"), np.full(shape, 4.0)),
        "tp": (("valid_time", "latitude", "longitude"), np.full(shape, 0.001)),
    }
    return xr.Dataset(
        fields,
        coords={
            "valid_time": np.asarray(["2025-01-01T00", "2025-01-01T01"], dtype="datetime64[s]"),
            "latitude": [42.0, 43.0, 44.0],
            "longitude": [124.0, 125.0, 126.0],
        },
    )


class IcingInputContractTests(unittest.TestCase):
    def test_mapping_template_is_source_neutral(self) -> None:
        mapping = canonical_mapping_template()
        self.assertEqual({"t2m", "d2m", "u10", "v10", "tp"}, set(mapping))
        self.assertEqual("t2m", mapping["t2m"].source_name)
        self.assertEqual("K", mapping["t2m"].unit)

    def test_fills_only_an_isolated_interior_gap(self) -> None:
        source = canonical_input()
        source["t2m"].values[0, 1, 1] = np.nan
        source["d2m"].values[1, 0, 0] = np.nan

        prepared, quality = apply_input_contract(source)

        self.assertEqual(273.15, float(prepared["t2m"].values[0, 1, 1]))
        self.assertTrue(np.isnan(prepared["d2m"].values[1, 0, 0]))
        self.assertEqual(1, quality["filled_grid_cells"]["t2m"])
        self.assertEqual(1, quality["masked_grid_cells"])
        self.assertEqual("v1", quality["input_contract_version"])

    def test_rejects_a_missing_required_time_slice(self) -> None:
        source = canonical_input()
        source["tp"].values[1, :, :] = np.nan

        with self.assertRaisesRegex(ValueError, "整小时缺失"):
            apply_input_contract(source)

    def test_15_mm_level_boundary_and_masked_product(self) -> None:
        self.assertEqual([3, 4], icing_level(np.array([14.99, 15.0])).tolist())
        self.assertEqual("v2", ICING_LEVEL_POLICY_VERSION)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir, result = write_icing_result(
                output_root=root,
                run_name="masked",
                times=["2025-01-01T00:00:00"],
                latitudes=np.array([43.0]),
                longitudes=np.array([125.0, 126.0]),
                province_mask=np.array([[True, True]]),
                ice_type=np.array([[[3, 3]]], dtype=np.int8),
                thickness_mm=np.array([[[15.2, np.nan]]]),
                metadata={"input_contract_version": "v1"},
            )
            with xr.open_dataset(run_dir / result["icing_forecast_url"]) as forecast:
                self.assertTrue(np.isnan(forecast["net_ice_thickness_mm"].values[0, 0, 1]))
                self.assertEqual("v2", forecast.attrs["icing_level_policy_version"])
            self.assertEqual("15+", result["colorbar"]["overflow_label"])
            self.assertEqual(1, result["frames"][0]["active_grid_cells"])

    def test_hides_sub_tenth_millimetre_from_operational_product(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir, result = write_icing_result(
                output_root=root,
                run_name="display-threshold",
                times=["2025-01-01T00:00:00"],
                latitudes=np.array([43.0]),
                longitudes=np.array([125.0, 126.0]),
                province_mask=np.array([[True, True]]),
                ice_type=np.array([[[3, 3]]], dtype=np.int8),
                thickness_mm=np.array([[[0.099, 0.101]]]),
                metadata={},
            )
            with xr.open_dataset(run_dir / result["icing_forecast_url"]) as forecast:
                self.assertEqual([0, 1], forecast["icing_level"].values[0, 0].tolist())
                self.assertEqual([0.099, 0.101], forecast["net_ice_thickness_mm"].values[0, 0].tolist())
            self.assertEqual(0.1, result["min_display_thickness_mm"])
            self.assertEqual(1, result["frames"][0]["active_grid_cells"])


if __name__ == "__main__":
    unittest.main()
