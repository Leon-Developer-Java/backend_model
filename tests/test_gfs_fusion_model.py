from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import xarray as xr


BACKEND_MODEL_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_MODEL_DIR))

from model_packages.icing_prediction.gfs_fusion_model import IcingConfig, calculate_gfs_icing_thickness


def fields(temperature_c: list[float], *, wind: float = 8.0, precip: list[float] | None = None, clwc: list[float] | None = None) -> xr.Dataset:
    count = len(temperature_c)
    shape = (count, 1, 1)
    coords = {
        "time": np.datetime64("2025-01-01T00") + np.arange(count) * np.timedelta64(1, "h"),
        "latitude": [43.0],
        "longitude": [125.0],
    }
    temperature = np.asarray(temperature_c, dtype=np.float32).reshape(shape) + 273.15
    data = {
        "t2m": (("time", "latitude", "longitude"), temperature),
        "d2m": (("time", "latitude", "longitude"), temperature - 0.4),
        "u10": (("time", "latitude", "longitude"), np.full(shape, wind, dtype=np.float32)),
        "v10": (("time", "latitude", "longitude"), np.zeros(shape, dtype=np.float32)),
    }
    if precip is not None:
        data["tp"] = (("time", "latitude", "longitude"), np.asarray(precip, dtype=np.float32).reshape(shape))
    if clwc is not None:
        data["clwc"] = (("time", "latitude", "longitude"), np.asarray(clwc, dtype=np.float32).reshape(shape))
        data["ciwc"] = (("time", "latitude", "longitude"), np.zeros(shape, dtype=np.float32))
    return xr.Dataset(data, coords=coords)


class GfsFusionModelTests(unittest.TestCase):
    def test_wet_snow_growth_is_reachable_above_freezing(self) -> None:
        result = calculate_gfs_icing_thickness(
            fields([1.0], wind=5.0, precip=[0.1]),
            IcingConfig(precip_mode="incremental"),
        )
        self.assertEqual(4, int(result["ice_type"].values[0, 0, 0]))
        self.assertGreater(float(result["icing_growth_mm"].values[0, 0, 0]), 0.0)

    def test_model_cloud_water_is_unit_converted_without_ice_water_subtraction(self) -> None:
        source = fields([-5.0], clwc=[1e-5])
        source["ciwc"].values[:] = 5e-6
        result = calculate_gfs_icing_thickness(source)
        self.assertAlmostEqual(1.225e-5, float(result["liquid_water_content"].values[0, 0, 0]), places=10)

        source["clwc"].values[:] = 0.01225
        source["clwc"].attrs["units"] = "g m-3"
        converted = calculate_gfs_icing_thickness(source)
        self.assertAlmostEqual(1.225e-5, float(converted["liquid_water_content"].values[0, 0, 0]), places=10)

    def test_uses_one_growth_equation_for_model_and_diagnostic_liquid_water(self) -> None:
        source = fields([-5.0], clwc=[1e-3])
        model_lwc = calculate_gfs_icing_thickness(source)
        diagnostic_lwc = calculate_gfs_icing_thickness(source.drop_vars(["clwc", "ciwc"]))
        self.assertGreater(float(model_lwc["growth_rate_mm_h"].values[0, 0, 0]), 0.0)
        self.assertGreater(float(diagnostic_lwc["growth_rate_mm_h"].values[0, 0, 0]), 0.0)
        self.assertEqual(1, int(model_lwc["liquid_water_source"].values[0, 0, 0]))
        self.assertEqual(2, int(diagnostic_lwc["liquid_water_source"].values[0, 0, 0]))
        self.assertEqual(
            "rho_air*lwc*collision_efficiency*accretion_efficiency*wind_speed/rho_ice",
            model_lwc.attrs["growth_equation"],
        )

    def test_thickness_can_decrease_with_positive_temperature_melt(self) -> None:
        result = calculate_gfs_icing_thickness(fields([-5.0, 3.0, 3.0]))
        thickness = result["icing_thickness"].values[:, 0, 0]
        melt = result["icing_melt_mm"].values[:, 0, 0]
        self.assertGreater(float(thickness[0]), 0.0)
        self.assertLess(float(thickness[1]), float(thickness[0]))
        self.assertLess(float(thickness[2]), float(thickness[1]))
        self.assertGreater(float(melt[1]), 0.0)

    def test_gridded_initial_state_is_carried_into_growth_and_melt(self) -> None:
        result = calculate_gfs_icing_thickness(
            fields([3.0]),
            initial_thickness_mm=np.asarray([[5.0]], dtype=np.float32),
        )
        self.assertGreater(float(result["icing_thickness"].values[0, 0, 0]), 0.0)
        self.assertLess(float(result["icing_thickness"].values[0, 0, 0]), 5.0)
        self.assertAlmostEqual(5.0, float(result.attrs["initial_thickness_mm_max"]))


if __name__ == "__main__":
    unittest.main()
