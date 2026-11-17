from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr
from PIL import Image


BACKEND_MODEL_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_MODEL_DIR))

from services.icing_prediction import IcingPredictionService, IcingSettings
from services.icing_prediction.result_writer import write_icing_result


class IcingServiceTests(unittest.TestCase):
    def test_subthreshold_thickness_stays_transparent_and_numeric(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir, result = write_icing_result(
                output_root=root,
                run_name="zero_thickness",
                times=["2025-01-01T00:00:00"],
                latitudes=np.array([43.0]),
                longitudes=np.array([125.0]),
                province_mask=np.array([[True]]),
                ice_type=np.array([[[3]]], dtype=np.int8),
                thickness_mm=np.array([[[0.0049]]]),
                metadata={},
            )
            frame = result["frames"][0]
            self.assertEqual("single_raster_layer", result["display_mode"])
            self.assertEqual(0, frame["active_grid_cells"])
            self.assertEqual([], json.loads((run_dir / frame["grid_url"]).read_text()))
            with Image.open(run_dir / frame["raster_url"]) as image:
                self.assertEqual(0, int(np.asarray(image.convert("RGBA"))[0, 0, 3]))
            with xr.open_dataset(run_dir / result["icing_forecast_url"]) as numeric:
                self.assertAlmostEqual(0.0049, float(numeric["net_ice_thickness_mm"].values[0, 0, 0]), places=6)

    @staticmethod
    def write_input(path: Path, *, periods: int = 24, hourly: bool = True, missing: str | None = None) -> None:
        times = np.datetime64("2025-01-01T00") + np.arange(periods) * np.timedelta64(1 if hourly else 2, "h")
        values = np.ones((periods, 2, 2), dtype=np.float32)
        scales = {"t": 268.0, "d2m": 266.0, "u10": 5.0, "clwc": 0.0001, "ciwc": 0.00002}
        fields = {name: (("time", "lat", "lon"), values * scale) for name, scale in scales.items() if name != missing}
        xr.Dataset(fields, coords={"time": times, "lat": [43.0, 44.0], "lon": [125.0, 126.0]}).to_netcdf(path)

    def service(self, output_root: Path) -> IcingPredictionService:
        boundary = BACKEND_MODEL_DIR / "services" / "icing_prediction" / "assets" / "jilin_boundary.geojson"
        return IcingPredictionService(IcingSettings(output_root, boundary, 0.026, 3600, 1.0))

    def test_rejects_missing_required_variable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "missing.nc"
            self.write_input(path, missing="ciwc")
            with self.assertRaisesRegex(ValueError, "ciwc"):
                self.service(Path(temporary) / "outputs").validate_input(path)

    def test_accepts_variable_duration_but_rejects_short_or_gapped_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            short_path = root / "short.nc"
            self.write_input(short_path, periods=1)
            with self.assertRaisesRegex(ValueError, "至少需要2"):
                self.service(root / "outputs").validate_input(short_path)
            valid = root / "valid.nc"
            for periods in (2, 23, 24, 48):
                self.write_input(valid, periods=periods)
                self.service(root / "outputs").validate_input(valid)
            gapped_path = root / "gapped.nc"
            self.write_input(gapped_path, hourly=False)
            with self.assertRaisesRegex(ValueError, "连续的逐小时"):
                self.service(root / "outputs").validate_input(gapped_path)

    def test_synthetic_input_writes_24_numeric_and_raster_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "input"
            input_dir.mkdir()
            target = input_dir / "synthetic_legacy_icing.nc"
            self.write_input(target)
            service = self.service(root / "outputs")
            run_dir, result = service.run_task(data_dir=input_dir, task_spec={"input_file": target.name}, run_name="run_test")
            self.assertEqual("single_raster_layer", result["display_mode"])
            self.assertEqual(24, len(result["frames"]))
            self.assertTrue((run_dir / "meta.json").is_file())
            for frame in result["frames"]:
                self.assertTrue((run_dir / frame["grid_url"]).is_file())
                with Image.open(run_dir / frame["raster_url"]) as image:
                    self.assertEqual((2, 2), image.size)
            with xr.open_dataset(run_dir / result["icing_forecast_url"]) as numeric:
                self.assertEqual(24, numeric.sizes["valid_time"])
                values = numeric["valid_time"].values.astype("datetime64[s]").astype(np.int64)
                np.testing.assert_array_equal(np.diff(values), np.full(23, 3600))


if __name__ == "__main__":
    unittest.main()
