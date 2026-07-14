from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr


BACKEND_MODEL_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_MODEL_DIR))

from services.icing_prediction import IcingPredictionService, IcingSettings
from services.icing_prediction.result_writer import write_icing_result


class IcingServiceTests(unittest.TestCase):
    def test_small_cumulative_thickness_is_not_written_as_a_point(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, result = write_icing_result(
                output_root=root,
                run_name="zero_thickness",
                times=["2025-01-01T00:00:00"],
                latitudes=np.array([43.0]),
                longitudes=np.array([125.0]),
                province_mask=np.array([[True]]),
                ice_type=np.array([[[3]]], dtype=np.int8),
                cumulative_mm=np.array([[[0.0049]]]),
                metadata={},
            )
            points = json.loads((root / "zero_thickness" / result["frames"][0]["points_url"]).read_text(encoding="utf-8"))
            self.assertEqual([], points)

    @staticmethod
    def write_input(path: Path, *, periods: int = 24, hourly: bool = True, missing: str | None = None) -> None:
        times = np.datetime64("2025-01-01T00") + np.arange(periods) * np.timedelta64(1 if hourly else 2, "h")
        values = np.ones((periods, 2, 2), dtype=np.float32)
        fields = {name: (("time", "lat", "lon"), values) for name in ("t", "d2m", "u10", "clwc", "ciwc") if name != missing}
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

    def test_rejects_non_24_hour_or_non_hourly_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            short_path = root / "short.nc"
            self.write_input(short_path, periods=23)
            with self.assertRaisesRegex(ValueError, "24"):
                self.service(root / "outputs").validate_input(short_path)
            gapped_path = root / "gapped.nc"
            self.write_input(gapped_path, hourly=False)
            with self.assertRaisesRegex(ValueError, "连续的逐小时"):
                self.service(root / "outputs").validate_input(gapped_path)

    def test_sample_writes_24_point_frames(self) -> None:
        sample = BACKEND_MODEL_DIR / "data" / "icing_samples" / "era5_icing_jilin_20250101_1000hpa.nc"
        self.assertTrue(sample.is_file(), "Run the ERA5 sample download script before this integration test.")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "input"
            input_dir.mkdir()
            target = input_dir / sample.name
            target.write_bytes(sample.read_bytes())
            service = self.service(root / "outputs")
            run_dir, result = service.run_task(data_dir=input_dir, task_spec={"input_file": target.name}, run_name="run_test")
            self.assertEqual("single_point_markers", result["display_mode"])
            self.assertEqual(24, len(result["frames"]))
            self.assertTrue((run_dir / "meta.json").is_file())
            first_points = json.loads((run_dir / result["frames"][0]["points_url"]).read_text(encoding="utf-8"))
            self.assertIsInstance(first_points, list)


if __name__ == "__main__":
    unittest.main()
