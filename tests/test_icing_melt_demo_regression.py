from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


BACKEND_MODEL_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_MODEL_DIR))

from services.icing_prediction import IcingPredictionService, IcingSettings


@unittest.skipUnless(os.getenv("RUN_GFS_SAMPLE_TEST") == "1", "set RUN_GFS_SAMPLE_TEST=1 to run the 73-hour melt demo")
class IcingMeltDemoRegressionTests(unittest.TestCase):
    def test_fixed_melt_demo_preserves_range_and_timeline(self) -> None:
        sample_dir = BACKEND_MODEL_DIR / "data" / "icing_samples" / "gfs_jilin_melt_demo_20250224_12z_f001_f073"
        source_files = sorted(sample_dir.glob("*.grib2"))
        self.assertEqual(73, len(source_files))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "input"
            input_dir.mkdir()
            combined = input_dir / "gfs_2025022412_f001-f073.grib2"
            with combined.open("xb") as output:
                for source in source_files:
                    with source.open("rb") as input_file:
                        shutil.copyfileobj(input_file, output, length=1024 * 1024)

            boundary = BACKEND_MODEL_DIR / "services" / "icing_prediction" / "assets" / "jilin_boundary.geojson"
            service = IcingPredictionService(IcingSettings(root / "outputs", boundary, 0.026, 3600, 1.0))
            _, result = service.run_task(
                data_dir=input_dir,
                task_spec={"source": "uploaded_gfs", "input_file": combined.name},
                run_name="melt_demo",
            )

        frames = result["frames"]
        self.assertEqual(72, len(frames))
        timestamps = np.asarray([frame["valid_time"] for frame in frames], dtype="datetime64[s]").astype(np.int64)
        self.assertTrue(np.all(np.diff(timestamps) == 3600))
        self.assertEqual("mm", result["unit"])
        self.assertEqual("passed", result["quality"]["time_continuity"])
        self.assertGreater(max(frame["melting_grid_cells"] for frame in frames), 0)
        self.assertGreaterEqual(result["statistics"]["max_net_ice_thickness_mm"], 0.0)
        self.assertLessEqual(result["statistics"]["max_net_ice_thickness_mm"], 100.0)
        self.assertAlmostEqual(107.6715, result["statistics"]["total_growth_mm"], places=3)
        self.assertAlmostEqual(61.4466, result["statistics"]["total_melt_mm"], places=3)


if __name__ == "__main__":
    unittest.main()
