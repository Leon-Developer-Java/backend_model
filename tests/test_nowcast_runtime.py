from __future__ import annotations

import sys
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


BACKEND_MODEL_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_MODEL_DIR))

from model_runtime.nowcast_runtime import (
    FrameRecord,
    select_fixed_sequence,
)
from services.precipitation_nowcasting.result_writer import (
    build_business_summaries,
    radar_rgba,
    write_forecast_result,
)


class FixedSequenceTests(unittest.TestCase):
    def make_records(self, *, gap_index: int | None = None) -> list[FrameRecord]:
        start = datetime(2025, 6, 1, 13, 12)
        records: list[FrameRecord] = []
        for index in range(25):
            offset = index * 6 + (6 if gap_index is not None and index >= gap_index else 0)
            stamp = start + timedelta(minutes=offset)
            records.append(
                FrameRecord(
                    path=Path(f"Z_RADR_I_BJSCN_{stamp:%Y%m%d%H%M%S}_O_DOR_MOC_CAP_FMT.nc"),
                    timestamp=stamp,
                )
            )
        return records

    def test_selects_exact_25_frame_window(self) -> None:
        selected = select_fixed_sequence(
            self.make_records(),
            start_timestamp="20250601131200",
            total_frames=25,
            expected_step_seconds=360,
        )
        self.assertEqual(25, len(selected))
        self.assertEqual("20250601131200", selected[0].stamp)
        self.assertEqual("20250601153600", selected[-1].stamp)

    def test_selects_exact_5_frame_forecast_input(self) -> None:
        selected = select_fixed_sequence(
            self.make_records(),
            start_timestamp="20250601131200",
            total_frames=5,
            expected_step_seconds=360,
        )
        self.assertEqual(5, len(selected))
        self.assertEqual("20250601133600", selected[-1].stamp)

    def test_rejects_time_gap(self) -> None:
        with self.assertRaisesRegex(ValueError, "not continuous"):
            select_fixed_sequence(
                self.make_records(gap_index=10),
                start_timestamp="20250601131200",
                total_frames=25,
                expected_step_seconds=360,
            )

    def test_rejects_missing_start(self) -> None:
        with self.assertRaisesRegex(ValueError, "No radar frame starts"):
            select_fixed_sequence(
                self.make_records(),
                start_timestamp="20250602000000",
                total_frames=25,
                expected_step_seconds=360,
            )


class RadarPreprocessingTests(unittest.TestCase):
    def test_render_hides_weak_echo_and_invalid_cells(self) -> None:
        values = np.array([[0.1, 4.99, 5.0, 20.0]], dtype=np.float32)
        valid_mask = np.array([[True, True, True, False]])

        rgba = radar_rgba(values, valid_mask)

        np.testing.assert_array_equal(rgba[..., 3], [[0, 0, 235, 0]])

    def test_business_summary_describes_coverage_and_trend(self) -> None:
        reference = np.zeros((4, 4), dtype=np.float32)
        prediction = np.stack(
            [
                np.full((4, 4), 20.0, dtype=np.float32),
                np.full((4, 4), 45.0, dtype=np.float32),
            ]
        )

        summaries = build_business_summaries(prediction, reference_dbz=reference)

        self.assertEqual(2, len(summaries))
        self.assertEqual("up", summaries[0]["items"][1]["trend"])
        self.assertEqual("%", summaries[0]["items"][1]["unit"])
        self.assertEqual(100.0, summaries[0]["items"][1]["numeric_value"])
        self.assertEqual("high", summaries[1]["severity"])
        self.assertIn("较强回波", summaries[1]["headline"])
        self.assertEqual(45.0, summaries[1]["statistics"]["maximum_dbz"])
        self.assertEqual(100.0, summaries[1]["statistics"]["coverage_percent"])

    def test_forecast_result_contains_no_truth_assets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            input_dbz = np.zeros((5, 4, 4), dtype=np.float32)
            prediction_dbz = np.full((2, 4, 4), 20.0, dtype=np.float32)
            metadata = {
                "run_mode": "forecast",
                "input_times": [f"2025-06-01 13:{12 + index * 6:02d}:00" for index in range(5)],
                "expected_step_seconds": 360,
            }

            run_dir, result = write_forecast_result(
                output_root=output_root,
                run_name="forecast_test",
                metadata=metadata,
                input_dbz=input_dbz,
                prediction_dbz=prediction_dbz,
                valid_times=["2025-06-01 13:42:00", "2025-06-01 13:48:00"],
            )

            self.assertEqual("forecast", result["run_mode"])
            self.assertNotIn("truth_arrays_url", result)
            self.assertNotIn("truth_url", result["frames"][0])
            self.assertIn("summary", result["frames"][0])
            self.assertIn("statistics", result["frames"][0]["summary"])
            self.assertEqual(3, len(result["chart_series"]))
            self.assertEqual("回波覆盖率", result["chart_series"][0]["label"])
            self.assertEqual("prediction", result["presentation"]["map_layers"][0]["key"])
            stored = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(2, len(stored["frames"]))


if __name__ == "__main__":
    unittest.main()
