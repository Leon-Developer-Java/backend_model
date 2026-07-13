from __future__ import annotations

import sys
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
from services.precipitation_nowcasting.result_writer import radar_rgba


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


if __name__ == "__main__":
    unittest.main()
