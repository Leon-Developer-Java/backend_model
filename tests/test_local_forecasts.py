"""Opt-in inference on existing local weather data.

From backend_model, set RUN_LOCAL_FORECAST_TESTS=1 and run
python -m unittest -v tests.test_local_forecasts.
NOWCAST_TEST_RADAR_DIR / NOWCAST_TEST_START and ICING_TEST_GFS_FILE override
the reference samples. FORECAST_TEST_OUTPUT_DIR optionally retains real results.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from uuid import uuid4

import numpy as np
import xarray as xr

from model_runtime.nowcast_runtime import list_records
from services.icing_prediction import IcingPredictionService, IcingSettings
from services.precipitation_nowcasting import NowcastService, NowcastSettings


SERVICE = Path(__file__).resolve().parents[1]
WORKSPACE = SERVICE.parent
GFS_SAMPLE = "gfs_2026110418_f001-f024.grib2"


def stage_catalog_radar(destination: Path, start: str) -> None:
    """Restore the five original timestamped filenames expected by MotiPre."""
    raw_root = Path(os.getenv("RAW_STORAGE_ROOT", WORKSPACE / "storage/raw"))
    catalog = WORKSPACE / "DB/weather.db"
    first = datetime.strptime(start, "%Y%m%d%H%M%S")
    with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True)) as db:
        for i in range(5):
            stamp = first + timedelta(minutes=6 * i)
            name = f"Z_RADR_I_NORCN_{stamp:%Y%m%d%H%M%S}_O_DOR_MOC_CAP_FMT.nc"
            records = db.execute(
                "SELECT source_path FROM public_info WHERE original_file_name=? "
                "AND lower(data_type)='radar' AND is_deleted=0 ORDER BY id DESC", (name,),
            )
            for (source_path,) in records:
                source = raw_root / source_path
                if source.is_file():
                    shutil.copyfile(source, destination / name)
                    break
            else:
                raise FileNotFoundError(f"Missing catalog frame {name}; set NOWCAST_TEST_RADAR_DIR")


@unittest.skipUnless(os.getenv("RUN_LOCAL_FORECAST_TESTS") == "1", "requires local model inputs")
class LocalForecastTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        self.output = Path(os.getenv("FORECAST_TEST_OUTPUT_DIR", self.work / "outputs")).resolve()

    def test_nowcast_real_radar(self) -> None:
        settings = replace(NowcastSettings.from_env(), output_root=self.output)
        radar_override = os.getenv("NOWCAST_TEST_RADAR_DIR")
        if radar_override:
            radar_dir = Path(radar_override)
            start = os.getenv("NOWCAST_TEST_START") or list_records(radar_dir)[0].stamp
        else:
            start = os.getenv("NOWCAST_TEST_START", "20250609091200")
            radar_dir = self.work / "radar"
            radar_dir.mkdir()
            stage_catalog_radar(radar_dir, start)

        if settings.checkpoint.is_file():
            manifest = SERVICE / "services/precipitation_nowcasting/manifest.json"
            expected_hash = json.loads(manifest.read_text("utf-8"))["checkpoint_sha256"]
            digest = hashlib.sha256()
            with settings.checkpoint.open("rb") as checkpoint:
                for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
                    digest.update(chunk)
            self.assertEqual(digest.hexdigest(), expected_hash, "Wrong MotiPre checkpoint")
        directory, meta = NowcastService(settings).run_task(
            data_dir=radar_dir,
            task_spec={"run_mode": "forecast", "start_timestamp": start},
            run_name=f"nowcast_{uuid4().hex}",
        )
        first = datetime.strptime(start, "%Y%m%d%H%M%S")
        expected = [first + timedelta(minutes=6 * (5 + i)) for i in range(20)]
        self.assertEqual([datetime.fromisoformat(f["valid_time"]) for f in meta["frames"]], expected)
        self.assertEqual(meta["unit"], "dBZ")
        with np.load(directory / meta["prediction_arrays_url"], allow_pickle=False) as arrays:
            field = arrays["prediction_dbz"]
            self.assertEqual(field.shape, (20, settings.img_size, settings.img_size))
            self.assertTrue(np.isfinite(field).all())
        self.assertTrue(all((directory / frame["prediction_url"]).is_file() for frame in meta["frames"]))

    def test_icing_real_gfs(self) -> None:
        override = os.getenv("ICING_TEST_GFS_FILE")
        task_root = Path(os.getenv("MODEL_TASK_DATA_DIR", SERVICE / "data/model_runs"))
        source = Path(override) if override else next(task_root.glob(f"*/inputs/{GFS_SAMPLE}"), None)
        if source is None or not source.is_file():
            self.fail(f"Missing {GFS_SAMPLE}; set ICING_TEST_GFS_FILE to a local hourly GFS file")
        # The uploaded-GFS workflow creates a prepared NetCDF beside its input.
        local = self.work / source.name
        shutil.copyfile(source, local)
        settings = replace(IcingSettings.from_env(), output_root=self.output, state_root=self.work / "state")
        directory, meta = IcingPredictionService(settings).run_task(
            data_dir=self.work,
            task_spec={"source": "uploaded_gfs", "input_file": local.name},
            run_name=f"icing_{uuid4().hex}",
        )
        frames = meta["frames"]
        initial = np.datetime64(meta["initial_valid_time"], "s")
        expected = initial + np.arange(1, meta["input_time_steps"]) * np.timedelta64(1, "h")
        times = np.array([frame["valid_time"] for frame in frames], dtype="datetime64[s]")
        np.testing.assert_array_equal(times, expected)
        self.assertGreater(len(frames), 0)
        if source.name == GFS_SAMPLE:
            self.assertEqual(len(frames), 23)
            self.assertEqual(str(times[0]), "2026-11-04T20:00:00")
            self.assertEqual(str(times[-1]), "2026-11-05T18:00:00")
        with xr.open_dataset(directory / meta["icing_forecast_url"]) as ds:
            field = ds["net_ice_thickness_mm"]
            self.assertEqual(field.attrs["units"], "mm")
            np.testing.assert_array_equal(field.valid_time.values.astype("datetime64[s]"), times)
            inside = field.transpose("valid_time", "latitude", "longitude").values[:, ds.province_mask.values.astype(bool)]
            self.assertGreater(inside.size, 0)
            self.assertTrue(np.isfinite(inside).all())
            self.assertGreaterEqual(inside.min(), 0.0)
            self.assertLessEqual(inside.max(), settings.max_thickness_mm + 1e-4)
        for frame in frames:
            self.assertTrue((directory / frame["raster_url"]).is_file())
            self.assertTrue((directory / frame["grid_url"]).is_file())
