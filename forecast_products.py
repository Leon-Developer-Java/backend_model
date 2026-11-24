"""Business-owned indexes of published model runs. Assets stay in the run directory."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


NOWCAST = "precipitation_nowcasting"
ICING = "icing_prediction"
TABLES = {NOWCAST: "nowcast_forecast", ICING: "icing_result"}
logger = logging.getLogger(__name__)


def utc_string(value: str | datetime) -> str:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


class ForecastProductIndex:
    def __init__(self, directory: Path, output_root: Path):
        self.directory = directory
        self.output_root = output_root.resolve()

    def _connect(self, table: str):
        connection = sqlite3.connect(self.directory / f"{table}.sqlite3", timeout=10)
        connection.row_factory = sqlite3.Row
        return closing(connection)

    def initialize(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        for table in TABLES.values():
            with self._connect(table) as db, db:
                db.execute(f"""CREATE TABLE IF NOT EXISTS {table} (
                    product_id TEXT PRIMARY KEY NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    model_version TEXT, mode TEXT NOT NULL, issue_time TEXT,
                    time_start TEXT NOT NULL, time_end TEXT NOT NULL,
                    frame_count INTEGER NOT NULL, extent TEXT NOT NULL,
                    region TEXT, input_refs TEXT NOT NULL
                )""")
                db.execute(f"CREATE INDEX IF NOT EXISTS valid_time ON {table}(time_end, time_start)")

    def publish(self, record: dict):
        model = record.get("model_id")
        if record.get("status") != "succeeded" or model not in TABLES:
            return
        # A model run is immutable. Its existing run_id identifies version 1.
        table = TABLES[model]
        task_spec = record.get("task_spec") or {}
        if model == NOWCAST and task_spec.get("run_mode") == "evaluation":
            return
        try:
            with self._connect(table) as db, db:
                run_id = record["run_id"]
                if db.execute(f"SELECT 1 FROM {table} WHERE product_id=?", (run_id,)).fetchone():
                    return
                run_dir = Path(record["result_dir"]).resolve()
                run_dir.relative_to(self.output_root)
                meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
                if meta["model_id"] != model:
                    raise ValueError("result model differs from task model")
                mode = meta.get("run_mode") or task_spec.get("run_mode") or "forecast"
                if model == NOWCAST and mode != "forecast":
                    return
                frames = meta["frames"]
                times = [utc_string(frame["valid_time"]) for frame in frames]
                image_field = "prediction_url" if model == NOWCAST else "raster_url"
                assets = [frame[image_field] for frame in frames]
                assets.extend(frame["grid_url"] for frame in frames if frame.get("grid_url"))
                assets.append(meta["prediction_arrays_url" if model == NOWCAST else "icing_forecast_url"])
                for asset in assets:
                    path = (run_dir / asset).resolve()
                    path.relative_to(run_dir)
                    if not path.is_file():
                        raise FileNotFoundError(path)
                issue = meta.get("forecast_start_time")
                if meta.get("gfs_cycle_utc"):
                    issue = datetime.strptime(meta["gfs_cycle_utc"], "%Y%m%d%H")
                db.execute(f"""INSERT INTO {table}
                    (product_id, model_version, mode, issue_time, time_start, time_end,
                     frame_count, extent, region, input_refs) VALUES (?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(product_id) DO NOTHING""", (
                    run_id, meta.get("model_version"), mode, utc_string(issue) if issue else None,
                    min(times), max(times), len(frames), json.dumps(meta["extent"]),
                    (meta.get("spatial_range") or {}).get("description"),
                    json.dumps(task_spec.get("file_uuids") or record.get("input_files") or []),
                ))
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            # Persisted succeeded tasks are retried at startup without repeating inference.
            logger.exception("Could not index forecast product %s", record.get("run_id"))

    def list_products(self, model: str, start: datetime | None, end: datetime | None) -> list[dict]:
        table = TABLES[model]
        filters = []
        args = []
        if start:
            filters.append("time_end >= ?")
            args.append(utc_string(start))
        if end:
            filters.append("time_start <= ?")
            args.append(utc_string(end))
        where = " WHERE " + " AND ".join(filters) if filters else ""
        with self._connect(table) as db:
            rows = db.execute(f"""SELECT product_id, version, model_version, mode, issue_time,
                time_start, time_end, frame_count, extent, region FROM {table}{where}
                ORDER BY time_end DESC, product_id""", args)
            return [{**row, "extent": json.loads(row["extent"])} for row in rows]
