"""Download a continuous GFS forecast window from the NOAA public archive.

Each output GRIB2 contains only the five surface fields used by the icing
model.  Upload every ``.grib2`` in the created directory together; the first
forecast hour is the meteorological boundary and the remaining files are the
playback window.

Example:
    python tools/download_gfs_archive_window.py --cycle 2025030100 --end-hour 72
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import requests


ARCHIVE_ROOT = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GOOGLE_ARCHIVE_ROOT = "https://storage.googleapis.com/global-forecast-system"
MESSAGE_PATTERNS = {
    "t2m": ":TMP:2 m above ground:",
    "d2m": ":DPT:2 m above ground:",
    "u10": ":UGRD:10 m above ground:",
    "v10": ":VGRD:10 m above ground:",
    "tp": ":APCP:surface:",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", required=True, help="GFS cycle in YYYYMMDDHH format.")
    parser.add_argument("--start-hour", type=int, default=1, help="First forecast hour; defaults to 1.")
    parser.add_argument("--end-hour", type=int, default=72, help="Last forecast hour; defaults to 72.")
    parser.add_argument("--output-dir", type=Path, help="Directory receiving individual GRIB2 files.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel forecast-hour downloads; defaults to 4.")
    parser.add_argument("--mirror", choices=("aws", "google"), default="aws", help="Historical archive mirror; defaults to aws.")
    return parser.parse_args()


def archive_url(cycle: datetime, forecast_hour: int, archive_root: str = ARCHIVE_ROOT) -> str:
    return (
        f"{archive_root}/gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/"
        f"gfs.t{cycle:%H}z.pgrb2.0p25.f{forecast_hour:03d}"
    )


def index_records(text: str) -> list[tuple[int, str]]:
    records: list[tuple[int, str]] = []
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3:
            records.append((int(parts[1]), line))
    if not records:
        raise RuntimeError("NOAA GFS 索引为空或格式无法识别。")
    return records


def request_with_retry(session: requests.Session, url: str, **kwargs: object) -> requests.Response:
    last_error: requests.RequestException | None = None
    for attempt in range(3):
        try:
            response = session.get(url, **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(attempt + 1)
    raise RuntimeError(f"GFS 下载失败：{url}") from last_error


def download_hour(cycle: datetime, forecast_hour: int, output: Path, archive_root: str = ARCHIVE_ROOT) -> Path:
    """Download one compact, upload-ready GRIB2 atomically."""
    url = archive_url(cycle, forecast_hour, archive_root)
    with requests.Session() as session:
        response = request_with_retry(session, f"{url}.idx", timeout=45)
        records = index_records(response.text)
        payload = bytearray()
        for variable, pattern in MESSAGE_PATTERNS.items():
            position = next((index for index, (_, line) in enumerate(records) if pattern in line), None)
            if position is None:
                raise RuntimeError(f"GFS f{forecast_hour:03d} 缺少 {variable} 消息。")
            start = records[position][0]
            end = records[position + 1][0] - 1 if position + 1 < len(records) else ""
            field = request_with_retry(session, url, headers={"Range": f"bytes={start}-{end}"}, timeout=90)
            if not field.content.startswith(b"GRIB"):
                raise RuntimeError(f"GFS f{forecast_hour:03d} 的 {variable} 消息不是有效 GRIB2 数据。")
            payload.extend(field.content)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        temporary.write(payload)
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, output)
    return output


def main() -> None:
    args = parse_args()
    try:
        cycle = datetime.strptime(args.cycle, "%Y%m%d%H")
    except ValueError as exc:
        raise SystemExit(f"--cycle 必须是 YYYYMMDDHH：{args.cycle!r}") from exc
    if args.start_hour < 0 or args.end_hour <= args.start_hour:
        raise SystemExit("预报时次必须至少包含两个连续小时，且 end-hour 大于 start-hour。")
    if args.workers < 1:
        raise SystemExit("--workers 必须大于 0。")

    default_name = f"gfs_jilin_{cycle:%Y%m%d_%Hz}_f{args.start_hour:03d}_f{args.end_hour:03d}"
    output_dir = (args.output_dir or Path("data/icing_samples") / default_name).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_root = GOOGLE_ARCHIVE_ROOT if args.mirror == "google" else ARCHIVE_ROOT
    hours = list(range(args.start_hour, args.end_hour + 1))
    pending = [
        hour
        for hour in hours
        if not (output_dir / f"gfs.t{cycle:%H}z.pgrb2.0p25.f{hour:03d}.grib2").is_file()
    ]

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                download_hour,
                cycle,
                hour,
                output_dir / f"gfs.t{cycle:%H}z.pgrb2.0p25.f{hour:03d}.grib2",
                archive_root,
            ): hour
            for hour in pending
        }
        for future in as_completed(futures):
            hour = futures[future]
            future.result()
            print(f"Downloaded f{hour:03d}", flush=True)

    manifest = {
        "source": f"NOAA GFS historical 0.25 degree archive ({args.mirror} mirror)",
        "cycle_utc": cycle.strftime("%Y%m%d%H"),
        "forecast_hours": hours,
        "fields": ["TMP 2 m", "DPT 2 m", "UGRD 10 m", "VGRD 10 m", "APCP surface"],
        "note": "Upload all .grib2 files together; the first forecast hour is the initial meteorological boundary.",
        "files": [f"gfs.t{cycle:%H}z.pgrb2.0p25.f{hour:03d}.grib2" for hour in hours],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {output_dir}", flush=True)


if __name__ == "__main__":
    main()
