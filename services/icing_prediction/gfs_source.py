"""Download a small, reproducible GFS input bundle for the icing task."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener, urlopen


GFS_FILTER_URL = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
GFS_CYCLES = (0, 6, 12, 18)


@dataclass(frozen=True)
class GfsDownloadSettings:
    north: float = 47.5
    west: float = 121.0
    south: float = 40.0
    east: float = 132.0
    forecast_hours: int = 24
    publish_delay_minutes: int = 240
    timeout_seconds: int = 120
    download_attempts: int = 3
    download_retry_seconds: int = 30
    scheduler_enabled: bool = True
    scheduler_interval_hours: int = 6
    scheduler_minute_local: int = 30
    initialization_backfill_hours: int = 72
    input_retention_days: int = 14
    result_retention_days: int = 30

    @classmethod
    def from_env(cls) -> "GfsDownloadSettings":
        return cls(
            north=float(os.getenv("GFS_ICE_NORTH", "47.5")),
            west=float(os.getenv("GFS_ICE_WEST", "121.0")),
            south=float(os.getenv("GFS_ICE_SOUTH", "40.0")),
            east=float(os.getenv("GFS_ICE_EAST", "132.0")),
            forecast_hours=int(os.getenv("GFS_FORECAST_HOURS", "24")),
            publish_delay_minutes=int(os.getenv("GFS_PUBLISH_DELAY_MINUTES", "240")),
            timeout_seconds=int(os.getenv("GFS_DOWNLOAD_TIMEOUT_SECONDS", "120")),
            download_attempts=int(os.getenv("GFS_DOWNLOAD_ATTEMPTS", "3")),
            download_retry_seconds=int(os.getenv("GFS_DOWNLOAD_RETRY_SECONDS", "30")),
            scheduler_enabled=os.getenv(
                "GFS_SCHEDULE_ENABLED",
                os.getenv("GFS_NIGHTLY_SCHEDULE_ENABLED", "true"),
            ).lower() in {"1", "true", "yes", "on"},
            scheduler_interval_hours=int(os.getenv("GFS_SCHEDULE_INTERVAL_HOURS", "6")),
            scheduler_minute_local=int(
                os.getenv("GFS_SCHEDULE_MINUTE_LOCAL", os.getenv("GFS_NIGHTLY_MINUTE_LOCAL", "30"))
            ),
            initialization_backfill_hours=int(os.getenv("ICING_STATE_BACKFILL_HOURS", "72")),
            input_retention_days=int(os.getenv("ICING_INPUT_RETENTION_DAYS", "14")),
            result_retention_days=int(os.getenv("ICING_RESULT_RETENTION_DAYS", "30")),
        )

    def validate(self) -> None:
        if not (-90 <= self.south < self.north <= 90 and -180 <= self.west < self.east <= 360):
            raise ValueError("GFS 下载区域配置无效。")
        if not 1 <= self.forecast_hours <= 240:
            raise ValueError("GFS_FORECAST_HOURS 必须在 1 到 240 之间。")
        if self.publish_delay_minutes < 0 or self.timeout_seconds <= 0:
            raise ValueError("GFS 下载时间参数必须为正值。")
        if self.download_attempts < 1 or self.download_retry_seconds < 0:
            raise ValueError("GFS 下载重试参数无效。")
        if self.scheduler_interval_hours not in {6, 12, 24}:
            raise ValueError("GFS_SCHEDULE_INTERVAL_HOURS 只能为 6、12 或 24 小时。")
        if not 0 <= self.scheduler_minute_local <= 59:
            raise ValueError("GFS 自动调度分钟无效。")
        if self.initialization_backfill_hours < 0 or self.initialization_backfill_hours % self.scheduler_interval_hours != 0:
            raise ValueError("ICING_STATE_BACKFILL_HOURS 必须是非负且可被调度间隔整除的小时数。")
        if self.input_retention_days < 1 or self.result_retention_days < self.input_retention_days:
            raise ValueError("覆冰数据保留天数无效。")

    @property
    def schedule_hours_local(self) -> tuple[int, ...]:
        return tuple(range(0, 24, self.scheduler_interval_hours))


def latest_ready_cycle(now: datetime | None = None, *, publish_delay_minutes: int = 240) -> str:
    """Return the most recent 00/06/12/18 UTC cycle expected to be published."""
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc) - timedelta(minutes=publish_delay_minutes)
    cycle_hour = max(hour for hour in GFS_CYCLES if hour <= current.hour)
    cycle = current.replace(hour=cycle_hour, minute=0, second=0, microsecond=0)
    return cycle.strftime("%Y%m%d%H")


def normalize_cycle(cycle: str | None, settings: GfsDownloadSettings) -> str:
    if not cycle:
        return latest_ready_cycle(publish_delay_minutes=settings.publish_delay_minutes)
    try:
        parsed = datetime.strptime(cycle, "%Y%m%d%H").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise ValueError("GFS 时次必须是 YYYYMMDDHH（UTC）。") from exc
    if parsed.hour not in GFS_CYCLES:
        raise ValueError("GFS 时次必须是 00、06、12 或 18 UTC。")
    if parsed > datetime.now(timezone.utc) + timedelta(hours=1):
        raise ValueError("不能请求未来尚未生成的 GFS 时次。")
    return parsed.strftime("%Y%m%d%H")


def _filter_url(cycle: str, forecast_hour: int, settings: GfsDownloadSettings) -> str:
    date, hour = cycle[:8], cycle[8:]
    params: dict[str, str] = {
        "file": f"gfs.t{hour}z.pgrb2.0p25.f{forecast_hour:03d}",
        "lev_2_m_above_ground": "on",
        "lev_10_m_above_ground": "on",
        "lev_surface": "on",
        "lev_1000_mb": "on",
        "lev_975_mb": "on",
        "lev_950_mb": "on",
        "lev_925_mb": "on",
        "lev_900_mb": "on",
        "lev_850_mb": "on",
        "var_TMP": "on",
        "var_DPT": "on",
        "var_UGRD": "on",
        "var_VGRD": "on",
        "var_APCP": "on",
        "var_CLWMR": "on",
        "var_ICMR": "on",
        "subregion": "",
        "leftlon": f"{settings.west:g}",
        "rightlon": f"{settings.east:g}",
        "toplat": f"{settings.north:g}",
        "bottomlat": f"{settings.south:g}",
        "dir": f"/gfs.{date}/{hour}/atmos",
    }
    return f"{GFS_FILTER_URL}?{urlencode(params)}"


def _network_error_text(error: Exception) -> str:
    return str(getattr(error, "reason", error))


def _download_hour_payload(request: Request, settings: GfsDownloadSettings) -> bytes:
    try:
        with urlopen(request, timeout=settings.timeout_seconds) as response:
            return response.read()
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as proxy_error:
        # Some desktop deployments inherit a stale proxy variable.
        # Try a direct connection before declaring the public source unavailable.
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=settings.timeout_seconds) as response:
                return response.read()
        except HTTPError as exc:
            raise RuntimeError(f"代理连接 {_network_error_text(proxy_error)}；直连 HTTP {exc.code}") from exc
        except (URLError, TimeoutError, OSError) as direct_error:
            raise RuntimeError(
                f"代理连接 {_network_error_text(proxy_error)}；直连 {_network_error_text(direct_error)}"
            ) from direct_error


def _download_hour_with_retry(
    *,
    cycle: str,
    forecast_hour: int,
    request: Request,
    settings: GfsDownloadSettings,
) -> tuple[bytes, int]:
    last_error: Exception | None = None
    for attempt in range(1, settings.download_attempts + 1):
        try:
            payload = _download_hour_payload(request, settings)
            if len(payload) < 16 or not payload.startswith(b"GRIB"):
                raise RuntimeError("未返回有效 GRIB2 数据")
            return payload, attempt
        except RuntimeError as exc:
            last_error = exc
            if attempt < settings.download_attempts:
                time.sleep(settings.download_retry_seconds * attempt)
    raise RuntimeError(
        f"GFS {cycle} 第{forecast_hour:03d}小时下载失败，已重试{settings.download_attempts}次：{last_error}。"
    ) from last_error


def download_gfs_forecast(
    cycle: str,
    target: Path,
    settings: GfsDownloadSettings,
    *,
    on_hour_downloaded: Callable[[int, int], None] | None = None,
) -> Path:
    """Download hourly forecast files and atomically assemble one GRIB2 input."""
    settings.validate()
    cycle = normalize_cycle(cycle, settings)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    temporary.unlink(missing_ok=True)
    try:
        with temporary.open("xb") as output:
            for forecast_hour in range(1, settings.forecast_hours + 1):
                request = Request(_filter_url(cycle, forecast_hour, settings), headers={"User-Agent": "weather-agent-icing/1.0"})
                payload, attempt = _download_hour_with_retry(
                    cycle=cycle,
                    forecast_hour=forecast_hour,
                    request=request,
                    settings=settings,
                )
                output.write(payload)
                if on_hour_downloaded is not None:
                    on_hour_downloaded(forecast_hour, attempt)
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target
