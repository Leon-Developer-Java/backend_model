"""光伏站 ERA5 辐照、气温及风速。复用随包资料，缺失时按月请求 CDS。"""

from __future__ import annotations

import calendar
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .stations import ASSETS, state_root

# 请求的 ERA5 单层变量
_VARIABLES = [
    "2m_temperature",
    "surface_solar_radiation_downwards",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]

# 单点请求的经纬度框半径（度），覆盖最近的 0.25° 格点
_AREA_PAD = 0.4

_HOURS = [f"{h:02d}:00" for h in range(24)]

_UNITS = {"GHI": "W/m2", "T2M": "°C", "WS": "m/s"}


def _era5_client():
    import cdsapi

    return cdsapi.Client()


def _month_keys(start: datetime, end: datetime):
    """生成 [start, end] 闭区间覆盖到的 (year, month) 列表。"""
    keys = []
    y, m = start.year, start.month
    ey, em = end.year, end.month
    while (y, m) <= (ey, em):
        keys.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return keys


def _clip_month(start: datetime, end: datetime, year: int, month: int):
    """把 [start, end] 裁剪到该自然月内，返回同月内的 [lo, hi]。"""
    _, ndays = calendar.monthrange(year, month)
    month_start = datetime(year, month, 1)
    month_end = datetime(year, month, ndays, 23, 59, 59)
    return max(start, month_start), min(end, month_end)


def _build_request(lon: float, lat: float, year: int, month: int, days) -> dict:
    return {
        "product_type": ["reanalysis"],
        "variable": _VARIABLES,
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": [str(d) for d in days],
        "time": _HOURS,
        # area 顺序 [北, 西, 南, 东]
        "area": [lat + _AREA_PAD, lon - _AREA_PAD, lat - _AREA_PAD, lon + _AREA_PAD],
        "data_format": "netcdf",
        "download_format": "zip",
    }


def _fetch_range(station_id: str, lon: float, lat: float, start: datetime, end: datetime):
    date_key = f"{start:%Y%m%d}_{end:%Y%m%d}"
    writable = state_root() / "era5" / station_id
    for base in (ASSETS / "era5" / station_id, writable):
        for folder in sorted(base.glob("????????_????????")):
            if folder.name[:8] <= date_key[:8] and folder.name[9:] >= date_key[9:]:
                instant, accum = folder / "instant.nc", folder / "accum.nc"
                if instant.is_file() and accum.is_file():
                    return instant, accum

    writable.mkdir(parents=True, exist_ok=True)
    target = writable / date_key
    days = range(start.day, end.day + 1)
    with tempfile.TemporaryDirectory(dir=writable) as tmp:
        archive = Path(tmp) / "era5.zip"
        _era5_client().retrieve(
            "reanalysis-era5-single-levels",
            _build_request(lon, lat, start.year, start.month, days),
            str(archive),
        )
        batch = Path(tmp) / "result"
        batch.mkdir()
        with zipfile.ZipFile(archive) as z:
            for kind in ("instant", "accum"):
                entry = next((n for n in z.namelist() if kind in n and n.endswith(".nc")), None)
                if not entry:
                    raise ValueError(f"ERA5 压缩包缺少 {kind} 数据。")
                with z.open(entry) as src, (batch / f"{kind}.nc").open("wb") as out:
                    shutil.copyfileobj(src, out)
        _build_result([batch / "instant.nc"], [batch / "accum.nc"], lon, lat, start, end)
        try:
            batch.rename(target)
        except OSError:
            if not all((target / name).is_file() for name in ("instant.nc", "accum.nc")):
                raise
    return target / "instant.nc", target / "accum.nc"


def _read_series(files, var: str, lon: float, lat: float, transform=None):
    parts = []
    for source in files:
        with xr.open_dataset(source) as ds:
            data = ds[var].sel(longitude=lon, latitude=lat, method="nearest")
            if "expver" in data.dims:
                data = data.isel(expver=0)
            values = np.asarray(data.values, dtype=float)
            if transform is not None:
                values = transform(values)
            parts.append(pd.Series(values, index=pd.to_datetime(ds["valid_time"].values)))
    return pd.concat(parts).sort_index()


def _build_result(inst_files, accum_files, lon: float, lat: float, start: datetime, end: datetime) -> dict:
    ghi = _read_series(accum_files, "ssrd", lon, lat, transform=lambda x: x / 3600.0)  # J/m2 -> W/m2
    t2m = _read_series(inst_files, "t2m", lon, lat, transform=lambda x: x - 273.15)  # K -> °C
    u10 = _read_series(inst_files, "u10", lon, lat)
    v10 = _read_series(inst_files, "v10", lon, lat)
    ws = np.sqrt(u10**2 + v10**2)
    with xr.open_dataset(inst_files[0]) as ds:
        nearest = ds.sel(longitude=lon, latitude=lat, method="nearest")
        lon_g = float(nearest.longitude.item())
        lat_g = float(nearest.latitude.item())

    df = pd.DataFrame({"GHI": ghi, "T2M": t2m, "WS": ws}).loc[start:end]
    if not df.index.equals(pd.date_range(start, end, freq="h")) or not np.isfinite(df.values).all():
        raise ValueError("站点 ERA5 数据缺少所选时段的完整逐小时要素。")
    daily = df.resample("1D").mean()

    def _num(v):
        v = float(v)
        return round(v, 2) if v == v else None  # NaN -> None，保证 JSON 合法

    return {
        "source": "ERA5 (reanalysis-era5-single-levels)",
        "grid": {"lon": lon_g, "lat": lat_g},
        "time_range": {"start": start.isoformat(), "end": end.isoformat()},
        "n_hours": int(len(df)),
        "variables": {
            name: {
                "unit": _UNITS[name],
                "min": _num(df[name].min()),
                "max": _num(df[name].max()),
                "mean": _num(df[name].mean()),
            }
            for name in ("GHI", "T2M", "WS")
        },
        "daily": {
            "times": [d.strftime("%Y-%m-%d") for d in daily.index],
            "GHI_mean": [_num(v) for v in daily["GHI"].values],
            "T2M_mean": [_num(v) for v in daily["T2M"].values],
            "WS_mean": [_num(v) for v in daily["WS"].values],
        },
    }


def query_station(station_id: str, lon: float, lat: float, start: datetime, end: datetime) -> dict:
    """按「月内日期段」分批拉取 + 提取 + 聚合，返回可 JSON 化的字典。"""
    inst_files, accum_files = [], []
    for y, m in _month_keys(start, end):
        lo, hi = _clip_month(start, end, y, m)
        i, a = _fetch_range(station_id, lon, lat, lo, hi)
        inst_files.append(i)
        accum_files.append(a)
    result = _build_result(inst_files, accum_files, lon, lat, start, end)
    result["station_id"] = station_id
    return result
