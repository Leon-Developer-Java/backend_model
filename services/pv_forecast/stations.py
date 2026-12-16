"""PV-Agent station aliases, measured hourly series and local model storage."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import pandas as pd


BACKEND_DIR = Path(__file__).resolve().parents[2]
ASSETS = BACKEND_DIR / "model_packages" / "pv_forecast"
LOCAL_TIME = timezone(timedelta(hours=8))
DAYLIGHT_START = 9
DAYLIGHT_END = 18
STATIONS = (
    "GZ.JiangXPDC", "GZ.LongCWNDC", "GZ.NiuBZDC", "GZ.XiangBLDC",
    "GZ.XianSWDC", "GZ.YangSDC", "GZ.YiNDC", "GZ.YuLDC", "GZ.ZhongLZDC",
)
ALIASES = {station: f"{number}号" for number, station in enumerate(STATIONS, 1)}


def resolve_station(value: str) -> str:
    value = str(value).strip()
    for station, alias in ALIASES.items():
        if value in (station, alias, alias[:-1], alias + "站"):
            return station
    raise ValueError("请选择 1 至 9 号光伏电站。")


def state_root() -> Path:
    return Path(os.getenv("PV_STATE_ROOT", BACKEND_DIR / "data" / "pv_forecast"))


def private_model(user_id: str, station: str) -> Path:
    if not user_id:
        raise ValueError("训练与预测需要用户身份。")
    owner = sha256(user_id.encode("utf-8")).hexdigest()
    return state_root() / "models" / owner / f"{station}.pt"


def model_path(user_id: str, station: str) -> Path:
    path = private_model(user_id, station)
    return path if path.is_file() else ASSETS / "checkpoints" / f"{station}.pt"


def read_station(station: str) -> tuple[pd.Series, float, float]:
    """Read one station's supplied CSV with the original seed script's deduplication."""
    root = Path(os.getenv("PV_STATION_ROOT", ASSETS / "stations"))
    frame = pd.read_csv(root / f"{station}.csv", encoding="utf-8-sig")
    if frame.empty or not frame["光伏电站名称"].eq(station).all():
        raise ValueError("功率文件缺数据或站号与文件名不一致。")
    if frame[["升压站经度", "升压站纬度"]].drop_duplicates().shape[0] != 1:
        raise ValueError("站点位置不唯一，无法定位。")
    lon, lat = float(frame["升压站经度"].iloc[0]), float(frame["升压站纬度"].iloc[0])
    times = pd.to_datetime(frame["时间"], format="%Y-%m-%d_%H")
    power = pd.Series(frame["有功功率"].to_numpy(dtype=np.float64), index=times)
    if not np.isfinite(power).all() or times.isna().any() or not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("光伏电站时间、功率或经纬度无效。")
    return power[~power.index.duplicated()].sort_index(), lon, lat


def hourly_series(power: pd.Series) -> pd.Series:
    """Match the packaged LSTM training data preprocessing."""
    full = power.resample("1h").asfreq().fillna(0.0)
    return full.where((full.index.hour >= DAYLIGHT_START) & (full.index.hour <= DAYLIGHT_END), 0.0)


def parse_hour(value: str, *, end_of_day: bool = False) -> datetime:
    value = value.strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d_%H", "%Y-%m-%d"):
        try:
            result = datetime.strptime(value, fmt)
        except ValueError:
            continue
        if result.minute:
            raise ValueError("电站和 ERA5 输入需要整点时间。")
        return result.replace(hour=23) if end_of_day and fmt == "%Y-%m-%d" else result
    raise ValueError("日期格式应为 YYYY-MM-DD 或 YYYY-MM-DD HH:00。")
