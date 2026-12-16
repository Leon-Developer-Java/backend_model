"""PV-Agent 的单站 LSTM 和次日白昼功率曲线。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from .stations import DAYLIGHT_END, DAYLIGHT_START, hourly_series

LOOKBACK = 48
HORIZON = 24
HIDDEN = 64
NUM_LAYERS = 2


class LSTMPowerForecaster(nn.Module):
    """单变量 LSTM：输入 (batch, lookback, 1)，输出 (batch, horizon)。"""

    def __init__(self, hidden: int = HIDDEN, num_layers: int = NUM_LAYERS, horizon: int = HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=num_layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)            # (batch, lookback, hidden)
        return self.fc(out[:, -1, :])    # (batch, horizon)


def load_model(path: Path):
    if not path.is_file():
        raise FileNotFoundError("该站没有可用权重，请先确认训练模型。")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    meta = ckpt.get("meta", {})
    model = LSTMPowerForecaster(
        hidden=meta.get("hidden", HIDDEN),
        num_layers=meta.get("num_layers", NUM_LAYERS),
        horizon=meta.get("horizon", HORIZON),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, meta


def _resample_15min(points: list[float]) -> list[float]:
    """把 N 个整点线性插值成 (N-1)*4+1 个点（15 分钟间隔，含两端）。"""
    out = []
    for i in range(len(points) - 1):
        for k in range(4):
            w = k / 4
            out.append(points[i] + w * (points[i + 1] - points[i]))
    out.append(points[-1])
    return out


def predict(station_id: str, power: pd.Series, path: Path, ref_time: datetime) -> dict:
    model, meta = load_model(path)
    lookback = meta.get("lookback", LOOKBACK)
    scaler_min = float(meta["scaler_min"])
    scaler_max = float(meta["scaler_max"])
    denom = (scaler_max - scaler_min) or 1.0
    # A supplied calendar date denotes the end of that day. Only night hours
    # may be added beyond the final observation, consistent with training.
    last = power.index[-1]
    if ref_time > last and (ref_time.date() != last.date() or last.hour < DAYLIGHT_END):
        raise ValueError(f"所选时次缺少近期实测功率，本站数据截至 {last}。")
    full = hourly_series(power)
    recent = full.reindex(pd.date_range(end=ref_time, periods=lookback, freq="h"), fill_value=0)
    if recent.index[0] < full.index[0] or power.loc[recent.index[0]:ref_time].empty:
        raise ValueError(f"该参考时间缺少可用的 {lookback} 小时历史输入。")
    offset_h = (DAYLIGHT_START - ref_time.hour) % 24 or 24
    forecast_start = ref_time + timedelta(hours=offset_h)
    horizon_needed = offset_h + DAYLIGHT_END - DAYLIGHT_START
    history = recent.tolist()
    hourly = []
    # A daytime issue can put the end of the next daylight window beyond
    # hour 24. Reuse the model on its own predictions for that tail.
    with torch.inference_mode():
        while len(hourly) < horizon_needed:
            values = [(v - scaler_min) / denom for v in history[-lookback:]]
            x = torch.tensor(values, dtype=torch.float32).reshape(1, lookback, 1)
            for norm in model(x).squeeze(0).tolist():
                instant = ref_time + timedelta(hours=len(hourly) + 1)
                value = max(0.0, norm * denom + scaler_min)
                if not DAYLIGHT_START <= instant.hour <= DAYLIGHT_END:
                    value = 0.0
                history.append(value)
                hourly.append(value)
    hourly_points = hourly[offset_h - 1:horizon_needed]
    curve = [round(v, 2) for v in _resample_15min(hourly_points)]
    peak = max(curve)
    peak_idx = curve.index(peak)
    peak_dt = forecast_start + timedelta(minutes=peak_idx * 15)

    return {
        "station_id": station_id,
        "model": "功率预测模型",
        "lead_hours": DAYLIGHT_END - DAYLIGHT_START,
        "recursive_hours": max(0, horizon_needed - meta.get("horizon", HORIZON)),
        "interval_minutes": 15,
        "unit": "kW",
        "forecast_start": forecast_start.strftime("%Y-%m-%d %H:%M"),
        "power_curve_kw": curve,
        "peak_power_kw": round(peak, 2),
        "peak_time": peak_dt.strftime("%Y-%m-%d %H:%M"),
        "avg_power_kw": round(sum(curve) / len(curve), 2),
        "lookback_hours": lookback,
        "val_rmse_kw": meta.get("val_rmse_kw"),
        "val_mae_kw": meta.get("val_mae_kw"),
        "trained_at": meta.get("trained_at"),
    }
