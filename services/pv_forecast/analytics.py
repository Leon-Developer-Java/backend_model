"""光伏出力回测与异常检测，沿用接入包的指标和阈值。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .lstm_model import HORIZON, LOOKBACK, load_model
from .stations import DAYLIGHT_END, DAYLIGHT_START, hourly_series

VAL_RATIO = 0.2


def backtest_metrics(station_id: str, power: pd.Series, path: Path) -> dict:
    """在留出验证集（后 20%）上做 LSTM 回测。"""
    model, meta = load_model(path)
    lookback = int(meta.get("lookback", LOOKBACK))
    horizon = int(meta.get("horizon", HORIZON))
    pmin = float(meta["scaler_min"])
    pmax = float(meta["scaler_max"])
    denom = (pmax - pmin) or 1.0

    series = hourly_series(power).to_numpy()

    xs, ys = [], []
    for i in range(len(series) - lookback - horizon + 1):
        xs.append(series[i:i + lookback])
        ys.append(series[i + lookback:i + lookback + horizon])
    if not xs:
        raise ValueError(f"数据过少，无法回测: {station_id}")
    xs = np.array(xs, dtype=np.float32)[:, :, None]
    ys = np.array(ys, dtype=np.float32)
    split = int(len(xs) * (1 - VAL_RATIO))
    Xva, yva = xs[split:], ys[split:]
    if len(Xva) == 0:
        raise ValueError(f"验证集为空: {station_id}")

    norm = (Xva - pmin) / denom
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(norm), 256):
            out = model(torch.from_numpy(norm[i:i + 256]))
            preds.append(out.numpy())
    pred = np.concatenate(preds, axis=0)
    pred_kw = pred * denom + pmin
    actual_kw = yva  # 窗口用原始 kW 序列切出，yva 已是 kW，无需反归一化

    # 全点口径（含夜间 0 点，与训练期 val_rmse 一致）
    rmse = float(np.sqrt(np.mean((pred_kw - actual_kw) ** 2)))
    mae = float(np.mean(np.abs(pred_kw - actual_kw)))

    # 白昼有效点（实际出力 > 5% 峰值）上的相对指标
    mask = actual_kw > 0.05 * pmax
    mape = r2 = acc = float("nan")
    if int(mask.sum()) > 10:
        err = np.abs(pred_kw[mask] - actual_kw[mask])
        mape = float(np.mean(err / actual_kw[mask]) * 100)
        ss_res = float(np.sum((actual_kw[mask] - pred_kw[mask]) ** 2))
        ss_tot = float(np.sum((actual_kw[mask] - actual_kw[mask].mean()) ** 2))
        r2 = float(1 - ss_res / ss_tot) if ss_tot else float("nan")
        acc = float(np.mean(err / actual_kw[mask] <= 0.20) * 100)

    return {
        "station_id": station_id,
        "model": "功率预测模型",
        "rmse_kw": round(rmse, 2),
        "mae_kw": round(mae, 2),
        "nrmse_pct": round(rmse / pmax * 100, 2),
        "mape_pct": round(mape, 2) if np.isfinite(mape) else None,
        "r2": round(r2, 4) if np.isfinite(r2) else None,
        "accuracy_20pct_pct": round(acc, 1) if np.isfinite(acc) else None,
        "peak_kw": round(pmax, 2),
        "val_windows": int(len(Xva)),
        "horizon_hours": horizon,
        "trained_at": meta.get("trained_at"),
    }


def detect_anomalies(station_id: str, s: pd.Series) -> dict:
    """检测出力异常：白昼零出力(疑似故障)、功率骤变、统计离群点，返回异常清单与风险等级。"""
    peak = float(s.max())
    if peak <= 0:
        raise ValueError(f"该站峰值功率为 0，无法分析: {station_id}")

    hour = s.index.hour
    is_daylight = pd.Series((hour >= DAYLIGHT_START) & (hour <= DAYLIGHT_END), index=s.index)

    anomalies = []

    # 1) 白昼零出力/极低出力（疑似逆变器/计量/限电）
    zero = is_daylight & (s < 0.01 * peak)
    zero_hours = int(zero.sum())
    if zero_hours > 0:
        zero_ts = s.index[zero]
        anomalies.append({
            "type": "zero_daylight",
            "count": zero_hours,
            "first": str(zero_ts[0]),
            "last": str(zero_ts[-1]),
            "detail": f"白昼时段出力≈0 共 {zero_hours} 小时，疑似逆变器/计量/限电",
        })

    # 2) 功率骤变（相邻整点 |ΔP| >= 30% 峰值，且前后均为白昼，排除清晨启动）
    gap_h = s.index.to_series().diff().dt.total_seconds() / 3600
    dP = s.diff()
    is_1h = (gap_h >= 0.9) & (gap_h <= 1.1)
    prev_daylight = is_daylight.shift(1, fill_value=False)
    ramp = (dP.abs() >= 0.30 * peak) & is_1h & is_daylight & prev_daylight
    ramp_count = int(ramp.sum())
    if ramp_count > 0:
        top = dP[ramp].abs().sort_values(ascending=False).head(5)
        top_ramps = [
            {"ts": str(t), "delta_kw": round(float(v), 2), "delta_pct": round(float(v) / peak * 100, 1)}
            for t, v in top.items()
        ]
        anomalies.append({
            "type": "ramp",
            "count": ramp_count,
            "detail": f"相邻小时功率骤变(≥30%峰值)共 {ramp_count} 次，多由云遮挡/调度引起",
            "top": top_ramps,
        })

    # 3) 统计离群（白昼出力稳健 z-score：偏离中位数 > 3×MAD）
    day = s[is_daylight & (s > 0.01 * peak)]
    if len(day) > 24:
        med = day.median()
        mad = (day - med).abs().median()
        z = (day - med) / (1.4826 * mad + 1e-6)
        outlier_mask = z.abs() > 3.0
        outlier_count = int(outlier_mask.sum())
        if outlier_count > 0:
            anomalies.append({
                "type": "outlier",
                "count": outlier_count,
                "detail": f"偏离中位数>3×MAD 的离群点 {outlier_count} 个，疑似计量跳变",
            })

    if zero_hours > 0:
        risk_level = "warning"
    elif ramp_count > 0 or len(anomalies) > 0:
        risk_level = "watch"
    else:
        risk_level = "normal"

    return {
        "station_id": station_id,
        "peak_kw": round(peak, 2),
        "hours": int(len(s)),
        "risk_level": risk_level,
        "anomalies": anomalies,
        "summary": f"检出 {len(anomalies)} 类出力异常。",
    }
