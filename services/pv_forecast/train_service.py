"""按站训练，个人权重与随包模型分开保存。"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .analytics import VAL_RATIO
from .lstm_model import HIDDEN, HORIZON, LOOKBACK, NUM_LAYERS, LSTMPowerForecaster
from .stations import hourly_series

BATCH = 64
LR = 1e-3


def _make_windows(series: np.ndarray, lookback: int, horizon: int):
    """滑动窗口 → (X, y)。X: (n, lookback, 1)，y: (n, horizon)。"""
    xs, ys = [], []
    for i in range(len(series) - lookback - horizon + 1):
        xs.append(series[i:i + lookback])
        ys.append(series[i + lookback:i + lookback + horizon])
    return np.array(xs, dtype=np.float32)[:, :, None], np.array(ys, dtype=np.float32)


def train_station(power: pd.Series, path: Path, epochs: int, *, reset: bool) -> dict:
    series = hourly_series(power).to_numpy()
    if len(series) < LOOKBACK + HORIZON + 100:
        raise ValueError(f"数据过少({len(series)}h)，无法训练。")

    pmin, pmax = float(series.min()), float(series.max())
    if pmax <= 0 or pmin == pmax:
        raise ValueError("缺少可用于训练的有效出力变化。")
    denom = (pmax - pmin) or 1.0
    norm = (series - pmin) / denom

    X, y = _make_windows(norm, LOOKBACK, HORIZON)
    n = len(X)
    split = int(n * (1 - VAL_RATIO))
    Xtr_t = torch.from_numpy(X[:split])
    ytr_t = torch.from_numpy(y[:split])
    Xva_t = torch.from_numpy(X[split:])
    yva_t = torch.from_numpy(y[split:])

    model = LSTMPowerForecaster(hidden=HIDDEN, num_layers=NUM_LAYERS, horizon=HORIZON)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            out = model(Xtr_t[idx])
            loss = loss_fn(out, ytr_t[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pv = model(Xva_t)
        rmse_norm = float(torch.sqrt(loss_fn(pv, yva_t)).item())
        mae_norm = float(torch.abs(pv - yva_t).mean().item())

    meta = {
        "lookback": LOOKBACK,
        "horizon": HORIZON,
        "hidden": HIDDEN,
        "num_layers": NUM_LAYERS,
        "scaler_min": pmin,
        "scaler_max": pmax,
        "val_rmse_kw": round(rmse_norm * denom, 2),
        "val_mae_kw": round(mae_norm * denom, 2),
        "n_train": int(split),
        "n_val": int(n - split),
        "epochs": int(epochs),
        "trained_at": datetime.now().isoformat(sep=" ", timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".pt") as tmp:
        candidate = Path(tmp.name)
    try:
        torch.save({"state_dict": model.state_dict(), "meta": meta}, candidate)
        if reset:
            candidate.replace(path)
        elif os.name == "nt":
            # On Windows rename fails atomically when the destination exists.
            candidate.rename(path)
        else:
            # Atomic create-if-absent: another worker may have just finished.
            path.hardlink_to(candidate)
    finally:
        candidate.unlink(missing_ok=True)
    return meta
