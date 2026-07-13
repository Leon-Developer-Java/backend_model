"""Shared runtime for the AlphaPre radar nowcasting model.

This module contains only reusable model-serving behavior. CLI argument parsing,
HTTP handling, task persistence, and presentation-specific comparison figures
belong to their respective callers.
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import xarray as xr


BACKEND_MODEL_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_MODEL_DIR))

from model_packages.precipitation_nowcasting import get_model


TIME_RE = re.compile(r"_(\d{14})_")
RADAR_THRESHOLDS = np.array(
    [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
    dtype=np.float32,
)
RADAR_COLORS = np.array(
    [
        (4, 233, 231),
        (1, 159, 244),
        (3, 0, 244),
        (2, 253, 2),
        (1, 197, 1),
        (0, 142, 0),
        (253, 248, 2),
        (229, 188, 0),
        (253, 149, 0),
        (253, 0, 0),
        (212, 0, 0),
        (188, 0, 0),
        (248, 0, 253),
        (152, 84, 198),
        (253, 253, 253),
    ],
    dtype=np.float32,
) / 255.0


@dataclass(frozen=True)
class FrameRecord:
    path: Path
    timestamp: datetime

    @property
    def stamp(self) -> str:
        return self.timestamp.strftime("%Y%m%d%H%M%S")

    @property
    def display_time(self) -> str:
        return self.timestamp.strftime("%Y-%m-%d %H:%M:%S")


def parse_timestamp(path: Path) -> datetime:
    match = TIME_RE.search(path.name)
    if match:
        return datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
    return datetime.fromtimestamp(path.stat().st_mtime)


def list_records(data_dir: Path) -> list[FrameRecord]:
    files = sorted(Path(data_dir).glob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No .nc files found in {data_dir}")
    records = [FrameRecord(path=item, timestamp=parse_timestamp(item)) for item in files]
    return sorted(records, key=lambda item: (item.timestamp, item.path.name))


def select_fixed_sequence(
    records: list[FrameRecord],
    start_timestamp: str,
    total_frames: int,
    expected_step_seconds: int,
) -> list[FrameRecord]:
    start_time = datetime.strptime(start_timestamp, "%Y%m%d%H%M%S")
    start_index = next(
        (index for index, record in enumerate(records) if record.timestamp == start_time),
        None,
    )
    if start_index is None:
        raise ValueError(f"No radar frame starts at timestamp {start_timestamp}.")

    selected = records[start_index : start_index + total_frames]
    if len(selected) != total_frames:
        raise ValueError(
            f"Expected {total_frames} frames from {start_timestamp}, got {len(selected)}."
        )
    validate_continuous_records(selected, expected_step_seconds)
    return selected


def validate_continuous_records(
    records: list[FrameRecord],
    expected_step_seconds: int,
) -> None:
    if not records:
        raise ValueError("At least one radar frame is required.")
    if len({record.path.name for record in records}) != len(records):
        raise ValueError("Duplicate radar file names were provided.")
    if expected_step_seconds <= 0:
        return
    for current, following in zip(records, records[1:]):
        delta = (following.timestamp - current.timestamp).total_seconds()
        if abs(delta - expected_step_seconds) > 1:
            raise ValueError(
                "Radar frames are not continuous: "
                f"{current.path.name} -> {following.path.name} is {delta:g}s, "
                f"expected {expected_step_seconds}s."
            )


def open_dataset(path: Path, engine: str) -> xr.Dataset:
    engines: list[str | None]
    if engine == "auto":
        engines = ["netcdf4", "h5netcdf", None]
    else:
        engines = [engine]

    last_error: Exception | None = None
    for candidate in engines:
        try:
            if candidate is None:
                return xr.open_dataset(path, decode_times=False, mask_and_scale=True)
            return xr.open_dataset(
                path,
                engine=candidate,
                decode_times=False,
                mask_and_scale=True,
            )
        except Exception as exc:  # noqa: BLE001 - optional engines are tried in order.
            last_error = exc
    raise RuntimeError(f"Failed to open {path} with engine={engine}: {last_error}") from last_error


def reduce_to_2d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    arr = np.squeeze(arr)
    while arr.ndim > 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            arr = np.nanmax(arr, axis=0)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D radar field after reduction, got shape {arr.shape}")
    return arr


def read_radar_field(
    path: Path,
    variable: str,
    fallback_variable: str | None,
    engine: str,
) -> tuple[np.ndarray, str]:
    ds = open_dataset(path, engine)
    try:
        selected = variable
        if selected not in ds:
            if fallback_variable and fallback_variable in ds:
                selected = fallback_variable
            else:
                available = [key for key in ds.data_vars if key.startswith("observation.")]
                raise KeyError(
                    f"{variable!r} not found in {path.name}. "
                    f"Available observation variables: {available}"
                )
        return reduce_to_2d(ds[selected].values), selected
    finally:
        ds.close()


def read_spatial_extent(path: Path, engine: str) -> list[float]:
    ds = open_dataset(path, engine)
    try:
        names = (
            "information.longitude.west",
            "information.latitude.south",
            "information.longitude.east",
            "information.latitude.north",
        )
        missing = [name for name in names if name not in ds.attrs]
        if missing:
            raise ValueError(f"Missing spatial extent attributes in {path.name}: {missing}")
        return [float(ds.attrs[name]) for name in names]
    finally:
        ds.close()


def preprocess_dbz(field: np.ndarray, img_size: int, z_max: float) -> np.ndarray:
    arr = np.asarray(field, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.clip(arr, 0.0, z_max)
    if arr.shape != (img_size, img_size):
        interpolation = (
            cv2.INTER_AREA
            if arr.shape[0] >= img_size and arr.shape[1] >= img_size
            else cv2.INTER_LINEAR
        )
        arr = cv2.resize(arr, (img_size, img_size), interpolation=interpolation)
    return arr.astype(np.float32, copy=False)


def load_frames_dbz(args: Any, records: list[FrameRecord]) -> tuple[np.ndarray, dict[str, int]]:
    frames: list[np.ndarray] = []
    variable_counts: dict[str, int] = {}
    total = len(records)
    for idx, record in enumerate(records, start=1):
        field, used_variable = read_radar_field(
            record.path,
            variable=args.variable,
            fallback_variable=args.fallback_variable,
            engine=args.engine,
        )
        variable_counts[used_variable] = variable_counts.get(used_variable, 0) + 1
        frames.append(preprocess_dbz(field, img_size=args.img_size, z_max=args.z_max))
        if idx == 1 or idx == total or idx % 25 == 0:
            print(f"Loaded {idx}/{total}: {record.path.name}")
    return np.stack(frames, axis=0), variable_counts


def continuous_window_starts(
    records: list[FrameRecord],
    seq_len: int,
    expected_step_seconds: int,
    stride: int,
) -> list[int]:
    if len(records) < seq_len:
        return []
    stride = max(1, stride)
    starts: list[int] = []
    for start in range(0, len(records) - seq_len + 1, stride):
        try:
            validate_continuous_records(
                records[start : start + seq_len],
                expected_step_seconds,
            )
        except ValueError:
            continue
        starts.append(start)
    return starts


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return torch.device(name)


def load_nowcast_model(args: Any, device: torch.device) -> torch.nn.Module:
    with Path(args.params).open("r", encoding="utf-8") as file:
        params = json.load(file)

    model = get_model(
        img_channels=1,
        dim=int(params["dim"]),
        T_in=args.frames_in,
        T_out=args.frames_out,
        input_shape=tuple(params["input_shape"]),
        n_layers=int(params["n_layers"]),
        spec_num=int(params["spec_num"]),
        pha_weight=float(params.get("pha_weight", 0.01)),
        anet_weight=float(params.get("anet_weight", 0.1)),
        amp_weight=float(params.get("amp_weight", 0.01)),
        aweight_stop_steps=int(params.get("aweight_stop_steps", 10000)),
    )
    checkpoint_path = Path(args.checkpoint)
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    del state_dict, checkpoint
    gc.collect()
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_window(
    model: torch.nn.Module,
    input_dbz: np.ndarray,
    z_max: float,
    device: torch.device,
    precision: str,
) -> np.ndarray:
    model_input = np.clip(input_dbz / z_max, 0.0, 1.0).astype(np.float32)
    tensor = torch.from_numpy(model_input[None, :, None, :, :]).to(device)
    try:
        if precision == "fp16" and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                pred_norm, _ = model.predict(tensor, compute_loss=False)
        else:
            pred_norm, _ = model.predict(tensor, compute_loss=False)
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA ran out of memory during inference. Try precision=fp16 or device=cpu."
        ) from exc

    pred = pred_norm.detach().float().cpu().numpy()[0, :, 0]
    return np.clip(pred, 0.0, 1.0).astype(np.float32) * float(z_max)


def finite_mean(values: list[float]) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(arr.mean())


def compute_metrics(
    pred_dbz: np.ndarray,
    target_dbz: np.ndarray,
    persistence_dbz: np.ndarray,
    thresholds: list[float],
    step_minutes: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lead_idx in range(target_dbz.shape[0]):
        row: dict[str, Any] = {
            "lead": lead_idx + 1,
            "minutes": round((lead_idx + 1) * step_minutes, 3),
        }
        for prefix, estimate in (("model", pred_dbz), ("persistence", persistence_dbz)):
            diff = estimate[lead_idx] - target_dbz[lead_idx]
            row[f"{prefix}_mae"] = float(np.mean(np.abs(diff)))
            row[f"{prefix}_rmse"] = float(math.sqrt(float(np.mean(diff * diff))))
            row[f"{prefix}_bias"] = float(np.mean(diff))
            row[f"{prefix}_max"] = float(np.max(estimate[lead_idx]))

            for threshold_value in thresholds:
                threshold = float(threshold_value)
                pred_mask = estimate[lead_idx] >= threshold
                target_mask = target_dbz[lead_idx] >= threshold
                hits = float(np.logical_and(pred_mask, target_mask).sum())
                misses = float(np.logical_and(~pred_mask, target_mask).sum())
                false_alarms = float(np.logical_and(pred_mask, ~target_mask).sum())
                csi = hits / (hits + misses + false_alarms) if hits + misses + false_alarms else None
                pod = hits / (hits + misses) if hits + misses else None
                far = false_alarms / (hits + false_alarms) if hits + false_alarms else None
                suffix = f"{int(threshold) if threshold.is_integer() else threshold:g}dbz"
                row[f"{prefix}_csi_{suffix}"] = csi
                row[f"{prefix}_pod_{suffix}"] = pod
                row[f"{prefix}_far_{suffix}"] = far
        rows.append(row)

    summary: dict[str, Any] = {}
    for prefix in ("model", "persistence"):
        summary[prefix] = {
            "mae_mean": finite_mean([row[f"{prefix}_mae"] for row in rows]),
            "rmse_mean": finite_mean([row[f"{prefix}_rmse"] for row in rows]),
            "bias_mean": finite_mean([row[f"{prefix}_bias"] for row in rows]),
            "max_mean": finite_mean([row[f"{prefix}_max"] for row in rows]),
        }
        for threshold_value in thresholds:
            threshold = float(threshold_value)
            suffix = f"{int(threshold) if threshold.is_integer() else threshold:g}dbz"
            for metric in ("csi", "pod", "far"):
                key = f"{prefix}_{metric}_{suffix}"
                summary[prefix][f"{metric}_{suffix}_mean"] = finite_mean(
                    [row[key] for row in rows if row[key] is not None]
                )
    return rows, summary


def summarize_array(values: np.ndarray) -> dict[str, float]:
    arr = values.astype(np.float64)
    return {
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def make_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): make_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [make_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
