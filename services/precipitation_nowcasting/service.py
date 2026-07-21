"""Backend adapter for operational and evaluation MotiPre workflows."""

from __future__ import annotations

import os
import hashlib
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")


def _resolve_from(base: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


@dataclass(frozen=True)
class NowcastSettings:
    checkpoint: Path
    params: Path
    output_root: Path
    variable: str = "observation.prdt_crf_raw_log"
    fallback_variable: str | None = None
    engine: str = "netcdf4"
    frames_in: int = 5
    frames_out: int = 20
    img_size: int = 128
    z_max: float = 70.0
    expected_step_seconds: int = 360
    device: str = "auto"
    precision: str = "fp32"
    thresholds: tuple[float, ...] = (20.0, 30.0, 40.0)
    min_visible_dbz: float = 5.0

    @classmethod
    def from_env(cls) -> "NowcastSettings":
        checkpoint = _resolve_from(
            BACKEND_DIR,
            os.getenv(
                "NOWCAST_CHECKPOINT",
                "model_packages/precipitation_nowcasting/checkpoints/"
                "ckpt-37440-model-state.pt",
            ),
        )
        params = _resolve_from(
            BACKEND_DIR,
            os.getenv(
                "NOWCAST_PARAMS",
                "model_packages/precipitation_nowcasting/motipre_params.json",
            ),
        )
        output_root = _resolve_from(
            BACKEND_DIR,
            os.getenv("MODEL_OUTPUT_DIR", "outputs/runs"),
        )
        fallback = os.getenv("NOWCAST_FALLBACK_VARIABLE", "").strip() or None
        return cls(
            checkpoint=checkpoint,
            params=params,
            output_root=output_root,
            fallback_variable=fallback,
            engine=os.getenv("NOWCAST_NETCDF_ENGINE", "netcdf4"),
            device=os.getenv("MODEL_DEVICE", "auto"),
            precision=os.getenv("MODEL_PRECISION", "fp32"),
            min_visible_dbz=float(os.getenv("NOWCAST_MIN_VISIBLE_DBZ", "5.0")),
        )

    def validate(self, *, require_checkpoint: bool = True) -> None:
        if require_checkpoint and not self.checkpoint.is_file():
            raise FileNotFoundError(f"NOWCAST_CHECKPOINT does not exist: {self.checkpoint}")
        if not self.params.is_file():
            raise FileNotFoundError(f"NOWCAST_PARAMS does not exist: {self.params}")
        if self.precision not in {"fp32", "fp16"}:
            raise ValueError("MODEL_PRECISION must be fp32 or fp16.")
        if not 0.0 <= self.min_visible_dbz <= self.z_max:
            raise ValueError("NOWCAST_MIN_VISIBLE_DBZ must be between 0 and z_max.")


class NowcastService:
    """Loads the model once and serializes inference on the single local GPU."""

    model_id = "precipitation_nowcasting"
    architecture = "motipre_phaseplus_amp_hier"
    version = "ckpt-37440"

    def __init__(self, settings: NowcastSettings | None = None) -> None:
        self.settings = settings or NowcastSettings.from_env()
        self.settings.validate(require_checkpoint=False)

        from model_runtime.nowcast_runtime import resolve_device

        self._device = resolve_device(self.settings.device)
        self._model: Any = None
        self._checkpoint_sha256: str | None = None
        self._inference_lock = threading.Lock()

    @property
    def device(self) -> str:
        return str(self._device)

    def _get_model(self) -> Any:
        if self._model is None:
            self.settings.validate()
            from model_runtime.nowcast_runtime import load_nowcast_model

            self._model = load_nowcast_model(self.settings, self._device)
        return self._model

    def availability(self) -> dict[str, str]:
        if not self.settings.checkpoint.is_file():
            return {"status": "missing_assets", "detail": f"缺少雷达权重：{self.settings.checkpoint.name}"}
        return {"status": "available", "detail": f"运行设备：{self.device}"}

    def _get_checkpoint_sha256(self) -> str:
        if self._checkpoint_sha256 is None:
            digest = hashlib.sha256()
            with self.settings.checkpoint.open("rb") as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(chunk)
            self._checkpoint_sha256 = digest.hexdigest()
        return self._checkpoint_sha256

    def run_task(
        self,
        *,
        data_dir: Path,
        task_spec: dict[str, Any],
        run_name: str,
        progress_callback: Any | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        run_mode = str(task_spec.get("run_mode", "forecast"))
        if run_mode == "forecast":
            return self.run_forecast(
                data_dir=data_dir,
                start_timestamp=str(task_spec["start_timestamp"]),
                run_name=run_name,
            )
        if run_mode == "evaluation":
            return self.run_fixed_evaluation(
                data_dir=data_dir,
                start_timestamp=str(task_spec["start_timestamp"]),
                run_name=run_name,
            )
        raise ValueError(f"Unsupported precipitation nowcast run mode: {run_mode!r}.")

    def run_forecast(
        self,
        *,
        data_dir: Path,
        start_timestamp: str,
        run_name: str | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        from model_runtime.nowcast_runtime import (
            list_records,
            load_frames_dbz,
            predict_window,
            read_spatial_extent,
            select_fixed_sequence,
            summarize_array,
        )

        records = list_records(Path(data_dir).resolve())
        selected = select_fixed_sequence(
            records,
            start_timestamp=start_timestamp,
            total_frames=self.settings.frames_in,
            expected_step_seconds=self.settings.expected_step_seconds,
        )
        extents = [read_spatial_extent(record.path, self.settings.engine) for record in selected]
        extent = extents[0]
        if any(not np.allclose(item, extent, rtol=0, atol=1e-6) for item in extents[1:]):
            raise ValueError("The 5 radar input frames do not share the same spatial extent.")

        input_dbz, variable_counts = load_frames_dbz(self.settings, selected)
        if len(variable_counts) != 1:
            raise ValueError(f"Mixed radar variables are not allowed: {variable_counts}")
        used_variable = next(iter(variable_counts))
        if used_variable != self.settings.variable and self.settings.fallback_variable is None:
            raise ValueError(
                f"Required composite-reflectivity variable {self.settings.variable!r} was not used."
            )

        with self._inference_lock:
            model = self._get_model()
            started = time.perf_counter()
            prediction_dbz = predict_window(
                model=model,
                input_dbz=input_dbz,
                z_max=self.settings.z_max,
                device=self._device,
                precision=self.settings.precision,
            )
            inference_seconds = time.perf_counter() - started

        valid_times = [
            (
                selected[-1].timestamp
                + timedelta(seconds=self.settings.expected_step_seconds * (index + 1))
            ).strftime("%Y-%m-%d %H:%M:%S")
            for index in range(self.settings.frames_out)
        ]
        metadata = {
            "run_mode": "forecast",
            "model_id": self.model_id,
            "architecture": self.architecture,
            "model_version": self.version,
            "checkpoint": self.settings.checkpoint.name,
            "checkpoint_sha256": self._get_checkpoint_sha256(),
            "device": self.device,
            "precision": self.settings.precision,
            "inference_seconds": inference_seconds,
            "input_files": [record.path.name for record in selected],
            "input_times": [record.display_time for record in selected],
            "forecast_start_time": selected[-1].display_time,
            "frames_in": self.settings.frames_in,
            "frames_out": self.settings.frames_out,
            "expected_step_seconds": self.settings.expected_step_seconds,
            "extent": extent,
            "shape": [self.settings.img_size, self.settings.img_size],
            "unit": "dBZ",
            "z_range": [0.0, self.settings.z_max],
            "input_variable": used_variable,
            "variable_counts": variable_counts,
            "field_info": {
                "name_zh": "组合反射率",
                "raw_name": used_variable,
                "unit": "dBZ",
                "description": "表示雷达回波强弱，数值越大通常代表降水回波越强。",
            },
            "time_range": {
                "input_start": selected[0].display_time,
                "input_end": selected[-1].display_time,
                "forecast_start": valid_times[0],
                "forecast_end": valid_times[-1],
            },
            "spatial_range": {
                "extent": extent,
                "description": "上传雷达数据覆盖范围",
            },
            "quality": {
                "file_count": len(selected),
                "time_continuity": "passed",
                "spatial_consistency": "passed",
                "variable_consistency": "passed",
                "warnings": [],
            },
            "provenance": {
                "source": "用户上传的雷达组合反射率 NetCDF",
                "input_format": "NetCDF",
            },
            "preprocessing": {
                "non_finite_fill": 0.0,
                "non_finite_semantics": "no_echo_or_undetected",
                "clip": [0.0, self.settings.z_max],
                "resize": [self.settings.img_size, self.settings.img_size],
                "resize_method": "area_or_linear",
                "normalization": f"dbz / {self.settings.z_max:g}",
            },
            "display": {
                "minimum_visible_dbz": self.settings.min_visible_dbz,
                "weak_echo_policy": "values_below_threshold_are_transparent",
            },
            "statistics": {
                "input": summarize_array(input_dbz),
                "prediction": summarize_array(prediction_dbz),
            },
        }

        from .result_writer import write_forecast_result

        name = run_name or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_forecast"
        return write_forecast_result(
            output_root=self.settings.output_root,
            run_name=name,
            metadata=metadata,
            input_dbz=input_dbz,
            prediction_dbz=prediction_dbz,
            valid_times=valid_times,
            min_visible_dbz=self.settings.min_visible_dbz,
        )

    def run_fixed_evaluation(
        self,
        *,
        data_dir: Path,
        start_timestamp: str = "20250601131200",
        run_name: str | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        from model_runtime.nowcast_runtime import (
            compute_metrics,
            list_records,
            load_frames_dbz,
            predict_window,
            read_spatial_extent,
            select_fixed_sequence,
            summarize_array,
        )

        records = list_records(Path(data_dir).resolve())
        selected = select_fixed_sequence(
            records,
            start_timestamp=start_timestamp,
            total_frames=self.settings.frames_in + self.settings.frames_out,
            expected_step_seconds=self.settings.expected_step_seconds,
        )

        extents = [read_spatial_extent(record.path, self.settings.engine) for record in selected]
        extent = extents[0]
        if any(not np.allclose(item, extent, rtol=0, atol=1e-6) for item in extents[1:]):
            raise ValueError("The 25 radar frames do not share the same spatial extent.")

        frames_dbz, variable_counts = load_frames_dbz(self.settings, selected)
        if len(variable_counts) != 1:
            raise ValueError(f"Mixed radar variables are not allowed: {variable_counts}")
        used_variable = next(iter(variable_counts))
        if used_variable != self.settings.variable and self.settings.fallback_variable is None:
            raise ValueError(
                f"Required composite-reflectivity variable {self.settings.variable!r} was not used."
            )

        input_dbz = frames_dbz[: self.settings.frames_in]
        truth_dbz = frames_dbz[self.settings.frames_in :]
        persistence_dbz = np.repeat(input_dbz[-1:, :, :], self.settings.frames_out, axis=0)

        with self._inference_lock:
            model = self._get_model()
            started = time.perf_counter()
            prediction_dbz = predict_window(
                model=model,
                input_dbz=input_dbz,
                z_max=self.settings.z_max,
                device=self._device,
                precision=self.settings.precision,
            )
            inference_seconds = time.perf_counter() - started

        metric_rows, metric_summary = compute_metrics(
            pred_dbz=prediction_dbz,
            target_dbz=truth_dbz,
            persistence_dbz=persistence_dbz,
            thresholds=list(self.settings.thresholds),
            step_minutes=self.settings.expected_step_seconds / 60.0,
        )

        input_records = selected[: self.settings.frames_in]
        target_records = selected[self.settings.frames_in :]
        metadata = {
            "run_mode": "evaluation",
            "model_id": self.model_id,
            "architecture": self.architecture,
            "model_version": self.version,
            "checkpoint": self.settings.checkpoint.name,
            "checkpoint_sha256": self._get_checkpoint_sha256(),
            "device": self.device,
            "precision": self.settings.precision,
            "inference_seconds": inference_seconds,
            "input_files": [record.path.name for record in input_records],
            "target_files": [record.path.name for record in target_records],
            "input_times": [record.display_time for record in input_records],
            "target_times": [record.display_time for record in target_records],
            "frames_in": self.settings.frames_in,
            "frames_out": self.settings.frames_out,
            "expected_step_seconds": self.settings.expected_step_seconds,
            "extent": extent,
            "shape": [self.settings.img_size, self.settings.img_size],
            "unit": "dBZ",
            "z_range": [0.0, self.settings.z_max],
            "input_variable": used_variable,
            "variable_counts": variable_counts,
            "field_info": {
                "name_zh": "组合反射率",
                "raw_name": used_variable,
                "unit": "dBZ",
                "description": "表示雷达回波强弱；评估模式使用后20帧作为未来真实值。",
            },
            "time_range": {
                "input_start": input_records[0].display_time,
                "input_end": input_records[-1].display_time,
                "forecast_start": target_records[0].display_time,
                "forecast_end": target_records[-1].display_time,
            },
            "spatial_range": {
                "extent": extent,
                "description": "上传雷达数据覆盖范围",
            },
            "quality": {
                "file_count": len(selected),
                "time_continuity": "passed",
                "spatial_consistency": "passed",
                "variable_consistency": "passed",
                "warnings": [],
            },
            "provenance": {
                "source": "用户上传的雷达组合反射率 NetCDF",
                "input_format": "NetCDF",
            },
            "preprocessing": {
                "non_finite_fill": 0.0,
                "non_finite_semantics": "no_echo_or_undetected",
                "clip": [0.0, self.settings.z_max],
                "resize": [self.settings.img_size, self.settings.img_size],
                "resize_method": "area_or_linear",
                "normalization": f"dbz / {self.settings.z_max:g}",
            },
            "display": {
                "minimum_visible_dbz": self.settings.min_visible_dbz,
                "weak_echo_policy": "values_below_threshold_are_transparent",
            },
            "statistics": {
                "input": summarize_array(input_dbz),
                "truth": summarize_array(truth_dbz),
                "prediction": summarize_array(prediction_dbz),
                "persistence": summarize_array(persistence_dbz),
            },
        }

        from .result_writer import write_evaluation_result

        name = run_name or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_fixed_nowcast"
        return write_evaluation_result(
            output_root=self.settings.output_root,
            run_name=name,
            metadata=metadata,
            input_dbz=input_dbz,
            truth_dbz=truth_dbz,
            prediction_dbz=prediction_dbz,
            persistence_dbz=persistence_dbz,
            metric_rows=metric_rows,
            metric_summary=metric_summary,
            min_visible_dbz=self.settings.min_visible_dbz,
        )
