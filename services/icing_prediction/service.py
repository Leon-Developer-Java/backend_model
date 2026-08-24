"""Icing task adapter for uploaded fields and automatically downloaded GFS data."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import xarray as xr

from model_packages.icing_prediction import IcingConfig, calculate_gfs_icing_thickness, open_dataset

from .gfs_source import GfsDownloadSettings, download_gfs_forecast, normalize_cycle
from .input_contract import apply_input_contract
from .result_writer import write_icing_result
from .state_store import IcingStateStore


REQUIRED_VARIABLES = ("t", "d2m", "u10", "clwc", "ciwc")
GFS_INPUT_SUFFIXES = {".grib", ".grib2", ".grb", ".grb2"}
GFS_NETCDF_SUFFIX = ".nc"
GFS_REQUIRED_VARIABLES = ("t2m", "d2m", "u10", "v10", "tp")
GFS_OPTIONAL_VARIABLES = ("clwmr", "icmr")
ERA5_REQUIRED_VARIABLES = ("t2m", "d2m", "u10", "v10", "tp")
ERA5_OPTIONAL_VARIABLES = ("clwc", "ciwc")
ProgressCallback = Callable[..., None]


@dataclass(frozen=True)
class IcingSettings:
    output_root: Path
    boundary_file: Path
    wire_d: float
    dt_seconds: float
    thick_factor: float
    min_display_thickness_mm: float = 0.005
    initial_thickness_mm: float = 0.0
    max_thickness_mm: float = 100.0
    melt_temp_threshold_c: float = 0.0
    melt_temp_coeff_mm_h_c: float = 0.08
    melt_wind_coeff_per_ms: float = 0.05
    melt_rain_coeff_mm_per_mm_c: float = 0.15
    model_cloud_water_accretion_scale: float = 0.01
    gfs: GfsDownloadSettings = field(default_factory=GfsDownloadSettings.from_env)
    state_root: Path | None = None

    @classmethod
    def from_env(cls) -> "IcingSettings":
        backend_dir = Path(__file__).resolve().parents[2]
        output_root = Path(os.getenv("ICING_OUTPUT_DIR", backend_dir / "outputs" / "runs")).resolve()
        return cls(
            output_root=output_root,
            boundary_file=Path(os.getenv("ICING_BOUNDARY_FILE", Path(__file__).resolve().parent / "assets" / "jilin_boundary.geojson")).resolve(),
            wire_d=float(os.getenv("ICING_WIRE_DIAMETER_M", "0.026")),
            dt_seconds=float(os.getenv("ICING_STEP_SECONDS", "3600")),
            thick_factor=float(os.getenv("ICING_THICK_FACTOR", "1.0")),
            min_display_thickness_mm=float(os.getenv("ICING_MIN_DISPLAY_THICKNESS_MM", "0.005")),
            initial_thickness_mm=float(os.getenv("ICING_INITIAL_THICKNESS_MM", "0")),
            max_thickness_mm=float(os.getenv("ICING_MAX_THICKNESS_MM", "100")),
            melt_temp_threshold_c=float(os.getenv("ICING_MELT_TEMP_THRESHOLD_C", "0")),
            melt_temp_coeff_mm_h_c=float(os.getenv("ICING_MELT_TEMP_COEFF_MM_H_C", "0.08")),
            melt_wind_coeff_per_ms=float(os.getenv("ICING_MELT_WIND_COEFF_PER_MS", "0.05")),
            melt_rain_coeff_mm_per_mm_c=float(os.getenv("ICING_MELT_RAIN_COEFF_MM_PER_MM_C", "0.15")),
            model_cloud_water_accretion_scale=float(os.getenv(
                "ICING_MODEL_CLOUD_WATER_ACCRETION_SCALE",
                os.getenv("ICING_CLOUD_WATER_CORRECTION", "0.01"),
            )),
            gfs=GfsDownloadSettings.from_env(),
            state_root=Path(os.getenv("ICING_STATE_DIR", output_root.parent / "icing_state")).resolve(),
        )

    def validate(self) -> None:
        if not self.boundary_file.is_file():
            raise FileNotFoundError(f"ICING_BOUNDARY_FILE does not exist: {self.boundary_file}")
        if self.wire_d <= 0 or self.dt_seconds <= 0 or self.thick_factor <= 0:
            raise ValueError("ICING physical parameters must be positive.")
        if self.initial_thickness_mm < 0 or self.max_thickness_mm <= 0 or self.initial_thickness_mm > self.max_thickness_mm:
            raise ValueError("ICING initial/max thickness parameters are invalid.")
        if min(self.melt_temp_coeff_mm_h_c, self.melt_wind_coeff_per_ms, self.melt_rain_coeff_mm_per_mm_c) < 0:
            raise ValueError("ICING melt parameters cannot be negative.")
        if self.model_cloud_water_accretion_scale <= 0:
            raise ValueError("ICING_MODEL_CLOUD_WATER_ACCRETION_SCALE must be positive.")
        if self.state_root is not None and self.state_root.exists() and not self.state_root.is_dir():
            raise ValueError("ICING_STATE_DIR 必须是目录路径。")
        self.gfs.validate()

    def fusion_config(self) -> IcingConfig:
        return IcingConfig(
            wire_diameter_m=self.wire_d,
            thick_factor=self.thick_factor,
            model_cloud_water_accretion_scale=self.model_cloud_water_accretion_scale,
            initial_thickness_mm=self.initial_thickness_mm,
            max_thickness_mm=self.max_thickness_mm,
            melt_temp_threshold_c=self.melt_temp_threshold_c,
            melt_temp_coeff_mm_h_c=self.melt_temp_coeff_mm_h_c,
            melt_wind_coeff_per_ms=self.melt_wind_coeff_per_ms,
            melt_rain_coeff_mm_per_mm_c=self.melt_rain_coeff_mm_per_mm_c,
        )


def _points_in_ring(lat_grid: np.ndarray, lon_grid: np.ndarray, ring: list[list[float]]) -> np.ndarray:
    longitude = np.asarray([point[0] for point in ring], dtype=np.float64)
    latitude = np.asarray([point[1] for point in ring], dtype=np.float64)
    inside = np.zeros(lat_grid.shape, dtype=bool)
    previous = len(ring) - 1
    for current in range(len(ring)):
        yi, yj = latitude[current], latitude[previous]
        xi, xj = longitude[current], longitude[previous]
        crosses = (yi > lat_grid) != (yj > lat_grid)
        x_intersection = (xj - xi) * (lat_grid - yi) / (yj - yi + 1e-15) + xi
        inside ^= crosses & (lon_grid < x_intersection)
        previous = current
    return inside


def province_mask(latitudes: np.ndarray, longitudes: np.ndarray, boundary_file: Path) -> np.ndarray:
    payload = json.loads(boundary_file.read_text(encoding="utf-8-sig"))
    feature = payload["features"][0]
    geometry = feature["geometry"]
    polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    lat_grid, lon_grid = np.meshgrid(latitudes, longitudes, indexing="ij")
    mask = np.zeros(lat_grid.shape, dtype=bool)
    for polygon in polygons:
        outer = _points_in_ring(lat_grid, lon_grid, polygon[0])
        holes = np.zeros_like(outer)
        for ring in polygon[1:]:
            holes |= _points_in_ring(lat_grid, lon_grid, ring)
        mask |= outer & ~holes
    return mask


class IcingPredictionService:
    model_id = "icing_prediction"
    architecture = "gfs_unified_semi_physical_icing_v3"
    version = "v3"

    def __init__(self, settings: IcingSettings | None = None) -> None:
        self.settings = settings or IcingSettings.from_env()
        self.settings.validate()
        state_root = self.settings.state_root or self.settings.output_root.parent / "icing_state"
        self.state_store = IcingStateStore(state_root)

    @property
    def gfs_schedule_enabled(self) -> bool:
        return self.settings.gfs.scheduler_enabled

    def resolve_gfs_cycle(self, cycle: str | None = None) -> str:
        return normalize_cycle(cycle, self.settings.gfs)

    def cleanup_expired_results(self) -> int:
        """Remove only completed icing products older than the configured retention."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.settings.gfs.result_retention_days)
        removed = 0
        for run_dir in self.settings.output_root.iterdir() if self.settings.output_root.is_dir() else []:
            meta_file = run_dir / "meta.json"
            if not run_dir.is_dir() or not meta_file.is_file():
                continue
            try:
                metadata = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            modified = datetime.fromtimestamp(run_dir.stat().st_mtime, timezone.utc)
            if metadata.get("model_id") == self.model_id and modified <= cutoff:
                shutil.rmtree(run_dir, ignore_errors=True)
                removed += 1
        return removed

    @staticmethod
    def validate_input(path: Path) -> None:
        with xr.open_dataset(path) as dataset:
            missing = [name for name in REQUIRED_VARIABLES if name not in dataset.data_vars]
            if missing:
                raise ValueError(f"覆冰输入缺少变量：{', '.join(missing)}")
            for coordinate in ("time", "lat", "lon"):
                if coordinate not in dataset.coords:
                    raise ValueError(f"覆冰输入缺少坐标：{coordinate}")
            if dataset.sizes.get("time", 0) < 2:
                raise ValueError(f"覆冰输入至少需要2个连续逐小时时次，当前为{dataset.sizes.get('time', 0)}。")
            values = dataset["time"].values.astype("datetime64[s]").astype(np.int64)
            if not np.all(np.diff(values) == 3600):
                raise ValueError("覆冰输入 time 必须是连续的逐小时时次。")
            for name in REQUIRED_VARIABLES:
                field = dataset[name]
                if set(field.dims) != {"time", "lat", "lon"}:
                    raise ValueError(f"覆冰变量 {name} 的维度必须为 time、lat、lon，当前为 {field.dims}。")

    def _validate_gfs_forecast_timeline(self, forecast: xr.Dataset) -> None:
        values = np.asarray(forecast["valid_time"].values).astype("datetime64[s]").astype(np.int64)
        if values.size < 2:
            raise ValueError("手动上传的 GFS 文件至少需要2个连续预报时次；首个时次只作为气象初始场。")
        if not np.all(np.diff(values) == 3600):
            raise ValueError("手动上传的 GFS 时次必须是连续的逐小时预报。")
        steps = forecast.coords.get("step")
        if steps is not None and "valid_time" in steps.dims:
            step_hours = np.asarray(steps.values).astype("timedelta64[s]").astype(np.int64) // 3600
            if not np.all(np.diff(step_hours) == 1):
                raise ValueError("手动上传的 GFS forecast step 必须连续且不重复。")

    def _subset_gfs_domain(self, dataset: xr.Dataset) -> xr.Dataset:
        """Keep manual global GRIB inputs within the configured icing domain."""
        latitude_name = next((name for name in ("latitude", "lat") if name in dataset.coords), None)
        longitude_name = next((name for name in ("longitude", "lon") if name in dataset.coords), None)
        if latitude_name is None or longitude_name is None:
            return dataset

        latitudes = np.asarray(dataset[latitude_name].values)
        lat_slice = (
            slice(self.settings.gfs.north, self.settings.gfs.south)
            if latitudes.size > 1 and latitudes[0] > latitudes[-1]
            else slice(self.settings.gfs.south, self.settings.gfs.north)
        )
        subset = dataset.sel(
            {
                latitude_name: lat_slice,
                longitude_name: slice(self.settings.gfs.west, self.settings.gfs.east),
            }
        )
        if subset.sizes.get(latitude_name, 0) == 0 or subset.sizes.get(longitude_name, 0) == 0:
            raise ValueError("GFS 输入不覆盖当前覆冰预测区域。")
        return subset

    @staticmethod
    def _unit(value: xr.DataArray) -> str:
        return str(value.attrs.get("units", "")).strip().lower().replace(" ", "")

    @staticmethod
    def _with_units(value: xr.DataArray, units: str) -> xr.DataArray:
        result = value.copy(deep=False)
        result.attrs = {**value.attrs, "units": units}
        return result

    def _canonical_gfs_dataset(
        self,
        dataset: xr.Dataset,
        *,
        expected_time_steps: int | None = None,
        first_forecast_hour: int | None = None,
    ) -> tuple[xr.Dataset, dict[str, Any]]:
        """Return the validated, regional GFS fields used by the icing model."""
        subset = self._subset_gfs_domain(dataset)
        missing = [name for name in GFS_REQUIRED_VARIABLES if name not in subset.data_vars]
        if missing:
            raise ValueError(f"GFS 输入缺少必需变量：{', '.join(missing)}")

        selected_names = [*GFS_REQUIRED_VARIABLES, *(name for name in GFS_OPTIONAL_VARIABLES if name in subset.data_vars)]
        prepared = subset[selected_names]
        if "step" in prepared.dims and "valid_time" in prepared.coords and prepared["valid_time"].dims == ("step",):
            prepared = prepared.swap_dims({"step": "valid_time"})
        elif "valid_time" not in prepared.dims and "time" in prepared.dims:
            prepared = prepared.rename({"time": "valid_time"})
        if "valid_time" not in prepared.dims:
            raise KeyError("Dataset must include a forecast time dimension: valid_time, time, or step.")
        if "latitude" not in prepared.coords or "longitude" not in prepared.coords:
            raise ValueError("GFS 输入缺少 latitude 或 longitude 坐标。")
        prepared = prepared.sortby("latitude").sortby("longitude")

        original_units = {name: str(prepared[name].attrs.get("units", "")) for name in selected_names}
        for name in ("t2m", "d2m"):
            unit = self._unit(prepared[name])
            if unit in {"k", "kelvin"}:
                prepared[name] = self._with_units(prepared[name], "K")
            elif unit in {"c", "degc", "degree_celsius", "celsius"}:
                prepared[name] = self._with_units(prepared[name] + 273.15, "K")
            else:
                raise ValueError(f"GFS 变量 {name} 的温度单位无法识别：{original_units[name]!r}")

        for name in ("u10", "v10"):
            unit = self._unit(prepared[name])
            if unit in {"m/s", "ms-1", "m*s-1", "ms**-1"}:
                prepared[name] = self._with_units(prepared[name], "m s-1")
            elif unit in {"kt", "knot", "knots"}:
                prepared[name] = self._with_units(prepared[name] * 0.514444, "m s-1")
            else:
                raise ValueError(f"GFS 变量 {name} 的风速单位无法识别：{original_units[name]!r}")

        precipitation_unit = self._unit(prepared["tp"])
        if precipitation_unit in {"m", "meter", "metre"}:
            prepared["tp"] = self._with_units(prepared["tp"], "m")
        elif precipitation_unit in {"mm", "kgm**-2", "kgm-2", "kg/m2"}:
            prepared["tp"] = self._with_units(prepared["tp"] / 1000.0, "m")
        else:
            raise ValueError(f"GFS 变量 tp 的降水单位无法识别：{original_units['tp']!r}")

        for name in GFS_OPTIONAL_VARIABLES:
            if name not in prepared:
                continue
            unit = self._unit(prepared[name])
            normalized_unit = unit.replace("**", "").replace("^", "")
            if normalized_unit in {"kgkg-1", "kg/kg", "1"}:
                prepared[name] = self._with_units(prepared[name], "kg kg-1")
            elif normalized_unit in {"gkg-1", "g/kg"}:
                prepared[name] = self._with_units(prepared[name] / 1000.0, "kg kg-1")
            else:
                raise ValueError(f"GFS 变量 {name} 的云水单位无法识别：{original_units[name]!r}")

        valid_times = np.asarray(prepared["valid_time"].values).astype("datetime64[s]").astype(np.int64)
        if valid_times.size < 2:
            raise ValueError("GFS 输入至少需要2个连续预报时次；首个时次只作为气象初始场。")
        if expected_time_steps is not None and valid_times.size != expected_time_steps:
            raise ValueError(f"GFS 输入必须包含{expected_time_steps}个逐小时时次，当前为{valid_times.size}个。")
        if not np.all(np.diff(valid_times) == 3600):
            raise ValueError("GFS valid_time 必须是连续的逐小时时次。")
        steps = prepared.coords.get("step")
        if steps is not None and "valid_time" in steps.dims:
            step_hours = np.asarray(steps.values).astype("timedelta64[s]").astype(np.int64) // 3600
            if not np.all(np.diff(step_hours) == 1):
                raise ValueError("GFS forecast step 必须连续且不重复。")
            if first_forecast_hour is not None and step_hours[0] != first_forecast_hour:
                raise ValueError(f"GFS 输入必须从 f{first_forecast_hour:03d} 开始。")

        latitude = np.asarray(prepared["latitude"].values, dtype=np.float64)
        longitude = np.asarray(prepared["longitude"].values, dtype=np.float64)
        if latitude.min() > self.settings.gfs.south or latitude.max() < self.settings.gfs.north:
            raise ValueError("GFS 纬度范围未完整覆盖覆冰预测区域。")
        if longitude.min() > self.settings.gfs.west or longitude.max() < self.settings.gfs.east:
            raise ValueError("GFS 经度范围未完整覆盖覆冰预测区域。")

        prepared, input_quality = apply_input_contract(prepared)
        ranges = {"t2m": (180.0, 330.0), "d2m": (180.0, 330.0), "u10": (-100.0, 100.0), "v10": (-100.0, 100.0), "tp": (0.0, None)}
        for name, (minimum, maximum) in ranges.items():
            values = np.asarray(prepared[name].values, dtype=np.float64)
            finite = values[np.isfinite(values)]
            if finite.size and (finite.min() < minimum or (maximum is not None and finite.max() > maximum)):
                raise ValueError(f"GFS 变量 {name} 超出允许范围。")
        precipitation = np.asarray(prepared["tp"].values, dtype=np.float64)
        precipitation_delta = np.diff(precipitation, axis=0)
        accumulation_resets = precipitation_delta < -1e-7
        if accumulation_resets.any():
            # GFS APCP can restart its accumulation window at a forecast-hour
            # boundary. Convert each reset to its new-window increment, then
            # rebuild a monotonic cumulative field for the dynamic model.
            increments = np.empty_like(precipitation)
            increments[0] = precipitation[0]
            increments[1:] = np.where(accumulation_resets, precipitation[1:], np.maximum(precipitation_delta, 0.0))
            normalized_precipitation = np.cumsum(increments, axis=0)
            normalized = xr.DataArray(
                normalized_precipitation,
                coords=prepared["tp"].coords,
                dims=prepared["tp"].dims,
                attrs=prepared["tp"].attrs,
            )
            prepared["tp"] = self._with_units(normalized, "m")

        prepared.attrs = {
            **prepared.attrs,
            "title": "Standardized GFS input for Jilin icing prediction",
            "source": "NOAA NOMADS GFS 0.25 degree",
            "input_time_steps": int(valid_times.size),
            "original_units": json.dumps(original_units, ensure_ascii=False),
            "missing_optional_variables": json.dumps([name for name in GFS_OPTIONAL_VARIABLES if name not in prepared], ensure_ascii=False),
            "tp_accumulation_reset_cells": int(accumulation_resets.sum()),
            "icing_input_contract_version": input_quality["input_contract_version"],
        }
        return prepared, {
            "input_variable_units": {name: str(prepared[name].attrs.get("units", "")) for name in selected_names},
            "missing_optional_variables": [name for name in GFS_OPTIONAL_VARIABLES if name not in prepared],
            "tp_accumulation_reset_cells": int(accumulation_resets.sum()),
            "shape": [int(latitude.size), int(longitude.size)],
            "input_time_steps": int(valid_times.size),
            "input_quality": input_quality,
        }

    def _prepare_gfs_file(
        self,
        input_path: Path,
        prepared_path: Path,
        *,
        expected_time_steps: int | None = None,
        first_forecast_hour: int | None = None,
    ) -> dict[str, Any]:
        dataset = open_dataset(input_path)
        try:
            prepared, metadata = self._canonical_gfs_dataset(
                dataset,
                expected_time_steps=expected_time_steps,
                first_forecast_hour=first_forecast_hour,
            )
            prepared_path.parent.mkdir(parents=True, exist_ok=True)
            prepared.to_netcdf(prepared_path)
        finally:
            dataset.close()
        return metadata

    def _canonical_era5_dataset(self, dataset: xr.Dataset) -> tuple[xr.Dataset, dict[str, Any]]:
        """Return validated hourly ERA5 fields without altering precipitation increments."""
        subset = self._subset_gfs_domain(dataset)
        missing = [name for name in ERA5_REQUIRED_VARIABLES if name not in subset.data_vars]
        if missing:
            raise ValueError(f"ERA5 输入缺少必需变量：{', '.join(missing)}")

        selected_names = [*ERA5_REQUIRED_VARIABLES, *(name for name in ERA5_OPTIONAL_VARIABLES if name in subset.data_vars)]
        prepared = subset[selected_names]
        rename: dict[str, str] = {}
        if "time" in prepared.dims:
            rename["time"] = "valid_time"
        if "lat" in prepared.dims:
            rename["lat"] = "latitude"
        if "lon" in prepared.dims:
            rename["lon"] = "longitude"
        if rename:
            prepared = prepared.rename(rename)
        if "valid_time" not in prepared.dims:
            raise ValueError("ERA5 输入缺少 time 时间维度。")
        if "latitude" not in prepared.coords or "longitude" not in prepared.coords:
            raise ValueError("ERA5 输入缺少 latitude/longitude 或 lat/lon 坐标。")
        prepared = prepared.sortby("latitude").sortby("longitude")

        original_units = {name: str(prepared[name].attrs.get("units", "")) for name in selected_names}
        for name in ("t2m", "d2m"):
            unit = self._unit(prepared[name])
            if unit in {"k", "kelvin"}:
                prepared[name] = self._with_units(prepared[name], "K")
            elif unit in {"c", "degc", "degree_celsius", "celsius"}:
                prepared[name] = self._with_units(prepared[name] + 273.15, "K")
            else:
                raise ValueError(f"ERA5 变量 {name} 的温度单位无法识别：{original_units[name]!r}")

        for name in ("u10", "v10"):
            unit = self._unit(prepared[name])
            if unit in {"m/s", "ms-1", "m*s-1", "ms**-1"}:
                prepared[name] = self._with_units(prepared[name], "m s-1")
            elif unit in {"kt", "knot", "knots"}:
                prepared[name] = self._with_units(prepared[name] * 0.514444, "m s-1")
            else:
                raise ValueError(f"ERA5 变量 {name} 的风速单位无法识别：{original_units[name]!r}")

        precipitation_unit = self._unit(prepared["tp"])
        if precipitation_unit in {"m", "meter", "metre"}:
            prepared["tp"] = self._with_units(prepared["tp"], "m")
        elif precipitation_unit in {"mm", "kgm**-2", "kgm-2", "kg/m2"}:
            prepared["tp"] = self._with_units(prepared["tp"] / 1000.0, "m")
        else:
            raise ValueError(f"ERA5 变量 tp 的降水单位无法识别：{original_units['tp']!r}")

        for name in ERA5_OPTIONAL_VARIABLES:
            if name not in prepared:
                continue
            unit = self._unit(prepared[name])
            normalized_unit = unit.replace("**", "").replace("^", "")
            if normalized_unit in {"kgkg-1", "kg/kg", "1"}:
                prepared[name] = self._with_units(prepared[name], "kg kg-1")
            elif normalized_unit in {"gkg-1", "g/kg"}:
                prepared[name] = self._with_units(prepared[name] / 1000.0, "kg kg-1")
            else:
                raise ValueError(f"ERA5 变量 {name} 的云水单位无法识别：{original_units[name]!r}")

        valid_times = np.asarray(prepared["valid_time"].values).astype("datetime64[s]").astype(np.int64)
        if valid_times.size < 2:
            raise ValueError("ERA5 输入至少需要2个连续逐小时时次。")
        if not np.all(np.diff(valid_times) == 3600):
            raise ValueError("ERA5 valid_time 必须是连续的逐小时时次。")

        latitude = np.asarray(prepared["latitude"].values, dtype=np.float64)
        longitude = np.asarray(prepared["longitude"].values, dtype=np.float64)
        if latitude.min() > self.settings.gfs.south or latitude.max() < self.settings.gfs.north:
            raise ValueError("ERA5 纬度范围未完整覆盖覆冰预测区域。")
        if longitude.min() > self.settings.gfs.west or longitude.max() < self.settings.gfs.east:
            raise ValueError("ERA5 经度范围未完整覆盖覆冰预测区域。")

        prepared, input_quality = apply_input_contract(prepared)
        ranges = {"t2m": (180.0, 330.0), "d2m": (180.0, 330.0), "u10": (-100.0, 100.0), "v10": (-100.0, 100.0), "tp": (0.0, None)}
        for name, (minimum, maximum) in ranges.items():
            field = prepared[name]
            if set(field.dims) != {"valid_time", "latitude", "longitude"}:
                raise ValueError(f"ERA5 变量 {name} 的维度必须为 time、latitude、longitude，当前为 {field.dims}。")
            values = np.asarray(field.values, dtype=np.float64)
            finite = values[np.isfinite(values)]
            if finite.size and (finite.min() < minimum or (maximum is not None and finite.max() > maximum)):
                raise ValueError(f"ERA5 变量 {name} 超出允许范围。")
        for name in ERA5_OPTIONAL_VARIABLES:
            if name not in prepared:
                continue
            field = prepared[name]
            if not {"valid_time", "latitude", "longitude"}.issubset(field.dims):
                raise ValueError(f"ERA5 云水变量 {name} 缺少 time、latitude 或 longitude 维度。")
            values = np.asarray(field.values, dtype=np.float64)
            if not np.isfinite(values).all() or values.min() < 0:
                raise ValueError(f"ERA5 云水变量 {name} 存在缺失值或负值。")

        missing_optional = [name for name in ERA5_OPTIONAL_VARIABLES if name not in prepared]
        prepared.attrs = {
            **prepared.attrs,
            "title": "Standardized ERA5 input for Jilin icing history replay",
            "source": "Copernicus Climate Data Store ERA5 reanalysis",
            "input_time_steps": int(valid_times.size),
            "original_units": json.dumps(original_units, ensure_ascii=False),
            "missing_optional_variables": json.dumps(missing_optional, ensure_ascii=False),
            "precipitation_semantics": "hourly_incremental",
            "icing_input_contract_version": input_quality["input_contract_version"],
        }
        return prepared, {
            "input_variable_units": {name: str(prepared[name].attrs.get("units", "")) for name in selected_names},
            "missing_optional_variables": missing_optional,
            "shape": [int(latitude.size), int(longitude.size)],
            "input_time_steps": int(valid_times.size),
            "precipitation_semantics": "hourly_incremental",
            "input_quality": input_quality,
        }

    def _prepare_era5_file(self, input_path: Path, prepared_path: Path) -> dict[str, Any]:
        dataset = open_dataset(input_path)
        try:
            prepared, metadata = self._canonical_era5_dataset(dataset)
            prepared_path.parent.mkdir(parents=True, exist_ok=True)
            prepared.to_netcdf(prepared_path)
        finally:
            dataset.close()
        return metadata

    def validate_gfs_input(self, path: Path) -> None:
        if path.suffix.lower() not in {*GFS_INPUT_SUFFIXES, GFS_NETCDF_SUFFIX}:
            raise ValueError("手动 GFS 输入仅支持 GRIB2 文件或标准 GFS NetCDF 文件。")
        dataset = open_dataset(path)
        try:
            prepared, _metadata = self._canonical_gfs_dataset(dataset)
            self._validate_gfs_forecast_timeline(prepared)
        except KeyError as exc:
            if "forecast time dimension" in str(exc):
                raise ValueError(
                    "GFS 文件只包含一个预报时次，无法推演此前的覆冰增长和消融。"
                    "请上传至少两个连续预报时次的合并文件，或同时选择连续的逐时 GRIB2 文件。"
                ) from exc
            raise ValueError(f"GFS 覆冰输入无法解析：{exc}") from exc
        except ValueError as exc:
            raise ValueError(f"GFS 覆冰输入无法解析：{exc}") from exc
        finally:
            dataset.close()

    def validate_era5_input(self, path: Path) -> None:
        if path.suffix.lower() != GFS_NETCDF_SUFFIX:
            raise ValueError("手动 ERA5 输入仅支持 NetCDF 文件。")
        dataset = open_dataset(path)
        try:
            self._canonical_era5_dataset(dataset)
        except ValueError as exc:
            raise ValueError(f"ERA5 覆冰输入无法解析：{exc}") from exc
        finally:
            dataset.close()

    def is_standard_gfs_netcdf(self, path: Path) -> bool:
        """Return whether a NetCDF upload has the standard GFS field signature."""
        if path.suffix.lower() != GFS_NETCDF_SUFFIX:
            return False
        dataset = open_dataset(path)
        try:
            has_fields = all(name in dataset.data_vars for name in GFS_REQUIRED_VARIABLES)
            has_gfs_time_signature = "step" in dataset.coords or "step" in dataset.dims or (
                "valid_time" in dataset.dims and "time" not in dataset.dims
            )
            return has_fields and has_gfs_time_signature
        finally:
            dataset.close()

    def is_full_era5_netcdf(self, path: Path) -> bool:
        """Return whether a NetCDF upload carries the complete ERA5 surface input."""
        if path.suffix.lower() != GFS_NETCDF_SUFFIX:
            return False
        dataset = open_dataset(path)
        try:
            return (
                all(name in dataset.data_vars for name in ERA5_REQUIRED_VARIABLES)
                and ("time" in dataset.dims or "valid_time" in dataset.dims)
                and "step" not in dataset.coords
                and "step" not in dataset.dims
            )
        finally:
            dataset.close()

    def _uploaded_gfs_forecast_window(self, prepared: xr.Dataset) -> tuple[xr.Dataset, dict[str, Any]]:
        """Calculate after the uploaded window's boundary time, with zero initial ice."""
        self._validate_gfs_forecast_timeline(prepared)
        initial_time = np.asarray(prepared["valid_time"].values[0]).astype("datetime64[s]")
        forecast_input = prepared.isel(valid_time=slice(1, None)).copy(deep=False)

        # APCP is cumulative from the model cycle. When an upload starts at f002
        # (or later), reset it at the uploaded boundary so the first simulated
        # hour uses only precipitation accumulated after that boundary.
        boundary_precipitation = prepared["tp"].isel(valid_time=0, drop=True)
        forecast_input["tp"] = self._with_units(
            (forecast_input["tp"] - boundary_precipitation).clip(min=0.0),
            "m",
        )
        forecast = self._mask_forecast_for_input(
            calculate_gfs_icing_thickness(forecast_input, self.settings.fusion_config()).load(),
            forecast_input,
        )

        metadata: dict[str, Any] = {
            "initial_condition": "first_uploaded_gfs_time_as_meteorological_boundary",
            "initial_ice_thickness_mm": 0.0,
            "initial_valid_time": np.datetime_as_string(initial_time, unit="s"),
            "playback_time_steps": int(forecast.sizes["valid_time"]),
            "precipitation_baseline": "tp_rebased_to_first_uploaded_time",
        }
        steps = prepared.coords.get("step")
        if steps is not None and "valid_time" in steps.dims:
            step_hours = np.asarray(steps.values).astype("timedelta64[s]").astype(np.int64) // 3600
            metadata["initial_forecast_hour"] = int(step_hours[0])
            metadata["playback_forecast_hour_range"] = [int(step_hours[1]), int(step_hours[-1])]
        return forecast, metadata

    @staticmethod
    def _mask_forecast_for_input(forecast: xr.Dataset, source: xr.Dataset) -> xr.Dataset:
        """Keep unrepairable input cells out of numerical and map products."""

        if "icing_input_valid_mask" not in source:
            return forecast
        valid = source["icing_input_valid_mask"].astype(bool)
        fields = ("icing_thickness", "icing_growth_mm", "icing_melt_mm")
        return forecast.assign({name: forecast[name].where(valid) for name in fields if name in forecast})

    @staticmethod
    def _legacy_dataset(dataset: xr.Dataset) -> xr.Dataset:
        """Map the earlier uploaded ERA5-like fields to the common dynamic model."""
        return xr.Dataset(
            {
                "t2m": dataset["t"],
                "d2m": dataset["d2m"],
                "u10": dataset["u10"],
                "v10": xr.zeros_like(dataset["u10"]),
                "clwc": dataset["clwc"],
                "ciwc": dataset["ciwc"],
            }
        )

    def _write_forecast_result(
        self,
        forecast: xr.Dataset,
        *,
        run_name: str,
        run_mode: str,
        input_files: list[str],
        source_metadata: dict[str, Any],
    ) -> tuple[Path, dict[str, Any]]:
        latitudes = np.asarray(forecast["latitude"].values, dtype=np.float64)
        longitudes = np.asarray(forecast["longitude"].values, dtype=np.float64)
        thickness = np.asarray(forecast["icing_thickness"].values, dtype=np.float64)
        growth = np.asarray(forecast["icing_growth_mm"].values, dtype=np.float64)
        melt = np.asarray(forecast["icing_melt_mm"].values, dtype=np.float64)
        ice_type = np.asarray(forecast["ice_type"].values, dtype=np.int8)
        grid_mask = province_mask(latitudes, longitudes, self.settings.boundary_file)
        valid = np.isfinite(thickness)
        displayable = valid & grid_mask[None, :, :]
        missing_in_province = (~valid) & grid_mask[None, :, :]
        thickness = np.where(displayable, thickness, np.nan)
        growth = np.where(np.isfinite(growth) & displayable, growth, np.nan)
        melt = np.where(np.isfinite(melt) & displayable, melt, np.nan)
        ice_type = np.where(valid & grid_mask[None, :, :], ice_type, 0).astype(np.int8)
        times = [np.datetime_as_string(value, unit="s") for value in forecast["valid_time"].values]

        metadata = {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "model_version": self.version,
            "run_mode": run_mode,
            "input_files": input_files,
            "extent": [float(longitudes.min()), float(latitudes.min()), float(longitudes.max()), float(latitudes.max())],
            "shape": [int(latitudes.size), int(longitudes.size)],
            "unit": "mm",
            "field_info": {
                "name_zh": "净覆冰厚度",
                "raw_name": "net_ice_thickness_mm",
                "unit": "mm",
                "description": "覆冰增长扣除消融后的时刻冰厚；以该任务的初始状态为基准。",
            },
            "time_range": {
                "input_start": times[0],
                "input_end": times[-1],
                "forecast_start": times[0],
                "forecast_end": times[-1],
            },
            "spatial_range": {
                "extent": [float(longitudes.min()), float(latitudes.min()), float(longitudes.max()), float(latitudes.max())],
                "description": "吉林省行政区范围",
            },
            "quality": {
                "file_count": len(input_files),
                "time_continuity": "passed",
                "variable_consistency": "passed",
                "valid_grid_percent": round(float(valid[:, grid_mask].mean() * 100.0), 3),
                "masked_grid_cells": int(missing_in_province.sum()),
                "input_contract": source_metadata.get("input_quality", {}),
                "warnings": ["局部缺失网格已掩膜，不参与地图展示。"] if missing_in_province.any() else [],
            },
            "ice_thickness_semantics": "net_thickness_from_initial_state",
            "initial_thickness_mm": self.settings.initial_thickness_mm,
            "formula": {
                "source": "GFS unified semi-physical dynamic icing model",
                "wire_d_m": self.settings.wire_d,
                "model_cloud_water_accretion_scale": self.settings.model_cloud_water_accretion_scale,
                "melt": {
                    "temperature_threshold_c": self.settings.melt_temp_threshold_c,
                    "temperature_coeff_mm_h_c": self.settings.melt_temp_coeff_mm_h_c,
                    "wind_coeff_per_ms": self.settings.melt_wind_coeff_per_ms,
                    "rain_coeff_mm_per_mm_c": self.settings.melt_rain_coeff_mm_per_mm_c,
                },
            },
            "statistics": {
                "province_grid_points": int(grid_mask.sum()),
                "max_net_ice_thickness_mm": round(float(np.nanmax(thickness)), 4) if np.isfinite(thickness).any() else 0.0,
                "total_growth_mm": round(float(np.nansum(growth)), 4),
                "total_melt_mm": round(float(np.nansum(melt)), 4),
            },
            "min_display_thickness_mm": self.settings.min_display_thickness_mm,
            **source_metadata,
        }
        return write_icing_result(
            output_root=self.settings.output_root,
            run_name=run_name,
            times=times,
            latitudes=latitudes,
            longitudes=longitudes,
            province_mask=grid_mask,
            ice_type=ice_type,
            thickness_mm=thickness,
            growth_mm=growth,
            melt_mm=melt,
            metadata=metadata,
            min_display_thickness_mm=self.settings.min_display_thickness_mm,
        )

    @staticmethod
    def _report(
        progress_callback: ProgressCallback | None,
        stage: str,
        progress: int,
        detail: str,
        *,
        artifacts: list[str] | None = None,
        retry_count: int | None = None,
    ) -> None:
        if progress_callback is not None:
            progress_callback(stage, progress, detail, artifacts=artifacts, retry_count=retry_count)

    @staticmethod
    def _cycle_valid_time(cycle: str) -> np.datetime64:
        return np.datetime64(datetime.strptime(cycle, "%Y%m%d%H"), "s")

    def _cold_start_state(
        self,
        *,
        cycle: str,
        latitudes: np.ndarray,
        longitudes: np.ndarray,
        reason: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        initial = np.full(
            (latitudes.size, longitudes.size),
            self.settings.initial_thickness_mm,
            dtype=np.float32,
        )
        metadata: dict[str, Any] = {
            "initialization_mode": "cold_start",
            "initial_state_valid_time": np.datetime_as_string(self._cycle_valid_time(cycle), unit="s"),
            "initial_state_mean_mm": round(float(initial.mean()), 4),
            "initial_state_max_mm": round(float(initial.max()), 4),
            "initialization_warning": "未获得连续业务状态，当前预报以零冰厚冷启动。",
        }
        if reason:
            metadata["initialization_reason"] = reason
        return initial, metadata

    def _backfill_automatic_state(
        self,
        *,
        cycle: str,
        data_dir: Path,
        latitudes: np.ndarray,
        longitudes: np.ndarray,
        progress_callback: ProgressCallback | None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Rebuild a missing f000 state by advancing consecutive historical GFS cycles."""
        history_hours = self.settings.gfs.initialization_backfill_hours
        if history_hours == 0:
            return None, {"initialization_reason": "ICING_STATE_BACKFILL_HOURS=0"}

        cycle_start = datetime.strptime(cycle, "%Y%m%d%H")
        segment_hours = self.settings.gfs.scheduler_interval_hours
        start = cycle_start - timedelta(hours=history_hours)
        cycles = [
            (start + timedelta(hours=offset)).strftime("%Y%m%d%H")
            for offset in range(0, history_hours, segment_hours)
        ]
        state = np.full((latitudes.size, longitudes.size), self.settings.initial_thickness_mm, dtype=np.float32)
        backfill_settings = replace(self.settings.gfs, forecast_hours=segment_hours)
        backfill_dir = Path(data_dir) / "backfill"

        try:
            for index, historical_cycle in enumerate(cycles, start=1):
                raw_path = backfill_dir / f"gfs_{historical_cycle}_f001-f{segment_hours:03d}.grib2"
                prepared_path = backfill_dir / f"prepared_{historical_cycle}.nc"
                progress = 56 + round(index / len(cycles) * 14)
                self._report(
                    progress_callback,
                    "backfill",
                    progress,
                    f"正在回算初始覆冰状态（{index}/{len(cycles)}，GFS {historical_cycle}）",
                    artifacts=[raw_path.name, prepared_path.name],
                )
                download_gfs_forecast(historical_cycle, raw_path, backfill_settings)
                self._prepare_gfs_file(
                    raw_path,
                    prepared_path,
                    expected_time_steps=segment_hours,
                    first_forecast_hour=1,
                )
                with xr.open_dataset(prepared_path) as historical_input:
                    segment = self._mask_forecast_for_input(calculate_gfs_icing_thickness(
                        historical_input,
                        self.settings.fusion_config(),
                        initial_thickness_mm=state,
                    ).load(), historical_input)
                state = np.asarray(segment["icing_thickness"].isel(valid_time=-1).values, dtype=np.float32)
        except Exception as exc:  # noqa: BLE001 - a missing history should fall back to a labelled cold start.
            return None, {
                "initialization_reason": "historical_gfs_backfill_failed",
                "backfill_error": str(exc),
                "state_backfill_hours": history_hours,
            }

        return state, {
            "initialization_mode": "backfilled",
            "initial_state_valid_time": np.datetime_as_string(self._cycle_valid_time(cycle), unit="s"),
            "initial_state_source_cycle_utc": cycles[-1],
            "initial_state_mean_mm": round(float(state.mean()), 4),
            "initial_state_max_mm": round(float(state.max()), 4),
            "state_backfill_hours": history_hours,
            "state_backfill_cycles": len(cycles),
        }

    def _automatic_initial_state(
        self,
        *,
        cycle: str,
        data_dir: Path,
        latitudes: np.ndarray,
        longitudes: np.ndarray,
        progress_callback: ProgressCallback | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        valid_time = self._cycle_valid_time(cycle)
        state_error: str | None = None
        try:
            stored = self.state_store.load(
                valid_time=valid_time,
                latitudes=latitudes,
                longitudes=longitudes,
            )
        except Exception as exc:  # noqa: BLE001 - corrupted state must not prevent a labelled recovery attempt.
            stored = None
            state_error = str(exc)
        if stored is not None:
            thickness = np.asarray(stored.thickness_mm, dtype=np.float32)
            return thickness, {
                "initialization_mode": "carried",
                "initial_state_valid_time": stored.valid_time,
                "initial_state_source_cycle_utc": stored.source_cycle_utc,
                "initial_state_mean_mm": round(float(thickness.mean()), 4),
                "initial_state_max_mm": round(float(thickness.max()), 4),
            }

        state, metadata = self._backfill_automatic_state(
            cycle=cycle,
            data_dir=data_dir,
            latitudes=latitudes,
            longitudes=longitudes,
            progress_callback=progress_callback,
        )
        if state is not None:
            if state_error:
                metadata["state_store_error"] = state_error
            return state, metadata
        reason = str(metadata.get("initialization_reason", "no_matching_operational_state"))
        if state_error:
            reason = f"{reason}; state_store_error={state_error}"
        cold_state, cold_metadata = self._cold_start_state(
            cycle=cycle,
            latitudes=latitudes,
            longitudes=longitudes,
            reason=reason,
        )
        return cold_state, {**metadata, **cold_metadata}

    def _run_gfs_task(
        self,
        data_dir: Path,
        task_spec: dict[str, Any],
        run_name: str,
        progress_callback: ProgressCallback | None,
    ) -> tuple[Path, dict[str, Any]]:
        cycle = self.resolve_gfs_cycle(task_spec.get("gfs_cycle"))
        input_path = Path(data_dir) / f"gfs_{cycle}_f001-f{self.settings.gfs.forecast_hours:03d}.grib2"
        prepared_path = Path(data_dir) / "prepared_gfs_input.nc"
        self._report(
            progress_callback,
            "download",
            12,
            f"开始下载 GFS {cycle} f001–f{self.settings.gfs.forecast_hours:03d}",
            artifacts=[input_path.name],
        )
        total_retries = 0

        def downloaded(hour: int, attempt: int) -> None:
            nonlocal total_retries
            total_retries += attempt - 1
            percentage = 12 + round(hour / self.settings.gfs.forecast_hours * 38)
            self._report(
                progress_callback,
                "download",
                percentage,
                f"已下载 f{hour:03d}（第{attempt}次尝试）",
                artifacts=[input_path.name],
                retry_count=total_retries,
            )

        download_gfs_forecast(cycle, input_path, self.settings.gfs, on_hour_downloaded=downloaded)
        self._report(progress_callback, "prepare", 55, "正在整理并校验 GFS 输入场", artifacts=[input_path.name, prepared_path.name])
        prepared_metadata = self._prepare_gfs_file(
            input_path,
            prepared_path,
            expected_time_steps=self.settings.gfs.forecast_hours,
            first_forecast_hour=1,
        )
        with xr.open_dataset(prepared_path) as dataset:
            initial_state, initialization_metadata = self._automatic_initial_state(
                cycle=cycle,
                data_dir=Path(data_dir),
                latitudes=np.asarray(dataset["latitude"].values, dtype=np.float64),
                longitudes=np.asarray(dataset["longitude"].values, dtype=np.float64),
                progress_callback=progress_callback,
            )
            self._report(progress_callback, "predict", 72, "正在生成逐小时覆冰预测场", artifacts=[prepared_path.name])
            forecast = self._mask_forecast_for_input(calculate_gfs_icing_thickness(
                dataset,
                self.settings.fusion_config(),
                initial_thickness_mm=initial_state,
            ).load(), dataset)
        self.state_store.save(
            forecast,
            source_cycle_utc=cycle,
            metadata={"initialization_mode": initialization_metadata["initialization_mode"]},
        )
        self._report(progress_callback, "render", 88, "正在生成 NetCDF 与透明 WebP 栅格", artifacts=["icing_forecast.nc", "raster/"])
        return self._write_forecast_result(
            forecast,
            run_name=run_name,
            run_mode="gfs_automatic_24_hour_forecast",
            input_files=[input_path.name],
            source_metadata={
                "data_source": "NOAA NOMADS GFS 0.25 degree",
                "gfs_cycle_utc": cycle,
                "forecast_hours": self.settings.gfs.forecast_hours,
                "raw_input_file": input_path.name,
                "prepared_input_file": prepared_path.name,
                "operational_state_store": "latest_icing_state.nc",
                "operational_state_updated": True,
                "download_area": {
                    "north": self.settings.gfs.north,
                    "west": self.settings.gfs.west,
                    "south": self.settings.gfs.south,
                    "east": self.settings.gfs.east,
                },
                **initialization_metadata,
                **prepared_metadata,
            },
        )

    def _run_uploaded_task(
        self,
        data_dir: Path,
        task_spec: dict[str, Any],
        run_name: str,
        progress_callback: ProgressCallback | None,
    ) -> tuple[Path, dict[str, Any]]:
        input_name = task_spec.get("input_file")
        input_path = Path(data_dir) / str(input_name)
        if not input_path.is_file():
            raise FileNotFoundError("覆冰任务输入文件不存在。")
        self._report(progress_callback, "prepare", 30, "正在校验上传的覆冰输入场")
        self.validate_input(input_path)
        self._report(progress_callback, "predict", 65, "正在生成逐小时覆冰预测场")
        with xr.open_dataset(input_path) as dataset:
            source = self._legacy_dataset(dataset)
            forecast = calculate_gfs_icing_thickness(source, self.settings.fusion_config()).load()
            units = {name: str(dataset[name].attrs.get("units", "")) for name in REQUIRED_VARIABLES}
        self._report(progress_callback, "render", 88, "正在生成 NetCDF 与透明 WebP 栅格", artifacts=["icing_forecast.nc", "raster/"])
        return self._write_forecast_result(
            forecast,
            run_name=run_name,
            run_mode="uploaded_24_hour_weather_fields",
            input_files=[input_path.name],
            source_metadata={
                "data_source": "uploaded legacy ERA5-compatible weather fields",
                "input_variable_units": units,
                "initialization_mode": "cold_start",
                "initial_condition": "legacy_uploaded_fields_zero_ice_start",
                "initial_ice_thickness_mm": 0.0,
                "input_limitations": ["v10_assumed_zero", "precipitation_not_available"],
            },
        )

    def _run_uploaded_era5_task(
        self,
        data_dir: Path,
        task_spec: dict[str, Any],
        run_name: str,
        progress_callback: ProgressCallback | None,
    ) -> tuple[Path, dict[str, Any]]:
        input_name = task_spec.get("input_file")
        input_path = Path(data_dir) / str(input_name)
        if not input_path.is_file():
            raise FileNotFoundError("覆冰任务输入文件不存在。")
        prepared_path = Path(data_dir) / "prepared_era5_input.nc"
        self._report(progress_callback, "prepare", 35, "正在整理并校验上传的完整 ERA5 输入场", artifacts=[input_path.name, prepared_path.name])
        prepared_metadata = self._prepare_era5_file(input_path, prepared_path)
        self._report(progress_callback, "predict", 72, "以 0 mm 冰厚冷启动，正在回放 ERA5 覆冰过程", artifacts=[prepared_path.name])
        with xr.open_dataset(prepared_path) as dataset:
            forecast = self._mask_forecast_for_input(calculate_gfs_icing_thickness(
                dataset,
                replace(self.settings.fusion_config(), precip_mode="incremental"),
            ).load(), dataset)
        self._report(progress_callback, "render", 88, "正在生成 NetCDF 与透明 WebP 栅格", artifacts=["icing_forecast.nc", "raster/"])
        return self._write_forecast_result(
            forecast,
            run_name=run_name,
            run_mode="uploaded_era5_netcdf_history",
            input_files=[input_path.name],
            source_metadata={
                "data_source": "uploaded ERA5 reanalysis NetCDF",
                "raw_input_file": input_path.name,
                "prepared_input_file": prepared_path.name,
                "initialization_mode": "cold_start",
                "initial_condition": "uploaded_era5_zero_ice_start",
                "initial_ice_thickness_mm": 0.0,
                "precipitation_mode": "incremental",
                **prepared_metadata,
            },
        )

    def _run_uploaded_gfs_task(
        self,
        data_dir: Path,
        task_spec: dict[str, Any],
        run_name: str,
        progress_callback: ProgressCallback | None,
    ) -> tuple[Path, dict[str, Any]]:
        input_name = task_spec.get("input_file")
        input_path = Path(data_dir) / str(input_name)
        if not input_path.is_file():
            raise FileNotFoundError("覆冰任务输入文件不存在。")
        prepared_path = Path(data_dir) / "prepared_gfs_input.nc"
        self._report(progress_callback, "prepare", 35, "正在整理并校验上传的 GFS 输入场", artifacts=[input_path.name, prepared_path.name])
        prepared_metadata = self._prepare_gfs_file(input_path, prepared_path)
        self._report(progress_callback, "predict", 72, "以首个上传时次为初始场，正在生成后续逐小时覆冰预测场", artifacts=[prepared_path.name])
        with xr.open_dataset(prepared_path) as dataset:
            forecast, window_metadata = self._uploaded_gfs_forecast_window(dataset)
        self._report(progress_callback, "render", 88, "正在生成 NetCDF 与透明 WebP 栅格", artifacts=["icing_forecast.nc", "raster/"])
        is_netcdf = input_path.suffix.lower() == GFS_NETCDF_SUFFIX
        source_format = "NetCDF" if is_netcdf else "GRIB2"
        return self._write_forecast_result(
            forecast,
            run_name=run_name,
            run_mode="uploaded_gfs_netcdf_forecast" if is_netcdf else "uploaded_gfs_grib2_forecast",
            input_files=[input_path.name],
            source_metadata={
                "data_source": f"uploaded GFS {source_format} forecast",
                "raw_input_file": input_path.name,
                "prepared_input_file": prepared_path.name,
                **prepared_metadata,
                **window_metadata,
            },
        )

    def run_task(
        self,
        *,
        data_dir: Path,
        task_spec: dict[str, Any],
        run_name: str,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        if task_spec.get("source") == "gfs":
            return self._run_gfs_task(data_dir, task_spec, run_name, progress_callback)
        if task_spec.get("source") == "uploaded_gfs":
            return self._run_uploaded_gfs_task(data_dir, task_spec, run_name, progress_callback)
        if task_spec.get("source") == "uploaded_era5":
            return self._run_uploaded_era5_task(data_dir, task_spec, run_name, progress_callback)
        return self._run_uploaded_task(data_dir, task_spec, run_name, progress_callback)
