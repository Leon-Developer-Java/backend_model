"""ERA5 NetCDF adapter for the physical icing model."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from model_packages.icing_prediction import IceCoatingModel

from .result_writer import write_icing_result


REQUIRED_VARIABLES = ("t", "d2m", "u10", "clwc", "ciwc")


@dataclass(frozen=True)
class IcingSettings:
    output_root: Path
    boundary_file: Path
    wire_d: float
    dt_seconds: float
    thick_factor: float
    min_display_thickness_mm: float = 0.005

    @classmethod
    def from_env(cls) -> "IcingSettings":
        backend_dir = Path(__file__).resolve().parents[2]
        return cls(
            output_root=Path(os.getenv("ICING_OUTPUT_DIR", backend_dir / "outputs" / "runs")).resolve(),
            boundary_file=Path(os.getenv("ICING_BOUNDARY_FILE", Path(__file__).resolve().parent / "assets" / "jilin_boundary.geojson")).resolve(),
            wire_d=float(os.getenv("ICING_WIRE_DIAMETER_M", "0.026")),
            dt_seconds=float(os.getenv("ICING_STEP_SECONDS", "3600")),
            thick_factor=float(os.getenv("ICING_THICK_FACTOR", "1.0")),
            min_display_thickness_mm=float(os.getenv("ICING_MIN_DISPLAY_THICKNESS_MM", "0.005")),
        )

    def validate(self) -> None:
        if not self.boundary_file.is_file():
            raise FileNotFoundError(f"ICING_BOUNDARY_FILE does not exist: {self.boundary_file}")
        if self.wire_d <= 0 or self.dt_seconds <= 0 or self.thick_factor <= 0:
            raise ValueError("ICING physical parameters must be positive.")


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
    architecture = "ice_coating_physical_v1"
    version = "v1"

    def __init__(self, settings: IcingSettings | None = None) -> None:
        self.settings = settings or IcingSettings.from_env()
        self.settings.validate()
        self.model = IceCoatingModel(self.settings.wire_d, self.settings.dt_seconds, self.settings.thick_factor)

    @staticmethod
    def validate_input(path: Path) -> None:
        with xr.open_dataset(path) as dataset:
            missing = [name for name in REQUIRED_VARIABLES if name not in dataset.data_vars]
            if missing:
                raise ValueError(f"覆冰输入缺少变量：{', '.join(missing)}")
            for coordinate in ("time", "lat", "lon"):
                if coordinate not in dataset.coords:
                    raise ValueError(f"覆冰输入缺少坐标：{coordinate}")
            if dataset.sizes.get("time") != 24:
                raise ValueError(f"覆冰输入必须恰好包含24个小时，当前为{dataset.sizes.get('time', 0)}。")
            values = dataset["time"].values.astype("datetime64[s]").astype(np.int64)
            if not np.all(np.diff(values) == 3600):
                raise ValueError("覆冰输入 time 必须是连续的逐小时时次。")
            for name in REQUIRED_VARIABLES:
                field = dataset[name]
                if set(field.dims) != {"time", "lat", "lon"}:
                    raise ValueError(f"覆冰变量 {name} 的维度必须为 time、lat、lon，当前为 {field.dims}。")

    def run_task(self, *, data_dir: Path, task_spec: dict[str, Any], run_name: str) -> tuple[Path, dict[str, Any]]:
        input_name = task_spec.get("input_file")
        input_path = Path(data_dir) / str(input_name)
        if not input_path.is_file():
            raise FileNotFoundError("覆冰任务输入文件不存在。")
        self.validate_input(input_path)
        with xr.open_dataset(input_path) as dataset:
            latitudes = np.asarray(dataset["lat"].values, dtype=np.float64)
            longitudes = np.asarray(dataset["lon"].values, dtype=np.float64)
            inputs = [np.asarray(dataset[name].transpose("time", "lat", "lon").values, dtype=np.float64) for name in REQUIRED_VARIABLES]
            valid = np.logical_and.reduce([np.isfinite(value) for value in inputs])
            result = self.model.run_fields(*inputs)
            grid_mask = province_mask(latitudes, longitudes, self.settings.boundary_file)
            ice_type = np.where(valid & grid_mask[None, :, :], result["ice_type"], 0).astype(np.int8)
            increment_mm = np.where(valid & grid_mask[None, :, :], result["increment_m"] * 1000.0, 0.0)
            cumulative_mm = np.cumsum(increment_mm, axis=0)
            times = [np.datetime_as_string(value, unit="s") for value in dataset["time"].values]
            units = {name: str(dataset[name].attrs.get("units", "")) for name in REQUIRED_VARIABLES}

        metadata = {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "model_version": self.version,
            "run_mode": "uploaded_24_hour_weather_fields",
            "input_files": [input_path.name],
            "extent": [float(longitudes.min()), float(latitudes.min()), float(longitudes.max()), float(latitudes.max())],
            "shape": [int(latitudes.size), int(longitudes.size)],
            "unit": "mm",
            "field_info": {
                "name_zh": "累计覆冰厚度",
                "raw_name": "cumulative_ice_thickness_mm",
                "unit": "mm",
                "description": "从首个输入时次开始逐小时累计的覆冰厚度。",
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
                "file_count": 1,
                "time_continuity": "passed",
                "variable_consistency": "passed",
                "valid_grid_percent": round(float(valid.mean() * 100.0), 3),
                "warnings": [],
            },
            "provenance": {
                "source": "用户上传的24小时气象场 NetCDF",
                "input_format": "NetCDF",
            },
            "ice_thickness_semantics": "cumulative_from_first_input_hour",
            "input_variable_units": units,
            "formula": {"source": "IceCoatingModel supplied by user", "cloud_water_pressure_level_hpa": "1000", "wire_d_m": self.settings.wire_d, "step_seconds": self.settings.dt_seconds, "thick_factor": self.settings.thick_factor},
            "statistics": {"province_grid_points": int(grid_mask.sum()), "max_cumulative_ice_thickness_mm": round(float(cumulative_mm.max()), 4)},
            "min_display_thickness_mm": self.settings.min_display_thickness_mm,
        }
        return write_icing_result(
            output_root=self.settings.output_root,
            run_name=run_name,
            times=times,
            latitudes=latitudes,
            longitudes=longitudes,
            province_mask=grid_mask,
            ice_type=ice_type,
            cumulative_mm=cumulative_mm,
            metadata=metadata,
            min_display_thickness_mm=self.settings.min_display_thickness_mm,
        )
