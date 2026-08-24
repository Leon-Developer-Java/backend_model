"""Write gridded icing forecast products for map display and downstream use."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from PIL import Image


DEFAULT_MIN_DISPLAY_THICKNESS_MM = 0.1
ICE_TYPE_NAMES = {0: "无新增覆冰", 1: "雨凇", 2: "混合凇", 3: "雾凇", 4: "近冰点雾凇/湿雪"}
ICING_LEVELS = [
    {"value": 0, "name": "无覆冰", "range": "0 mm"},
    {"value": 1, "name": "轻度", "range": "(0, 5] mm"},
    {"value": 2, "name": "中度", "range": "(5, 10] mm"},
    {"value": 3, "name": "重度", "range": "(10, 15) mm"},
    {"value": 4, "name": "严重", "range": "≥15 mm"},
]
ICING_LEVEL_POLICY_VERSION = "v2"
COLORBAR_TICKS = (0.0, 3.0, 6.0, 9.0, 12.0, 15.0)
COLORBAR_COLORS = ("#2563eb", "#06b6d4", "#22c55e", "#facc15", "#f97316", "#dc2626")


def _colorbar() -> dict[str, Any]:
    """Return the fixed continuous thickness scale shared by map and legend."""
    return {
        "unit": "mm",
        "mode": "continuous_thickness",
        "colors": list(COLORBAR_COLORS),
        "ticks": list(COLORBAR_TICKS),
        "min": COLORBAR_TICKS[0],
        "max": COLORBAR_TICKS[-1],
        "scale": "linear",
        "scale_label": "固定范围 0–15+ mm",
        "overflow_label": "15+",
    }


def icing_level(thickness_mm: np.ndarray, min_display_thickness_mm: float = 0.0) -> np.ndarray:
    """Map net ice thickness to the agreed operational icing levels."""
    values = np.nan_to_num(np.asarray(thickness_mm, dtype=np.float64), nan=0.0)
    values = np.where(values > min_display_thickness_mm, values, 0.0)
    return np.select(
        [values <= 0, values <= 5, values <= 10, values < 15],
        [0, 1, 2, 3],
        default=4,
    ).astype(np.uint8)


def _rgb(hex_color: str) -> np.ndarray:
    return np.asarray(tuple(int(hex_color[index : index + 2], 16) for index in (1, 3, 5)), dtype=np.float64)


def _continuous_rgb(values: np.ndarray) -> np.ndarray:
    palette = np.asarray([_rgb(color) for color in COLORBAR_COLORS], dtype=np.float64)
    clipped = np.clip(np.nan_to_num(values, nan=0.0), COLORBAR_TICKS[0], COLORBAR_TICKS[-1]).ravel()
    colors = np.column_stack([
        np.interp(clipped, COLORBAR_TICKS, palette[:, channel])
        for channel in range(3)
    ])
    return colors.reshape((*values.shape, 3)).astype(np.uint8)


def _rgba_image(
    values: np.ndarray,
    active: np.ndarray,
    *,
    latitudes: np.ndarray,
) -> np.ndarray:
    rgba = np.zeros((*values.shape, 4), dtype=np.uint8)
    rgba[..., :3] = _continuous_rgb(values)
    rgba[..., 3] = np.where(active, 220, 0).astype(np.uint8)
    # Web map rasters are north-up; model data may use increasing latitude.
    return np.flipud(rgba) if latitudes.size > 1 and latitudes[0] < latitudes[-1] else rgba


def _write_forecast_netcdf(
    path: Path,
    *,
    times: list[str],
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    province_mask: np.ndarray,
    ice_type: np.ndarray,
    thickness_mm: np.ndarray,
    growth_mm: np.ndarray,
    melt_mm: np.ndarray,
    levels: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    dataset = xr.Dataset(
        {
            "net_ice_thickness_mm": (("valid_time", "latitude", "longitude"), thickness_mm, {"units": "mm", "long_name": "net ice thickness"}),
            "icing_growth_mm": (("valid_time", "latitude", "longitude"), growth_mm, {"units": "mm", "long_name": "hourly icing growth"}),
            "icing_melt_mm": (("valid_time", "latitude", "longitude"), melt_mm, {"units": "mm", "long_name": "hourly ice melt"}),
            "ice_type": (("valid_time", "latitude", "longitude"), ice_type.astype(np.int8), {"flag_values": [0, 1, 2, 3, 4], "flag_meanings": "none glaze mixed rime near_freezing_rime"}),
            "icing_level": (("valid_time", "latitude", "longitude"), levels, {"flag_values": [0, 1, 2, 3, 4], "flag_meanings": "none light moderate severe extreme"}),
            "province_mask": (("latitude", "longitude"), province_mask.astype(np.uint8), {"flag_values": [0, 1], "flag_meanings": "outside_jilin inside_jilin"}),
        },
        coords={
            "valid_time": np.asarray(times, dtype="datetime64[s]"),
            "latitude": latitudes,
            "longitude": longitudes,
        },
        attrs={
            "title": "Jilin 24-hour dynamic icing forecast",
            "Conventions": "CF-1.8",
            "ice_thickness_semantics": "net_thickness_from_initial_state",
            "icing_level_definition": json.dumps(ICING_LEVELS, ensure_ascii=False),
            "icing_level_policy_version": ICING_LEVEL_POLICY_VERSION,
            "source_metadata": json.dumps(metadata, ensure_ascii=False),
        },
    )
    dataset.to_netcdf(path)


def write_icing_result(
    *,
    output_root: Path,
    run_name: str,
    times: list[str],
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    province_mask: np.ndarray,
    ice_type: np.ndarray,
    thickness_mm: np.ndarray,
    metadata: dict[str, Any],
    growth_mm: np.ndarray | None = None,
    melt_mm: np.ndarray | None = None,
    min_display_thickness_mm: float = DEFAULT_MIN_DISPLAY_THICKNESS_MM,
) -> tuple[Path, dict[str, Any]]:
    """Persist a numeric forecast field plus transparent hourly map rasters."""
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    raster_dir = run_dir / "raster"
    raster_dir.mkdir()
    grid_dir = run_dir / "grid"
    grid_dir.mkdir()
    growth = np.zeros_like(thickness_mm) if growth_mm is None else np.asarray(growth_mm, dtype=np.float64)
    melt = np.zeros_like(thickness_mm) if melt_mm is None else np.asarray(melt_mm, dtype=np.float64)
    levels = icing_level(thickness_mm, min_display_thickness_mm)
    colorbar = _colorbar()
    frames: list[dict[str, Any]] = []

    for index, valid_time in enumerate(times):
        active = province_mask & (thickness_mm[index] > min_display_thickness_mm)
        melting = province_mask & (melt[index] > 0.0)
        rows, columns = np.where(active)
        grid_points = [
            {
                "lat": round(float(latitudes[row]), 6),
                "lon": round(float(longitudes[column]), 6),
                "ice_thick_mm": round(float(thickness_mm[index, row, column]), 4),
                "icing_growth_mm": round(float(growth[index, row, column]), 4),
                "icing_melt_mm": round(float(melt[index, row, column]), 4),
                "ice_type": int(ice_type[index, row, column]),
                "ice_type_name": ICE_TYPE_NAMES.get(int(ice_type[index, row, column]), "未知"),
                "icing_level": int(levels[index, row, column]),
            }
            for row, column in zip(rows, columns)
        ]
        grid_name = f"icing_{index:03d}.json"
        (grid_dir / grid_name).write_text(json.dumps(grid_points, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        image = _rgba_image(
            thickness_mm[index],
            active,
            latitudes=latitudes,
        )
        raster_name = f"icing_{index:03d}.webp"
        Image.fromarray(image, mode="RGBA").save(raster_dir / raster_name, format="WEBP", lossless=True)
        counts = {str(level): int(np.count_nonzero((levels[index] == level) & province_mask)) for level in range(5)}
        frames.append(
            {
                "index": index,
                "valid_time": valid_time,
                "raster_url": f"raster/{raster_name}",
                "grid_url": f"grid/{grid_name}",
                "active_grid_cells": int(active.sum()),
                "melting_grid_cells": int(melting.sum()),
                "total_melt_mm": round(float(np.nansum(melt[index][province_mask])), 4),
                "grid_point_count": len(grid_points),
                "max_net_ice_thickness_mm": round(float(np.nanmax(np.where(active, thickness_mm[index], np.nan))), 4) if active.any() else 0.0,
                "level_counts": counts,
            }
        )

    forecast_name = "icing_forecast.nc"
    _write_forecast_netcdf(
        run_dir / forecast_name,
        times=times,
        latitudes=latitudes,
        longitudes=longitudes,
        province_mask=province_mask,
        ice_type=ice_type,
        thickness_mm=thickness_mm,
        growth_mm=growth,
        melt_mm=melt,
        levels=levels,
        metadata=metadata,
    )
    result = {
        **metadata,
        "status": "succeeded",
        "display_mode": "single_raster_layer",
        "frames": frames,
        "icing_forecast_url": forecast_name,
        "colorbar": colorbar,
        "icing_levels": ICING_LEVELS,
        "icing_level_policy_version": ICING_LEVEL_POLICY_VERSION,
        "min_display_thickness_mm": min_display_thickness_mm,
        "raster": {"format": "webp", "transparent": True, "north_up": True},
    }
    (run_dir / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir, result
