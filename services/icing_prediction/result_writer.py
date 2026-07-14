"""Write frontend-ready point results for one icing run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


ICE_TYPE_NAMES = {1: "雨凇", 2: "混合凇", 3: "雾凇", 4: "近冰点雾凇"}
DEFAULT_MIN_DISPLAY_THICKNESS_MM = 0.005


def write_icing_result(
    *,
    output_root: Path,
    run_name: str,
    times: list[str],
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    province_mask: np.ndarray,
    ice_type: np.ndarray,
    cumulative_mm: np.ndarray,
    metadata: dict[str, Any],
    min_display_thickness_mm: float = DEFAULT_MIN_DISPLAY_THICKNESS_MM,
) -> tuple[Path, dict[str, Any]]:
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    points_dir = run_dir / "points"
    points_dir.mkdir()
    frames: list[dict[str, Any]] = []

    for index, valid_time in enumerate(times):
        active = province_mask & (ice_type[index] != 0) & (cumulative_mm[index] > min_display_thickness_mm)
        rows, columns = np.where(active)
        points = [
            {
                "lat": round(float(latitudes[row]), 6),
                "lon": round(float(longitudes[column]), 6),
                "ice_thick_mm": round(float(cumulative_mm[index, row, column]), 4),
                "ice_type": int(ice_type[index, row, column]),
                "ice_type_name": ICE_TYPE_NAMES[int(ice_type[index, row, column])],
            }
            for row, column in zip(rows, columns)
        ]
        point_name = f"{index:03d}.json"
        (points_dir / point_name).write_text(json.dumps(points, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        frames.append({"index": index, "valid_time": valid_time, "points_url": f"points/{point_name}", "point_count": len(points)})

    np.savez_compressed(
        run_dir / "icing_arrays.npz",
        ice_type=ice_type,
        cumulative_ice_thickness_mm=cumulative_mm,
        lat=latitudes,
        lon=longitudes,
        times=np.asarray(times),
    )
    result = {
        **metadata,
        "status": "succeeded",
        "display_mode": "single_point_markers",
        "frames": frames,
        "icing_arrays_url": "icing_arrays.npz",
        "point_style": {"color": "#ef4444", "animation": "pulse", "hover_fields": ["lat", "lon", "ice_thick_mm", "ice_type_name"]},
    }
    (run_dir / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir, result
