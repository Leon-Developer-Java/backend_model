"""Write fixed-window nowcast results in a frontend-oriented format."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from model_runtime.nowcast_runtime import RADAR_COLORS, RADAR_THRESHOLDS, make_jsonable


def unique_run_dir(output_root: Path, run_name: str) -> Path:
    candidate = output_root / run_name
    suffix = 2
    while candidate.exists():
        candidate = output_root / f"{run_name}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


MIN_VISIBLE_DBZ = 5.0


def radar_rgba(
    values: np.ndarray,
    valid_mask: np.ndarray | None = None,
    min_visible_dbz: float = MIN_VISIBLE_DBZ,
) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float32), 0.0, 70.0)
    if valid_mask is None:
        valid = np.isfinite(clipped)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != clipped.shape:
            raise ValueError(
                f"Radar valid mask shape {valid.shape} does not match values {clipped.shape}."
            )
    indices = np.digitize(clipped, RADAR_THRESHOLDS[1:], right=False)
    rgb = (RADAR_COLORS[indices] * 255.0).round().astype(np.uint8)
    visible = np.logical_and(valid, clipped >= float(min_visible_dbz))
    alpha = np.where(visible, 235, 0).astype(np.uint8)[..., None]
    return np.concatenate([rgb, alpha], axis=-1)


def save_radar_webp(
    path: Path,
    values: np.ndarray,
    valid_mask: np.ndarray | None = None,
    min_visible_dbz: float = MIN_VISIBLE_DBZ,
) -> None:
    # NetCDF latitude rows increase south -> north; image row zero is displayed
    # at the top, so flip vertically before creating a north-up map texture.
    flipped_mask = None if valid_mask is None else np.flipud(valid_mask)
    rgba = radar_rgba(
        np.flipud(values),
        valid_mask=flipped_mask,
        min_visible_dbz=min_visible_dbz,
    )
    Image.fromarray(rgba).save(path, format="WEBP", lossless=True)


def write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_evaluation_result(
    *,
    output_root: Path,
    run_name: str,
    metadata: dict[str, Any],
    input_dbz: np.ndarray,
    truth_dbz: np.ndarray,
    prediction_dbz: np.ndarray,
    persistence_dbz: np.ndarray,
    metric_rows: list[dict[str, Any]],
    metric_summary: dict[str, Any],
    min_visible_dbz: float = MIN_VISIBLE_DBZ,
) -> tuple[Path, dict[str, Any]]:
    run_dir = unique_run_dir(output_root, run_name)
    truth_dir = run_dir / "truth"
    prediction_dir = run_dir / "prediction"
    truth_dir.mkdir()
    prediction_dir.mkdir()

    frame_entries: list[dict[str, Any]] = []
    valid_times = metadata["target_times"]
    step_minutes = float(metadata["expected_step_seconds"]) / 60.0
    for index, (truth, prediction) in enumerate(zip(truth_dbz, prediction_dbz), start=1):
        truth_name = f"truth_{index:03d}.webp"
        prediction_name = f"prediction_{index:03d}.webp"
        save_radar_webp(
            truth_dir / truth_name,
            truth,
            min_visible_dbz=min_visible_dbz,
        )
        save_radar_webp(
            prediction_dir / prediction_name,
            prediction,
            min_visible_dbz=min_visible_dbz,
        )
        frame_entries.append(
            {
                "index": index - 1,
                "lead_minutes": round(index * step_minutes, 3),
                "valid_time": valid_times[index - 1],
                "truth_url": f"truth/{truth_name}",
                "prediction_url": f"prediction/{prediction_name}",
            }
        )

    np.savez_compressed(
        run_dir / "input_arrays.npz",
        input_dbz=input_dbz,
        input_times=np.array(metadata["input_times"]),
    )
    np.savez_compressed(
        run_dir / "truth_arrays.npz",
        truth_dbz=truth_dbz,
        target_times=np.array(valid_times),
    )
    np.savez_compressed(
        run_dir / "prediction_arrays.npz",
        prediction_dbz=prediction_dbz,
        target_times=np.array(valid_times),
    )
    np.savez_compressed(run_dir / "persistence_arrays.npz", persistence_dbz=persistence_dbz)

    write_metrics_csv(run_dir / "lead_metrics.csv", metric_rows)
    metrics_payload = {
        "summary": metric_summary,
        "per_lead": metric_rows,
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(make_jsonable(metrics_payload), file, indent=2, ensure_ascii=False)

    result = {
        **metadata,
        "status": "succeeded",
        "frames": frame_entries,
        "metrics_url": "metrics.json",
        "lead_metrics_url": "lead_metrics.csv",
        "input_arrays_url": "input_arrays.npz",
        "truth_arrays_url": "truth_arrays.npz",
        "prediction_arrays_url": "prediction_arrays.npz",
        "metrics_summary": metric_summary,
    }
    with (run_dir / "meta.json").open("w", encoding="utf-8") as file:
        json.dump(make_jsonable(result), file, indent=2, ensure_ascii=False)
    return run_dir, result
