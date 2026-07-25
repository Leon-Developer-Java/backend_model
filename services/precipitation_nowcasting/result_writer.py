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


def _intensity_label(value: float) -> str:
    if value < 5.0:
        return "无明显回波"
    if value < 20.0:
        return "弱回波"
    if value < 35.0:
        return "中等回波"
    if value < 50.0:
        return "较强回波"
    return "强回波"


def build_business_summaries(
    prediction_dbz: np.ndarray,
    *,
    reference_dbz: np.ndarray | None = None,
    min_visible_dbz: float = MIN_VISIBLE_DBZ,
) -> list[dict[str, Any]]:
    """Translate forecast grids into stable, non-evaluation display summaries."""
    predictions = np.asarray(prediction_dbz, dtype=np.float32)
    previous = None if reference_dbz is None else np.asarray(reference_dbz, dtype=np.float32)
    summaries: list[dict[str, Any]] = []

    for frame in predictions:
        visible = np.isfinite(frame) & (frame >= float(min_visible_dbz))
        visible_values = frame[visible]
        coverage = float(visible.mean() * 100.0)
        strong_coverage = float((np.isfinite(frame) & (frame >= 40.0)).mean() * 100.0)
        maximum = float(np.nanmax(frame)) if np.isfinite(frame).any() else 0.0
        representative = float(np.percentile(visible_values, 90)) if visible_values.size else 0.0

        previous_coverage = None
        previous_representative = None
        if previous is not None:
            previous_visible = np.isfinite(previous) & (previous >= float(min_visible_dbz))
            previous_values = previous[previous_visible]
            previous_coverage = float(previous_visible.mean() * 100.0)
            previous_representative = float(np.percentile(previous_values, 90)) if previous_values.size else 0.0

        coverage_change = None if previous_coverage is None else coverage - previous_coverage
        intensity_change = None if previous_representative is None else representative - previous_representative
        if coverage_change is None or abs(coverage_change) < 1.0:
            coverage_trend = "stable"
            coverage_text = "基本稳定"
        elif coverage_change > 0:
            coverage_trend = "up"
            coverage_text = "范围扩大"
        else:
            coverage_trend = "down"
            coverage_text = "范围缩小"

        if intensity_change is None or abs(intensity_change) < 3.0:
            intensity_trend = "stable"
            intensity_text = "强度稳定"
        elif intensity_change > 0:
            intensity_trend = "up"
            intensity_text = "有所增强"
        else:
            intensity_trend = "down"
            intensity_text = "有所减弱"

        intensity = _intensity_label(representative)
        if maximum >= 50.0 or strong_coverage >= 1.0:
            severity = "high"
            notices = ["预报范围内存在强回波，请关注局地强降水风险。"]
        elif maximum >= 40.0 or representative >= 35.0:
            severity = "attention"
            notices = ["预报范围内存在较强回波，建议关注后续时次变化。"]
        elif coverage < 0.1:
            severity = "quiet"
            notices = ["当前时次未发现明显降水回波。"]
        else:
            severity = "normal"
            notices = ["当前以弱到中等回波为主。"]

        summaries.append(
            {
                "headline": f"{intensity}，{coverage_text}，{intensity_text}",
                "severity": severity,
                "statistics": {
                    "visible_threshold_dbz": round(float(min_visible_dbz), 3),
                    "representative_dbz": round(representative, 3),
                    "maximum_dbz": round(maximum, 3),
                    "coverage_percent": round(coverage, 3),
                    "strong_echo_percent": round(strong_coverage, 3),
                },
                "items": [
                    {
                        "key": "intensity",
                        "label": "主要回波强度",
                        "value": intensity,
                        "numeric_value": round(representative, 3),
                        "unit": "dBZ",
                        "detail": f"最大 {maximum:.1f} dBZ",
                        "trend": intensity_trend,
                    },
                    {
                        "key": "coverage",
                        "label": "回波网格覆盖",
                        "value": f"{coverage:.1f}%",
                        "numeric_value": round(coverage, 3),
                        "unit": "%",
                        "detail": coverage_text,
                        "trend": coverage_trend,
                    },
                    {
                        "key": "strong_echo",
                        "label": "强回波网格",
                        "value": f"{strong_coverage:.1f}%",
                        "numeric_value": round(strong_coverage, 3),
                        "unit": "%",
                        "detail": "40 dBZ 及以上",
                        "trend": "stable",
                    },
                ],
                "notices": notices,
            }
        )
        previous = frame
    return summaries


def business_chart_series(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    definitions = (
        ("coverage", "回波覆盖率", "%", "#3b82f6"),
        ("intensity", "主要回波强度", "dBZ", "#f59e0b"),
        ("strong_echo", "强回波占比", "%", "#ef4444"),
    )
    result: list[dict[str, Any]] = []
    for key, label, unit, color in definitions:
        values: list[float | None] = []
        for summary in summaries:
            item = next((entry for entry in summary.get("items", []) if entry.get("key") == key), None)
            value = item.get("numeric_value") if item else None
            values.append(float(value) if value is not None else None)
        result.append({"key": key, "label": label, "unit": unit, "color": color, "values": values})
    return result


def write_forecast_result(
    *,
    output_root: Path,
    run_name: str,
    metadata: dict[str, Any],
    input_dbz: np.ndarray,
    prediction_dbz: np.ndarray,
    valid_times: list[str],
    min_visible_dbz: float = MIN_VISIBLE_DBZ,
) -> tuple[Path, dict[str, Any]]:
    run_dir = unique_run_dir(output_root, run_name)
    prediction_dir = run_dir / "prediction"
    prediction_dir.mkdir()

    step_minutes = float(metadata["expected_step_seconds"]) / 60.0
    summaries = build_business_summaries(
        prediction_dbz,
        reference_dbz=input_dbz[-1],
        min_visible_dbz=min_visible_dbz,
    )
    frame_entries: list[dict[str, Any]] = []
    for index, (prediction, valid_time, summary) in enumerate(
        zip(prediction_dbz, valid_times, summaries),
        start=1,
    ):
        prediction_name = f"prediction_{index:03d}.webp"
        save_radar_webp(
            prediction_dir / prediction_name,
            prediction,
            min_visible_dbz=min_visible_dbz,
        )
        frame_entries.append(
            {
                "index": index - 1,
                "lead_minutes": round(index * step_minutes, 3),
                "valid_time": valid_time,
                "prediction_url": f"prediction/{prediction_name}",
                "summary": summary,
            }
        )

    np.savez_compressed(
        run_dir / "input_arrays.npz",
        input_dbz=input_dbz,
        input_times=np.array(metadata["input_times"]),
    )
    np.savez_compressed(
        run_dir / "prediction_arrays.npz",
        prediction_dbz=prediction_dbz,
        forecast_times=np.array(valid_times),
    )
    result = {
        **metadata,
        "status": "succeeded",
        "forecast_times": valid_times,
        "frames": frame_entries,
        "chart_series": business_chart_series(summaries),
        "presentation": {
            "map_layers": [{"key": "prediction", "label": "未来降水预报", "unit": "dBZ"}],
            "chart_title": "未来两小时回波趋势",
            "conclusion_source": "frames[].summary",
        },
        "input_arrays_url": "input_arrays.npz",
        "prediction_arrays_url": "prediction_arrays.npz",
    }
    with (run_dir / "meta.json").open("w", encoding="utf-8") as file:
        json.dump(make_jsonable(result), file, indent=2, ensure_ascii=False)
    return run_dir, result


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
        "chart_series": [
            {
                "key": "mae",
                "label": "平均绝对误差",
                "unit": "dBZ",
                "color": "#3b82f6",
                "values": [row.get("model_mae") for row in metric_rows],
            },
            {
                "key": "rmse",
                "label": "均方根误差",
                "unit": "dBZ",
                "color": "#f59e0b",
                "values": [row.get("model_rmse") for row in metric_rows],
            },
            {
                "key": "csi20",
                "label": "20 dBZ 命中评分",
                "unit": "%",
                "color": "#22c55e",
                "values": [None if row.get("model_csi_20dbz") is None else row["model_csi_20dbz"] * 100.0 for row in metric_rows],
            },
        ],
        "presentation": {
            "map_layers": [
                {"key": "truth", "label": "真实值", "unit": "dBZ"},
                {"key": "prediction", "label": "预测值", "unit": "dBZ"},
            ],
            "chart_title": "误差随预报时效变化",
            "conclusion_source": "metrics_summary",
        },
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
