"""Shared, source-neutral input contract for the icing calculation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


INPUT_CONTRACT_VERSION = "v1"
INPUT_MAPPING_VERSION = "v1"
REQUIRED_FIELDS = ("t2m", "d2m", "u10", "v10", "tp")
CANONICAL_UNITS = {
    "t2m": "K",
    "d2m": "K",
    "u10": "m s-1",
    "v10": "m s-1",
    "tp": "m",
}


@dataclass(frozen=True)
class FieldMapping:
    """A future source profile maps its fields to these canonical names."""

    source_name: str
    canonical_name: str
    unit: str
    precipitation_semantics: str | None = None


def canonical_mapping_template() -> dict[str, FieldMapping]:
    """Load the identity profile used after a source has been normalized."""

    mapping_file = Path(__file__).with_name("input_mapping.json")
    raw = json.loads(mapping_file.read_text(encoding="utf-8"))
    fields = raw["profiles"]["canonical"]["fields"]
    return {
        name: FieldMapping(
            source_name=spec["source_name"],
            canonical_name=name,
            unit=spec["unit"],
            precipitation_semantics=spec.get("precipitation_semantics"),
        )
        for name, spec in fields.items()
    }


def _validate_timeline(dataset: xr.Dataset) -> None:
    if "valid_time" not in dataset.dims:
        raise ValueError("覆冰统一输入缺少 valid_time 时间维度。")
    if "latitude" not in dataset.coords or "longitude" not in dataset.coords:
        raise ValueError("覆冰统一输入缺少 latitude 或 longitude 坐标。")
    times = np.asarray(dataset["valid_time"].values).astype("datetime64[s]").astype(np.int64)
    if times.size < 2 or not np.all(np.diff(times) == 3600):
        raise ValueError("覆冰统一输入必须包含至少2个连续逐小时时次。")


def _fill_isolated_cells(values: np.ndarray) -> tuple[np.ndarray, int]:
    """Fill only interior one-cell holes using all eight same-time neighbours."""

    result = values.copy()
    filled = 0
    for time_index in range(result.shape[0]):
        field = result[time_index]
        missing = ~np.isfinite(field)
        for row, column in zip(*np.where(missing)):
            if row == 0 or column == 0 or row == field.shape[0] - 1 or column == field.shape[1] - 1:
                continue
            neighbours = field[row - 1 : row + 2, column - 1 : column + 2]
            neighbour_values = np.delete(neighbours.reshape(-1), 4)
            if np.isfinite(neighbour_values).all():
                field[row, column] = float(neighbour_values.mean())
                filled += 1
    return result, filled


def apply_input_contract(dataset: xr.Dataset) -> tuple[xr.Dataset, dict[str, Any]]:
    """Validate canonical fields and conservatively repair isolated local gaps.

    A missing full time slice is critical and rejected. Larger or boundary gaps are
    deliberately retained as NaN so downstream products can mask them instead of
    presenting invented icing values.
    """

    _validate_timeline(dataset)
    missing_fields = [name for name in REQUIRED_FIELDS if name not in dataset]
    if missing_fields:
        raise ValueError(f"覆冰统一输入缺少必需变量：{', '.join(missing_fields)}")

    prepared = dataset.copy()
    filled_cells: dict[str, int] = {}
    remaining_cells: dict[str, int] = {}
    for name in REQUIRED_FIELDS:
        field = prepared[name]
        if field.dims != ("valid_time", "latitude", "longitude"):
            raise ValueError(f"覆冰变量 {name} 的维度必须为 valid_time、latitude、longitude。")
        values = np.asarray(field.values, dtype=np.float64)
        if any(not np.isfinite(values[index]).any() for index in range(values.shape[0])):
            raise ValueError(f"覆冰变量 {name} 存在整小时缺失，无法可靠补齐。")
        repaired, filled = _fill_isolated_cells(values)
        replacement = xr.DataArray(repaired, coords=field.coords, dims=field.dims, attrs=field.attrs)
        prepared[name] = replacement
        filled_cells[name] = filled
        remaining_cells[name] = int((~np.isfinite(repaired)).sum())

    valid = np.ones(prepared[REQUIRED_FIELDS[0]].shape, dtype=bool)
    for name in REQUIRED_FIELDS:
        valid &= np.isfinite(np.asarray(prepared[name].values, dtype=np.float64))
    reference = prepared[REQUIRED_FIELDS[0]]
    prepared["icing_input_valid_mask"] = xr.DataArray(
        valid.astype(np.uint8),
        coords=reference.coords,
        dims=reference.dims,
        attrs={"flag_values": [0, 1], "flag_meanings": "masked valid"},
    )
    quality = {
        "input_contract_version": INPUT_CONTRACT_VERSION,
        "input_mapping_version": INPUT_MAPPING_VERSION,
        "missing_value_policy": "same_time_eight_neighbour_for_isolated_interior_cells",
        "filled_grid_cells": filled_cells,
        "masked_grid_cells": int((~valid).sum()),
        "valid_input_grid_percent": round(float(valid.mean() * 100.0), 3),
    }
    prepared.attrs = {
        **prepared.attrs,
        "icing_input_contract_version": INPUT_CONTRACT_VERSION,
        "icing_input_mapping_version": INPUT_MAPPING_VERSION,
        "missing_value_policy": quality["missing_value_policy"],
    }
    return prepared, quality
