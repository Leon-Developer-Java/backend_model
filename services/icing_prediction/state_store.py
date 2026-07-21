"""Persistent operational icing state shared by automatic GFS cycles."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


@dataclass(frozen=True)
class IcingState:
    """A gridded icing state valid at one exact UTC time."""

    thickness_mm: np.ndarray
    valid_time: str
    source_cycle_utc: str | None
    saved_at: str | None


class IcingStateStore:
    """Keep the latest successful automatic forecast as the next-cycle state."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.forecast_path = self.root / "latest_icing_state.nc"
        self.metadata_path = self.root / "latest_icing_state.json"

    def load(
        self,
        *,
        valid_time: np.datetime64,
        latitudes: np.ndarray,
        longitudes: np.ndarray,
    ) -> IcingState | None:
        """Load an exact-time state only when its grid matches the current GFS input."""
        if not self.forecast_path.is_file():
            return None
        with xr.open_dataset(self.forecast_path) as dataset:
            if "ice_thickness_mm" not in dataset or "valid_time" not in dataset.coords:
                return None
            if "latitude" not in dataset.coords or "longitude" not in dataset.coords:
                return None
            stored_latitudes = np.asarray(dataset["latitude"].values, dtype=np.float64)
            stored_longitudes = np.asarray(dataset["longitude"].values, dtype=np.float64)
            if (
                stored_latitudes.shape != latitudes.shape
                or stored_longitudes.shape != longitudes.shape
                or not np.allclose(stored_latitudes, latitudes, rtol=0.0, atol=1e-6)
                or not np.allclose(stored_longitudes, longitudes, rtol=0.0, atol=1e-6)
            ):
                return None

            target = np.asarray(valid_time).astype("datetime64[s]")
            times = np.asarray(dataset["valid_time"].values).astype("datetime64[s]")
            matches = np.flatnonzero(times == target)
            if matches.size != 1:
                return None
            thickness = np.asarray(dataset["ice_thickness_mm"].isel(valid_time=int(matches[0])).values, dtype=np.float32).copy()
            source_cycle = dataset.attrs.get("source_cycle_utc")
            saved_at = dataset.attrs.get("saved_at")

        return IcingState(
            thickness_mm=thickness,
            valid_time=np.datetime_as_string(target, unit="s"),
            source_cycle_utc=str(source_cycle) if source_cycle else None,
            saved_at=str(saved_at) if saved_at else None,
        )

    def save(
        self,
        forecast: xr.Dataset,
        *,
        source_cycle_utc: str,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically replace the carry-over state with one successful forecast."""
        required = ("icing_thickness", "valid_time", "latitude", "longitude")
        missing = [name for name in required if name not in forecast and name not in forecast.coords]
        if missing:
            raise ValueError(f"无法保存覆冰状态，预测场缺少：{', '.join(missing)}")

        thickness = np.asarray(forecast["icing_thickness"].values, dtype=np.float32)
        if thickness.ndim != 3:
            raise ValueError("无法保存覆冰状态，icing_thickness 必须为时间、纬度、经度三维网格。")
        saved_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        state = xr.Dataset(
            {
                "ice_thickness_mm": (
                    ("valid_time", "latitude", "longitude"),
                    thickness,
                    {"units": "mm", "long_name": "operational icing state"},
                )
            },
            coords={
                "valid_time": np.asarray(forecast["valid_time"].values).astype("datetime64[s]"),
                "latitude": np.asarray(forecast["latitude"].values, dtype=np.float64),
                "longitude": np.asarray(forecast["longitude"].values, dtype=np.float64),
            },
            attrs={
                "state_schema_version": 1,
                "source_cycle_utc": source_cycle_utc,
                "saved_at": saved_at,
            },
        )
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.root / "latest_icing_state.tmp.nc"
        temporary.unlink(missing_ok=True)
        try:
            state.to_netcdf(temporary)
            temporary.replace(self.forecast_path)
        finally:
            temporary.unlink(missing_ok=True)

        payload = {
            "state_schema_version": 1,
            "source_cycle_utc": source_cycle_utc,
            "saved_at": saved_at,
            "valid_time_start": np.datetime_as_string(state["valid_time"].values[0], unit="s"),
            "valid_time_end": np.datetime_as_string(state["valid_time"].values[-1], unit="s"),
            "shape": [int(state.sizes["latitude"]), int(state.sizes["longitude"])],
            **(metadata or {}),
        }
        temporary_metadata = self.root / "latest_icing_state.tmp.json"
        temporary_metadata.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_metadata.replace(self.metadata_path)
        return self.forecast_path
