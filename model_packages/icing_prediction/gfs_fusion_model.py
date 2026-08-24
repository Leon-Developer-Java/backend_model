#!/usr/bin/env python3
"""Unified semi-physical icing thickness model for GFS-like forecast grids.

The model uses one dynamic accretion equation:
  thickness[t] = thickness[t-1] + growth - melt
Cloud liquid/ice water is used when available; otherwise surface weather
diagnoses the effective liquid-water input to that same equation.

Expected input is an xarray.Dataset with forecast time, latitude and longitude
dimensions. Common GFS/cfgrib names are supported:
  t2m, d2m or r2, u10, v10, tp/apcp/prate, optional clwmr/icmr
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr


logger = logging.getLogger(__name__)

TIME_ALIASES = ("valid_time", "step", "time")
LAT_ALIASES = ("latitude", "lat", "y")
LON_ALIASES = ("longitude", "lon", "x")

T2M_ALIASES = ("t2m", "2t", "TMP_2maboveground", "TMP", "air_temperature")
D2M_ALIASES = ("d2m", "2d", "DPT_2maboveground", "dewpoint", "dew_point")
RH_ALIASES = ("r2", "rh2m", "RH_2maboveground", "relative_humidity")
U10_ALIASES = ("u10", "10u", "UGRD_10maboveground", "u_wind_10m")
V10_ALIASES = ("v10", "10v", "VGRD_10maboveground", "v_wind_10m")
PRECIP_ALIASES = ("tp", "apcp", "APCP_surface", "prate", "PRATE_surface", "precipitation")
CLWC_ALIASES = ("clwc", "clwmr", "cloud_liquid_water")
CIWC_ALIASES = ("ciwc", "icmr", "cloud_ice_water")
VERTICAL_DIM_ALIASES = ("isobaricInhPa", "isobaricInPa", "pressure", "level", "hybrid")


@dataclass(frozen=True)
class IcingConfig:
    wire_diameter_m: float = 0.026
    thick_factor: float = 1.0
    model_cloud_water_accretion_scale: float = 0.01
    max_thickness_mm: float = 100.0
    initial_thickness_mm: float = 0.0
    precip_threshold_mm_h: float = 0.01
    max_growth_rate_mm_h: float = 20.0
    max_dt_hours: float = 6.0
    precip_mode: str = "accumulated"  # accumulated, incremental, rate
    cloud_pressure_min_hpa: float = 850.0
    cloud_pressure_max_hpa: float = 1000.0
    cloud_reduce_method: str = "max"  # max or mean over selected low-level cloud layers
    diagnostic_cloud_lwc_kg_m3: float = 3.63e-5
    diagnostic_precip_lwc_kg_m3: float = 1.452e-4

    # Positive-degree melt model.
    melt_temp_threshold_c: float = 0.0
    melt_temp_coeff_mm_h_c: float = 0.08
    melt_wind_coeff_per_ms: float = 0.05
    melt_rain_coeff_mm_per_mm_c: float = 0.15

    # Physical constants.
    rho_air_kg_m3: float = 1.225
    rho_water_kg_m3: float = 1000.0
    latent_heat_fusion_j_kg: float = 334000.0
    prandtl_air: float = 0.71
    thermal_conductivity_air: float = 0.024
    dynamic_viscosity_air: float = 1.72e-5
    kelvin_offset: float = 273.15


def calculate_gfs_icing_thickness(
    ds: xr.Dataset,
    config: IcingConfig | None = None,
    *,
    initial_thickness_mm: float | np.ndarray | xr.DataArray | None = None,
) -> xr.Dataset:
    """Calculate cumulative icing thickness from a GFS-like forecast dataset."""
    config = config or IcingConfig()
    time_dim, lat_dim, lon_dim = _find_core_dims(ds)

    t2m = _as_core_grid(_require_var(ds, T2M_ALIASES), time_dim, lat_dim, lon_dim)
    u10 = _as_core_grid(_require_var(ds, U10_ALIASES), time_dim, lat_dim, lon_dim).fillna(0.0)
    v10 = _as_core_grid(_require_var(ds, V10_ALIASES), time_dim, lat_dim, lon_dim).fillna(0.0)

    temperature_c = _kelvin_to_celsius(t2m)
    wind_speed = np.sqrt(u10**2 + v10**2).clip(0, 100)
    relative_humidity = _relative_humidity(ds, temperature_c, time_dim, lat_dim, lon_dim)
    dt_hours = _time_step_hours(ds, time_dim, max_dt_hours=config.max_dt_hours)
    precip_rate = _precip_rate_mm_h(ds, time_dim, lat_dim, lon_dim, dt_hours, config)

    supercooled_rain = (precip_rate > config.precip_threshold_mm_h) & (temperature_c <= 0)
    ice_type = _classify_ice_type(temperature_c, relative_humidity, wind_speed, supercooled_rain, precip_rate, config)
    icing_condition = ice_type > 0

    diagnostic_lwc = _diagnostic_liquid_water_content(
        temperature_c,
        relative_humidity,
        precip_rate,
        config,
    )
    model_lwc = _model_liquid_water_content(
        ds,
        temperature_c,
        time_dim,
        lat_dim,
        lon_dim,
        config,
    )
    lwc, lwc_source = _effective_liquid_water_content(model_lwc, diagnostic_lwc)
    growth_rate = _unified_growth_rate(temperature_c, wind_speed, ice_type, lwc, lwc_source, config)

    growth_rate = xr.where(icing_condition, growth_rate, 0).clip(0, config.max_growth_rate_mm_h)
    melt_rate = _melt_rate_mm_h(temperature_c, wind_speed, precip_rate, config)

    initial_grid = _initial_thickness_grid(
        config.initial_thickness_mm if initial_thickness_mm is None else initial_thickness_mm,
        ny=int(t2m.sizes["latitude"]),
        nx=int(t2m.sizes["longitude"]),
        max_thickness_mm=config.max_thickness_mm,
    )
    result_thickness, growth_step, melt_step = _integrate_thickness(
        growth_rate,
        melt_rate,
        dt_hours,
        initial_grid,
        config.max_thickness_mm,
    )

    coords = {
        "valid_time": _valid_time_coord(ds, time_dim),
        "latitude": ds[lat_dim].values,
        "longitude": ds[lon_dim].values,
    }
    dims = ("valid_time", "latitude", "longitude")

    result = xr.Dataset(coords=coords)
    result["icing_thickness"] = xr.DataArray(
        result_thickness,
        dims=dims,
        attrs={
            "long_name": "Cumulative icing thickness",
            "units": "mm",
            "description": "Dynamic cumulative thickness after growth and melt",
        },
    )
    result["icing_growth_mm"] = xr.DataArray(
        growth_step,
        dims=dims,
        attrs={"long_name": "Icing growth per time step", "units": "mm"},
    )
    result["icing_melt_mm"] = xr.DataArray(
        melt_step,
        dims=dims,
        attrs={"long_name": "Icing melt per time step", "units": "mm"},
    )

    _assign_grid(result, "growth_rate_mm_h", growth_rate, "Potential icing growth rate", "mm h-1")
    _assign_grid(result, "melt_rate_mm_h", melt_rate, "Potential melt rate", "mm h-1")
    _assign_grid(result, "ice_type", ice_type.astype(np.int8), "Ice type classification", "1")
    _assign_grid(result, "liquid_water_source", lwc_source.astype(np.int8), "Effective liquid water source", "1")
    _assign_grid(result, "temperature_c", temperature_c, "2m air temperature", "degC")
    _assign_grid(result, "relative_humidity", relative_humidity, "Relative humidity", "%")
    _assign_grid(result, "wind_speed", wind_speed, "10m wind speed", "m s-1")
    _assign_grid(result, "precip_rate_mm_h", precip_rate, "Precipitation rate", "mm h-1")
    _assign_grid(result, "icing_condition", icing_condition.astype(np.int8), "Icing condition flag", "1")
    _assign_grid(result, "liquid_water_content", lwc, "Effective liquid water content used by the unified growth equation", "kg m-3")

    result["ice_type"].attrs.update({
        "flag_values": np.array([0, 1, 2, 3, 4], dtype=np.int8),
        "flag_meanings": "no_ice glaze mixed rime near_freezing_rime_or_wet_snow",
    })
    result["liquid_water_source"].attrs.update({
        "flag_values": np.array([1, 2], dtype=np.int8),
        "flag_meanings": "model_cloud_water diagnosed_from_surface_weather",
    })
    result.attrs.update({
        "model_version": "GFS Unified Semi-Physical Icing Model v2.0",
        "input_source": "GFS-like forecast dataset",
        "ice_thickness_semantics": "net_thickness_from_initial_state",
        "initial_thickness_mm": float(config.initial_thickness_mm),
        "initial_thickness_mm_mean": float(initial_grid.mean()),
        "initial_thickness_mm_max": float(initial_grid.max()),
        "precip_mode": config.precip_mode,
        "max_thickness_mm": float(np.nanmax(result_thickness)) if result_thickness.size else 0.0,
        "total_icing_grid_hours": float(_grid_hours(icing_condition, dt_hours)),
        "growth_equation": "rho_air*lwc*collision_efficiency*accretion_efficiency*wind_speed/rho_ice",
        "cloud_pressure_min_hpa": float(config.cloud_pressure_min_hpa),
        "cloud_pressure_max_hpa": float(config.cloud_pressure_max_hpa),
        "cloud_reduce_method": config.cloud_reduce_method,
        "model_cloud_water_accretion_scale": float(config.model_cloud_water_accretion_scale),
        "diagnostic_cloud_lwc_kg_m3": float(config.diagnostic_cloud_lwc_kg_m3),
        "diagnostic_precip_lwc_kg_m3": float(config.diagnostic_precip_lwc_kg_m3),
        "melt_temp_threshold_c": float(config.melt_temp_threshold_c),
        "melt_temp_coeff_mm_h_c": float(config.melt_temp_coeff_mm_h_c),
        "melt_wind_coeff_per_ms": float(config.melt_wind_coeff_per_ms),
        "melt_rain_coeff_mm_per_mm_c": float(config.melt_rain_coeff_mm_per_mm_c),
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    })
    return result


def _find_core_dims(ds: xr.Dataset) -> tuple[str, str, str]:
    lat_dim = _first_existing(ds.dims, LAT_ALIASES)
    lon_dim = _first_existing(ds.dims, LON_ALIASES)
    time_dim = _first_existing(ds.dims, TIME_ALIASES)
    if lat_dim is None or lon_dim is None:
        raise KeyError("Dataset must include latitude/longitude dimensions or lat/lon dimensions.")
    if time_dim is None:
        raise KeyError("Dataset must include a forecast time dimension: valid_time, time, or step.")
    return time_dim, lat_dim, lon_dim


def _first_existing(names: Iterable[str], aliases: Iterable[str]) -> str | None:
    available = set(names)
    for alias in aliases:
        if alias in available:
            return alias
    lower_lookup = {name.lower(): name for name in available}
    for alias in aliases:
        match = lower_lookup.get(alias.lower())
        if match:
            return match
    return None


def _require_var(ds: xr.Dataset, aliases: Iterable[str]) -> xr.DataArray:
    data = _optional_var(ds, aliases)
    if data is None:
        raise KeyError(f"Dataset missing required variable. Tried: {', '.join(aliases)}")
    return data


def _optional_var(ds: xr.Dataset, aliases: Iterable[str]) -> xr.DataArray | None:
    name = _first_existing(ds.data_vars, aliases)
    if name:
        return ds[name]
    return None


def _as_core_grid(data: xr.DataArray, time_dim: str, lat_dim: str, lon_dim: str) -> xr.DataArray:
    for dim in list(data.dims):
        if dim not in {time_dim, lat_dim, lon_dim} and data.sizes.get(dim) == 1:
            data = data.isel({dim: 0}, drop=True)
    missing = [dim for dim in (time_dim, lat_dim, lon_dim) if dim not in data.dims]
    if missing:
        raise ValueError(f"Variable {data.name!r} is missing dimensions: {', '.join(missing)}")
    data = data.transpose(time_dim, lat_dim, lon_dim)
    if time_dim != "valid_time" and "valid_time" in data.coords and time_dim in data.coords["valid_time"].dims:
        data = data.swap_dims({time_dim: "valid_time"})

    rename_map = {}
    if time_dim in data.dims and time_dim != "valid_time":
        rename_map[time_dim] = "valid_time"
    if lat_dim != "latitude":
        rename_map[lat_dim] = "latitude"
    if lon_dim != "longitude":
        rename_map[lon_dim] = "longitude"
    return data.rename(rename_map) if rename_map else data


def _kelvin_to_celsius(data: xr.DataArray) -> xr.DataArray:
    units = str(data.attrs.get("units", "")).lower()
    if units in {"c", "degc", "degree_celsius", "celsius"}:
        return data.fillna(np.nan)
    return data.fillna(np.nan) - 273.15


def _relative_humidity(
    ds: xr.Dataset,
    temperature_c: xr.DataArray,
    time_dim: str,
    lat_dim: str,
    lon_dim: str,
) -> xr.DataArray:
    rh = _optional_var(ds, RH_ALIASES)
    if rh is not None:
        return _as_core_grid(rh, time_dim, lat_dim, lon_dim).clip(0, 100)

    dewpoint = _optional_var(ds, D2M_ALIASES)
    if dewpoint is None:
        raise KeyError("Dataset needs either dewpoint d2m/2d or relative humidity r2/rh2m.")
    dewpoint_c = _kelvin_to_celsius(_as_core_grid(dewpoint, time_dim, lat_dim, lon_dim))
    es_t = _saturation_vapor_pressure_hpa(temperature_c)
    es_td = _saturation_vapor_pressure_hpa(dewpoint_c)
    return ((es_td / es_t) * 100).clip(0, 100)


def _saturation_vapor_pressure_hpa(temp_c: xr.DataArray) -> xr.DataArray:
    return 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))


def _time_step_hours(ds: xr.Dataset, time_dim: str, max_dt_hours: float) -> np.ndarray:
    values = _valid_time_coord(ds, time_dim)
    if len(values) <= 1:
        return np.array([1.0], dtype=np.float32)

    try:
        stamps = pd.to_datetime(values)
        diffs = np.diff(stamps) / pd.Timedelta(hours=1)
        first = diffs[0] if len(diffs) else 1.0
        hours = np.concatenate([[first], diffs]).astype("float32")
    except Exception:
        hours = np.ones(len(values), dtype="float32")

    hours[~np.isfinite(hours)] = 1.0
    hours = np.clip(hours, 0.0, max_dt_hours)
    hours[hours == 0] = 1.0
    return hours


def _valid_time_coord(ds: xr.Dataset, time_dim: str) -> np.ndarray:
    valid_time = ds.coords.get("valid_time")
    if valid_time is not None and time_dim in valid_time.dims:
        return np.asarray(valid_time.values)
    if time_dim in ds.coords:
        return np.asarray(ds[time_dim].values)
    return np.arange(ds.sizes[time_dim])


def _precip_rate_mm_h(
    ds: xr.Dataset,
    time_dim: str,
    lat_dim: str,
    lon_dim: str,
    dt_hours: np.ndarray,
    config: IcingConfig,
) -> xr.DataArray:
    precip = _optional_var(ds, PRECIP_ALIASES)
    template = _as_core_grid(_require_var(ds, T2M_ALIASES), time_dim, lat_dim, lon_dim)
    if precip is None:
        return xr.zeros_like(template, dtype="float32")

    precip_grid = _as_core_grid(precip, time_dim, lat_dim, lon_dim).fillna(0.0)
    precip_mm = _precip_to_mm(precip_grid)
    mode = config.precip_mode.lower()

    if mode == "rate" or _looks_like_rate(precip_grid):
        rate = _rate_to_mm_h(precip_grid)
    elif mode == "incremental":
        rate = precip_mm / _dt_data_array(precip_mm, dt_hours)
    elif mode == "accumulated":
        rate = _accumulated_to_rate(precip_mm, dt_hours)
    else:
        raise ValueError("precip_mode must be one of: accumulated, incremental, rate")

    return rate.fillna(0.0).clip(0, None)


def _precip_to_mm(precip: xr.DataArray) -> xr.DataArray:
    units = str(precip.attrs.get("units", "")).lower()
    if units in {"m", "meter", "metre"} or " m" == units:
        return precip * 1000.0
    return precip


def _looks_like_rate(precip: xr.DataArray) -> bool:
    units = str(precip.attrs.get("units", "")).lower()
    name = str(precip.name or "").lower()
    return "s-1" in units or "/s" in units or "prate" in name


def _rate_to_mm_h(precip: xr.DataArray) -> xr.DataArray:
    units = str(precip.attrs.get("units", "")).lower()
    if units in {"m s-1", "m/s"}:
        return precip * 1000.0 * 3600.0
    return precip * 3600.0


def _accumulated_to_rate(precip_mm: xr.DataArray, dt_hours: np.ndarray) -> xr.DataArray:
    values = np.asarray(precip_mm.values, dtype="float32")
    diff = np.empty_like(values, dtype="float32")
    diff[0] = values[0]
    diff[1:] = values[1:] - values[:-1]
    diff = np.where(np.isfinite(diff), diff, 0.0)
    diff = np.maximum(diff, 0.0)
    rate = diff / dt_hours.reshape((-1,) + (1,) * (diff.ndim - 1))
    return xr.DataArray(rate, coords=precip_mm.coords, dims=precip_mm.dims)


def _dt_data_array(template: xr.DataArray, dt_hours: np.ndarray) -> xr.DataArray:
    return xr.DataArray(dt_hours, coords={"valid_time": template.valid_time}, dims=("valid_time",))


def _classify_ice_type(
    temperature_c: xr.DataArray,
    rh: xr.DataArray,
    wind_speed: xr.DataArray,
    supercooled_rain: xr.DataArray,
    precip_rate: xr.DataArray,
    config: IcingConfig,
) -> xr.DataArray:
    glaze = (temperature_c >= -2) & (temperature_c <= 0) & supercooled_rain
    mixed = (temperature_c >= -8) & (temperature_c < -2) & ((supercooled_rain) | (rh >= 90)) & (wind_speed >= 2)
    rime = (temperature_c < -2) & (rh >= 85) & (wind_speed >= 2) & ~supercooled_rain
    near = (temperature_c >= -2) & (temperature_c <= 0) & (rh >= 95) & (wind_speed >= 2) & ~supercooled_rain
    wet_snow = (temperature_c > 0) & (temperature_c < 2) & (precip_rate > config.precip_threshold_mm_h)

    ice_type = xr.zeros_like(temperature_c, dtype="int8")
    ice_type = xr.where(rime, 3, ice_type)
    ice_type = xr.where(near | wet_snow, 4, ice_type)
    ice_type = xr.where(mixed, 2, ice_type)
    ice_type = xr.where(glaze, 1, ice_type)
    return ice_type


def _diagnostic_liquid_water_content(
    temperature_c: xr.DataArray,
    rh: xr.DataArray,
    precip_rate: xr.DataArray,
    config: IcingConfig,
) -> xr.DataArray:
    """Diagnose liquid water only when model cloud water is unavailable."""
    cloud_humidity_factor = ((rh - 85.0) / 15.0).clip(0, 1)
    cloud_temperature_factor = ((temperature_c + 12.0) / 4.0).clip(0, 1)
    cloud_lwc = (
        config.diagnostic_cloud_lwc_kg_m3
        * cloud_humidity_factor
        * cloud_temperature_factor
        * (temperature_c <= 0)
    )
    precip_factor = (precip_rate / 0.1).clip(0, 1)
    freezing_rain_temperature_factor = ((temperature_c + 2.0) / 2.0).clip(0, 1) * (temperature_c <= 0)
    wet_snow_temperature_factor = ((2.0 - temperature_c) / 2.0).clip(0, 1) * (temperature_c > 0)
    precip_lwc = (
        config.diagnostic_precip_lwc_kg_m3
        * precip_factor
        * (freezing_rain_temperature_factor + wet_snow_temperature_factor)
    )
    return (cloud_lwc + precip_lwc).clip(0, None)


def _model_liquid_water_content(
    ds: xr.Dataset,
    temperature_c: xr.DataArray,
    time_dim: str,
    lat_dim: str,
    lon_dim: str,
    config: IcingConfig,
) -> xr.DataArray | None:
    ql = _optional_var(ds, CLWC_ALIASES)
    if ql is None:
        return None

    ql_grid = _cloud_mixing_ratio_grid(ql, time_dim, lat_dim, lon_dim, config)
    return _cloud_liquid_water_content(ql_grid, config)


def _effective_liquid_water_content(
    model_lwc: xr.DataArray | None,
    diagnostic_lwc: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    if model_lwc is None:
        return diagnostic_lwc, xr.full_like(diagnostic_lwc, 2, dtype=np.int8)
    source = xr.where(np.isfinite(model_lwc), 1, 2)
    return xr.where(np.isfinite(model_lwc), model_lwc, diagnostic_lwc), source


def _unified_growth_rate(
    temperature_c: xr.DataArray,
    wind_speed: xr.DataArray,
    ice_type: xr.DataArray,
    lwc: xr.DataArray,
    lwc_source: xr.DataArray,
    config: IcingConfig,
) -> xr.DataArray:
    model_cloud_phase_factor = xr.where((temperature_c >= -8) & (temperature_c <= 0), 1.5, 1.0)
    model_cloud_phase_factor = xr.where(temperature_c > 0, 1.2, model_cloud_phase_factor)
    accreting_lwc = xr.where(
        lwc_source == 1,
        lwc * config.model_cloud_water_accretion_scale * model_cloud_phase_factor,
        lwc,
    )
    h_conv = _convective_heat_transfer(wind_speed, config)
    rho_ice = _ice_density(ice_type, temperature_c, wind_speed)
    alpha1 = _collision_efficiency(ice_type, wind_speed, config)
    alpha2 = _freezing_efficiency(temperature_c, h_conv, accreting_lwc, alpha1, wind_speed, ice_type, config)

    denom = xr.where(rho_ice > 0, rho_ice, np.nan)
    rate_m_h = config.rho_air_kg_m3 * accreting_lwc * alpha1 * alpha2 * wind_speed * 3600.0 * config.thick_factor / denom
    rate_mm_h = (rate_m_h * 1000.0).fillna(0.0)
    rate_mm_h = xr.where(ice_type > 0, rate_mm_h, 0).clip(0, config.max_growth_rate_mm_h)
    return rate_mm_h


def _cloud_liquid_water_content(
    ql: xr.DataArray,
    config: IcingConfig,
) -> xr.DataArray:
    """Convert model cloud liquid water to the physical concentration kg m-3."""
    units = str(ql.attrs.get("units", "")).lower().replace(" ", "")
    if units in {"kgm-3", "kg/m3", "kgm**-3", "kgm^-3"}:
        return ql.clip(0, None)
    if units in {"gm-3", "g/m3", "gm**-3", "gm^-3"}:
        return (ql / 1000.0).clip(0, None)
    if units in {"gkg-1", "g/kg", "gkg**-1", "gkg^-1"}:
        return (config.rho_air_kg_m3 * ql / 1000.0).clip(0, None)
    # WRF QCLOUD and GFS CLWMR conventionally use kg kg-1.
    return (config.rho_air_kg_m3 * ql).clip(0, None)


def _cloud_mixing_ratio_grid(
    data: xr.DataArray,
    time_dim: str,
    lat_dim: str,
    lon_dim: str,
    config: IcingConfig,
) -> xr.DataArray:
    """Convert optional 3D/4D GFS cloud mixing ratio fields to core grid.

    GFS CLWMR/ICMR are usually kg kg-1 on pressure or hybrid layers. The icing
    model only needs a near-surface proxy, so we select low pressure levels
    between cloud_pressure_min_hpa and cloud_pressure_max_hpa, then reduce the
    vertical dimension.
    """
    core_dims = {time_dim, lat_dim, lon_dim}
    for dim in list(data.dims):
        if dim not in core_dims and data.sizes.get(dim) == 1:
            data = data.isel({dim: 0}, drop=True)

    extra_dims = [dim for dim in data.dims if dim not in core_dims]

    for dim in extra_dims:
        data = _select_cloud_vertical_slice(data, dim, config)
        method = config.cloud_reduce_method.lower()
        if method == "mean":
            data = data.mean(dim=dim, skipna=True)
        elif method == "max":
            data = data.max(dim=dim, skipna=True)
        else:
            raise ValueError("cloud_reduce_method must be 'max' or 'mean'")

    return _as_core_grid(data, time_dim, lat_dim, lon_dim)


def _select_cloud_vertical_slice(
    data: xr.DataArray,
    dim: str,
    config: IcingConfig,
) -> xr.DataArray:
    coord = data.coords.get(dim)
    if coord is None or coord.ndim != 1 or coord.size <= 1:
        return data

    pressure_hpa = _coord_to_hpa(coord)
    if pressure_hpa is None:
        return data

    lower = min(config.cloud_pressure_min_hpa, config.cloud_pressure_max_hpa)
    upper = max(config.cloud_pressure_min_hpa, config.cloud_pressure_max_hpa)
    mask = (pressure_hpa >= lower) & (pressure_hpa <= upper)
    if bool(mask.any()):
        return data.isel({dim: np.where(mask)[0]})

    nearest_index = int(np.argmin(np.abs(pressure_hpa - upper)))
    return data.isel({dim: [nearest_index]})


def _coord_to_hpa(coord: xr.DataArray) -> np.ndarray | None:
    values = np.asarray(coord.values, dtype="float64")
    if values.ndim != 1 or not np.isfinite(values).any():
        return None

    name = str(coord.name or "").lower()
    units = str(coord.attrs.get("units", "")).lower()
    if "pa" in name and "hpa" not in name:
        return values / 100.0
    if units in {"pa", "pascal", "pascals"}:
        return values / 100.0
    return values


def _convective_heat_transfer(wind_speed: xr.DataArray, config: IcingConfig) -> xr.DataArray:
    nu_air = config.dynamic_viscosity_air / config.rho_air_kg_m3
    reynolds = wind_speed * config.wire_diameter_m / nu_air
    nusselt_low = 0.683 * reynolds**0.466 * config.prandtl_air ** (1.0 / 3.0)
    nusselt_high = 0.193 * reynolds**0.618 * config.prandtl_air ** (1.0 / 3.0)
    nusselt = xr.where(reynolds < 5000, nusselt_low, nusselt_high)
    return (nusselt * config.thermal_conductivity_air / config.wire_diameter_m).clip(0.1, None)


def _ice_density(ice_type: xr.DataArray, temperature_c: xr.DataArray, wind_speed: xr.DataArray) -> xr.DataArray:
    rime_like = (ice_type == 3) | (ice_type == 4)
    glaze_like = (ice_type == 1) | (ice_type == 2)
    rime_density = (200 + 12 * temperature_c + xr.where(wind_speed >= 3, 8 * wind_speed, 24)).clip(100, 400)
    glaze_density = (850 + 200 * (temperature_c + 2) / 2).clip(800, 920)
    density = xr.zeros_like(temperature_c)
    density = xr.where(rime_like, rime_density, density)
    density = xr.where(glaze_like, glaze_density, density)
    return density


def _collision_efficiency(ice_type: xr.DataArray, wind_speed: xr.DataArray, config: IcingConfig) -> xr.DataArray:
    rime_like = (ice_type == 3) | (ice_type == 4)
    glaze_like = (ice_type == 1) | (ice_type == 2)
    droplet_diameter = xr.where(rime_like, 10e-6, 50e-6)
    stokes = (
        config.rho_water_kg_m3
        * droplet_diameter**2
        * wind_speed
        / (18 * config.dynamic_viscosity_air * config.wire_diameter_m)
    )
    alpha = xr.zeros_like(wind_speed)
    alpha = xr.where(rime_like, xr.where(stokes < 0.1, 10 * stokes, 1.0), alpha)
    alpha = xr.where(glaze_like, xr.where(stokes < 0.2, 5 * stokes, 1.0), alpha)
    return alpha.clip(0, 1)


def _freezing_efficiency(
    temperature_c: xr.DataArray,
    h_conv: xr.DataArray,
    lwc: xr.DataArray,
    alpha1: xr.DataArray,
    wind_speed: xr.DataArray,
    ice_type: xr.DataArray,
    config: IcingConfig,
) -> xr.DataArray:
    delta_t = (-temperature_c).clip(0, None)
    q_freeze = lwc * wind_speed * alpha1 * config.latent_heat_fusion_j_kg * delta_t
    q_conv = h_conv * delta_t
    alpha2 = xr.where(q_freeze > 0, q_conv / q_freeze, 0).clip(0, 1)
    alpha2 = xr.where((ice_type == 1) | (ice_type == 2), alpha2 * 1.1, alpha2)
    wet_snow = (ice_type == 4) & (temperature_c > 0) & (temperature_c < 2)
    alpha2 = xr.where(wet_snow, 0.5 * ((2.0 - temperature_c) / 2.0).clip(0, 1), alpha2)
    return alpha2.clip(0, 1)


def _melt_rate_mm_h(
    temperature_c: xr.DataArray,
    wind_speed: xr.DataArray,
    precip_rate: xr.DataArray,
    config: IcingConfig,
) -> xr.DataArray:
    positive_temp = (temperature_c - config.melt_temp_threshold_c).clip(0, None)
    wind_multiplier = 1.0 + config.melt_wind_coeff_per_ms * wind_speed.clip(0, 30)
    temp_wind_melt = config.melt_temp_coeff_mm_h_c * positive_temp * wind_multiplier
    rain_melt = config.melt_rain_coeff_mm_per_mm_c * precip_rate * positive_temp
    return (temp_wind_melt + rain_melt).clip(0, None)


def _integrate_thickness(
    growth_rate: xr.DataArray,
    melt_rate: xr.DataArray,
    dt_hours: np.ndarray,
    initial_thickness_mm: np.ndarray,
    max_thickness_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    growth_values = np.asarray(growth_rate.values, dtype="float32")
    melt_values = np.asarray(melt_rate.values, dtype="float32")
    nt, ny, nx = growth_values.shape

    thickness = np.asarray(initial_thickness_mm, dtype="float32").copy()
    if thickness.shape != (ny, nx):
        raise ValueError("Initial icing thickness grid must match the forecast latitude/longitude shape.")
    result = np.zeros((nt, ny, nx), dtype="float32")
    growth_step = np.zeros_like(result)
    melt_step = np.zeros_like(result)

    for index in range(nt):
        dt = float(dt_hours[index])
        growth = np.nan_to_num(growth_values[index], nan=0.0, posinf=0.0, neginf=0.0) * dt
        potential_melt = np.nan_to_num(melt_values[index], nan=0.0, posinf=0.0, neginf=0.0) * dt
        actual_melt = np.minimum(np.maximum(thickness + growth, 0.0), np.maximum(potential_melt, 0.0))
        thickness = np.clip(thickness + growth - actual_melt, 0.0, max_thickness_mm)

        growth_step[index] = growth
        melt_step[index] = actual_melt
        result[index] = thickness

    return result, growth_step, melt_step


def _initial_thickness_grid(
    initial_thickness_mm: float | np.ndarray | xr.DataArray,
    *,
    ny: int,
    nx: int,
    max_thickness_mm: float,
) -> np.ndarray:
    values = np.asarray(initial_thickness_mm, dtype="float32")
    if values.ndim == 0:
        values = np.full((ny, nx), float(values), dtype="float32")
    elif values.shape != (ny, nx):
        raise ValueError("Initial icing thickness grid must match the forecast latitude/longitude shape.")
    return np.clip(np.nan_to_num(values, nan=0.0, posinf=max_thickness_mm, neginf=0.0), 0.0, max_thickness_mm)


def _assign_grid(result: xr.Dataset, name: str, data: xr.DataArray, long_name: str, units: str) -> None:
    result[name] = data
    result[name].attrs.update({"long_name": long_name, "units": units})


def _grid_hours(condition: xr.DataArray, dt_hours: np.ndarray) -> float:
    values = np.asarray(condition.values, dtype="float32")
    weighted = values * dt_hours.reshape((-1,) + (1,) * (values.ndim - 1))
    return float(np.nansum(weighted))


def open_dataset(path: str | Path, engine: str | None = None) -> xr.Dataset:
    """Open a NetCDF or GRIB file.

    GFS GRIB2 commonly stores 2 m, 10 m and surface fields in separate cfgrib
    hypercubes. For GRIB input this function opens all groups and merges the
    variables needed by the icing model.
    """
    path = Path(path)
    if engine == "cfgrib" or path.suffix.lower() in {".grib", ".grib2", ".grb", ".grb2"}:
        return open_gfs_grib_dataset(path)
    kwargs = {"engine": engine} if engine else {}
    return xr.open_dataset(path, **kwargs)


def open_gfs_grib_dataset(path: str | Path) -> xr.Dataset:
    import cfgrib

    datasets = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
    parts: list[xr.Dataset] = []
    target_names = set(
        T2M_ALIASES
        + D2M_ALIASES
        + RH_ALIASES
        + U10_ALIASES
        + V10_ALIASES
        + PRECIP_ALIASES
        + CLWC_ALIASES
        + CIWC_ALIASES
    )
    for dataset in datasets:
        keep = [name for name in dataset.data_vars if name in target_names]
        if not keep:
            continue
        part = dataset[keep]
        drop_coords = [
            name
            for name, coord in part.coords.items()
            if not coord.dims and name not in {"time", "valid_time"}
        ]
        if drop_coords:
            part = part.reset_coords(drop_coords, drop=True)
        parts.append(part)

    if not parts:
        raise ValueError(f"No icing model variables found in GRIB file: {path}")
    return xr.merge(parts, compat="override")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hybrid GFS icing thickness model.")
    parser.add_argument("input", help="Input NetCDF/GRIB file readable by xarray.")
    parser.add_argument("-o", "--output", default=None, help="Output NetCDF path.")
    parser.add_argument("--engine", default=None, help="xarray engine, for example cfgrib or netcdf4.")
    parser.add_argument("--precip-mode", choices=["accumulated", "incremental", "rate"], default="accumulated")
    parser.add_argument("--wire-diameter", type=float, default=0.026, help="Conductor diameter in meters.")
    parser.add_argument("--max-thickness", type=float, default=100.0, help="Maximum retained ice thickness in mm.")
    parser.add_argument("--initial-thickness", type=float, default=0.0, help="Initial ice thickness in mm.")
    parser.add_argument("--cloud-pressure-min", type=float, default=850.0, help="Lowest cloud layer pressure in hPa.")
    parser.add_argument("--cloud-pressure-max", type=float, default=1000.0, help="Highest cloud layer pressure in hPa.")
    parser.add_argument("--cloud-reduce", choices=["max", "mean"], default="max", help="Vertical reduction for cloud water.")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    config = IcingConfig(
        wire_diameter_m=args.wire_diameter,
        max_thickness_mm=args.max_thickness,
        initial_thickness_mm=args.initial_thickness,
        precip_mode=args.precip_mode,
        cloud_pressure_min_hpa=args.cloud_pressure_min,
        cloud_pressure_max_hpa=args.cloud_pressure_max,
        cloud_reduce_method=args.cloud_reduce,
    )
    ds = open_dataset(args.input, engine=args.engine)
    result = calculate_gfs_icing_thickness(ds, config)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_netcdf(output)
        logger.info("Wrote %s", output)
    else:
        print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
