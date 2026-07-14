"""Download one historical 24-hour ERA5 sample for the Jilin icing prototype.

The output is a single NetCDF with the variable names expected by the supplied
IceCoatingModel: ``t``, ``d2m``, ``u10``, ``clwc`` and ``ciwc``.  ERA5 provides
the first three fields on single levels, while ``clwc`` and ``ciwc`` are pressure
level fields; this prototype uses 1000 hPa for the latter two.

This script downloads ERA5 *reanalysis* for replay and integration testing.  It
does not download future forecast fields, so its result must not be presented as
an operational forecast.

Before running:
  1. Create a CDS account, accept both ERA5 dataset terms, and configure
     %USERPROFILE%\\.cdsapirc with your personal access token.
  2. Install the project requirements.

Example:
  python tools/download_era5_icing_sample.py --date 2025-01-01
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import cdsapi
import xarray as xr


# CDS requests use [north, west, south, east].  This is a small buffer around
# Jilin; the model service will apply the province geometry mask later.
JILIN_REQUEST_AREA = [47.5, 121.0, 40.0, 132.0]
HOURS = [f"{hour:02d}:00" for hour in range(24)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date",
        default="2025-01-01",
        help="UTC date in YYYY-MM-DD format; defaults to a historical winter day.",
    )
    parser.add_argument(
        "--pressure-level",
        default="1000",
        choices=["1000", "975", "950", "925", "900", "850"],
        help="ERA5 pressure level used for CLWC and CIWC; defaults to 1000 hPa.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/icing_samples"),
        help="Directory for temporary downloads and the merged NetCDF.",
    )
    return parser.parse_args()


def request_common(target_date: date) -> dict[str, list[str] | list[float] | str]:
    return {
        "product_type": ["reanalysis"],
        "year": [f"{target_date:%Y}"],
        "month": [f"{target_date:%m}"],
        "day": [f"{target_date:%d}"],
        "time": HOURS,
        "area": JILIN_REQUEST_AREA,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def normalized_field(dataset: xr.Dataset, source: str, target: str) -> xr.DataArray:
    if source not in dataset:
        raise ValueError(f"Downloaded file does not contain {source!r}; found {list(dataset.data_vars)}")
    field = dataset[source].squeeze(drop=True)
    rename: dict[str, str] = {}
    if "valid_time" in field.dims:
        rename["valid_time"] = "time"
    if "latitude" in field.dims:
        rename["latitude"] = "lat"
    if "longitude" in field.dims:
        rename["longitude"] = "lon"
    field = field.rename(rename)
    required_dims = ("time", "lat", "lon")
    if set(field.dims) != set(required_dims):
        raise ValueError(f"{source!r} has unsupported dimensions {field.dims}; expected {required_dims}")
    return field.transpose(*required_dims).rename(target)


def main() -> None:
    args = parse_args()
    try:
        target_date = date.fromisoformat(args.date)
    except ValueError as exc:
        raise SystemExit(f"--date must be YYYY-MM-DD: {args.date!r}") from exc

    if target_date > date.today() - timedelta(days=7):
        raise SystemExit("Choose a historical date: ERA5 reanalysis may not yet be available for recent days.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"era5_icing_jilin_{target_date:%Y%m%d}_{args.pressure_level}hpa"
    single_path = output_dir / f"{stem}_single_levels.nc"
    pressure_path = output_dir / f"{stem}_pressure_levels.nc"
    output_path = output_dir / f"{stem}.nc"

    client = cdsapi.Client()
    common = request_common(target_date)
    client.retrieve(
        "reanalysis-era5-single-levels",
        {
            **common,
            "variable": [
                "2m_temperature",
                "2m_dewpoint_temperature",
                "10m_u_component_of_wind",
            ],
        },
        str(single_path),
    )
    client.retrieve(
        "reanalysis-era5-pressure-levels",
        {
            **common,
            "pressure_level": [args.pressure_level],
            "variable": ["specific_cloud_liquid_water_content", "specific_cloud_ice_water_content"],
        },
        str(pressure_path),
    )

    with xr.open_dataset(single_path) as single, xr.open_dataset(pressure_path) as pressure:
        merged = xr.merge(
            [
                normalized_field(single, "t2m", "t"),
                normalized_field(single, "d2m", "d2m"),
                normalized_field(single, "u10", "u10"),
                normalized_field(pressure, "clwc", "clwc"),
                normalized_field(pressure, "ciwc", "ciwc"),
            ],
            join="exact",
            compat="equals",
        )
        merged.attrs.update(
            {
                "title": "ERA5 Jilin icing prototype input",
                "source": "Copernicus Climate Data Store ERA5 reanalysis",
                "time_coverage": "24 consecutive hourly reanalysis fields",
                "cloud_water_pressure_level_hpa": args.pressure_level,
                "note": "t is sourced from ERA5 2m temperature and renamed for IceCoatingModel compatibility.",
            }
        )
        merged.to_netcdf(output_path)

    print(f"Created {output_path}")
    print("Temporary source files were kept for traceability:")
    print(f"  {single_path}")
    print(f"  {pressure_path}")


if __name__ == "__main__":
    main()
