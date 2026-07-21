"""Download complete historical ERA5 fields for Jilin icing replay.

The output is a single NetCDF with ``t2m``, ``d2m``, ``u10``, ``v10`` and
hourly-incremental ``tp`` from ERA5 single levels. ``clwc`` and ``ciwc`` come
from one selected pressure level and are optional physical-growth inputs.

This script downloads ERA5 *reanalysis* for replay and integration testing.  It
does not download future forecast fields, so its result must not be presented as
an operational forecast.

Before running:
  1. Create a CDS account, accept both ERA5 dataset terms, and configure
     %USERPROFILE%\\.cdsapirc with your personal access token.
  2. Install the project requirements.

Examples:
  python tools/download_era5_icing_sample.py --date 2025-01-01
  python tools/download_era5_icing_sample.py --date 2025-03-01 --days 10
"""

from __future__ import annotations

import argparse
import tempfile
import zipfile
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
        "--days",
        type=int,
        default=1,
        help="Number of consecutive UTC days to download; defaults to 1.",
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


def request_common(target_date: date, days: int) -> dict[str, list[str] | list[float] | str]:
    requested_dates = [target_date + timedelta(days=offset) for offset in range(days)]
    if any(item.year != target_date.year or item.month != target_date.month for item in requested_dates):
        raise ValueError("The requested ERA5 range must stay within one calendar month.")
    return {
        "product_type": ["reanalysis"],
        "year": [f"{target_date:%Y}"],
        "month": [f"{target_date:%m}"],
        "day": [f"{item:%d}" for item in requested_dates],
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


def read_downloaded_dataset(path: Path) -> xr.Dataset:
    """Load CDS output whether it is a NetCDF file or a ZIP of NetCDF parts."""
    if not zipfile.is_zipfile(path):
        with xr.open_dataset(path) as dataset:
            return dataset.load()

    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as temporary:
        members = [entry for entry in archive.namelist() if entry.lower().endswith(".nc")]
        if not members:
            raise ValueError(f"CDS ZIP {path.name!r} does not contain a NetCDF file.")
        datasets: list[xr.Dataset] = []
        for member in members:
            extracted = Path(archive.extract(member, path=temporary))
            with xr.open_dataset(extracted) as dataset:
                datasets.append(dataset.load())
        return xr.merge(datasets, join="exact", compat="equals")


def merge_era5_inputs(
    single_path: Path,
    pressure_path: Path,
    output_path: Path,
    *,
    days: int,
    pressure_level: str,
) -> None:
    """Merge downloaded ERA5 single-level and cloud-water inputs into one replay file."""
    single = read_downloaded_dataset(single_path)
    pressure = read_downloaded_dataset(pressure_path)
    try:
        merged = xr.merge(
            [
                normalized_field(single, "t2m", "t2m"),
                normalized_field(single, "d2m", "d2m"),
                normalized_field(single, "u10", "u10"),
                normalized_field(single, "v10", "v10"),
                normalized_field(single, "tp", "tp"),
                normalized_field(pressure, "clwc", "clwc"),
                normalized_field(pressure, "ciwc", "ciwc"),
            ],
            join="exact",
            compat="equals",
        ).sortby("time")
        merged.attrs.update(
            {
                "title": "Complete ERA5 Jilin icing history replay input",
                "source": "Copernicus Climate Data Store ERA5 reanalysis",
                "time_coverage": f"{days * 24} consecutive hourly reanalysis fields",
                "cloud_water_pressure_level_hpa": pressure_level,
                "tp_semantics": "hourly_incremental",
                "note": "Use the uploaded ERA5 path: tp is the precipitation increment for each hourly record.",
            }
        )
        merged.to_netcdf(output_path)
    finally:
        single.close()
        pressure.close()


def main() -> None:
    args = parse_args()
    try:
        target_date = date.fromisoformat(args.date)
    except ValueError as exc:
        raise SystemExit(f"--date must be YYYY-MM-DD: {args.date!r}") from exc

    if args.days < 1:
        raise SystemExit("--days must be at least 1.")
    end_date = target_date + timedelta(days=args.days - 1)
    if end_date > date.today() - timedelta(days=7):
        raise SystemExit("Choose a historical date: ERA5 reanalysis may not yet be available for recent days.")
    try:
        common = request_common(target_date, args.days)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    date_label = f"{target_date:%Y%m%d}" if args.days == 1 else f"{target_date:%Y%m%d}-{end_date:%Y%m%d}"
    stem = f"era5_icing_full_jilin_{date_label}_{args.pressure_level}hpa"
    single_path = output_dir / f"{stem}_single_levels.zip"
    pressure_path = output_dir / f"{stem}_pressure_levels.nc"
    output_path = output_dir / f"{stem}.nc"

    client = cdsapi.Client()
    client.retrieve(
        "reanalysis-era5-single-levels",
        {
            **common,
            "variable": [
                "2m_temperature",
                "2m_dewpoint_temperature",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "total_precipitation",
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

    merge_era5_inputs(
        single_path,
        pressure_path,
        output_path,
        days=args.days,
        pressure_level=args.pressure_level,
    )

    print(f"Created {output_path}")
    print("Temporary source files were kept for traceability:")
    print(f"  {single_path}")
    print(f"  {pressure_path}")


if __name__ == "__main__":
    main()
