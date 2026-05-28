from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

raw_files = sorted(Path("data_raw").glob("era5land_ugm_3vars_*.nc"))

if not raw_files:
    raise FileNotFoundError("No UGM 3-variable NetCDF files found in data_raw/")

output_dir = Path("outputs/maps")
output_dir.mkdir(parents=True, exist_ok=True)

lat_ugm = -7.7707
lon_ugm = 110.3777

print("Files to process:")
for f in raw_files:
    print(f)

ds = xr.open_mfdataset(raw_files, combine="by_coords")
time_coord = "valid_time" if "valid_time" in ds.coords else "time"
ds = ds.sortby(time_coord)

# Unit conversion
ds["temp_c"] = ds["t2m"] - 273.15
ds["pressure_hpa"] = ds["sp"] / 100

# Convert accumulated precipitation to hourly increment
tp_mm = ds["tp"] * 1000

time_index_utc = pd.DatetimeIndex(ds[time_coord].values)
hours_utc = xr.DataArray(
    time_index_utc.hour,
    coords={time_coord: ds[time_coord]},
    dims=[time_coord]
)

tp_diff = tp_mm.diff(dim=time_coord)
tp_diff = tp_diff.reindex({time_coord: tp_mm[time_coord]})

rain_hourly_mm = xr.where(hours_utc == 1, tp_mm, tp_diff)
rain_hourly_mm = rain_hourly_mm.clip(min=0)

ds["rainfall_hourly_mm"] = rain_hourly_mm

# Convert UTC to WIB
ds = ds.assign_coords({
    time_coord: ds[time_coord] + pd.Timedelta(hours=7)
})

# Filter annual study period
start = np.datetime64("2025-04-01T00:00:00")
end = np.datetime64("2026-04-01T00:00:00")

ds_period = ds.where(
    (ds[time_coord] >= start) & (ds[time_coord] < end),
    drop=True
)

if ds_period[time_coord].size == 0:
    raise ValueError("No data found for selected annual period.")

# Annual aggregation
rain_annual = ds_period["rainfall_hourly_mm"].sum(dim=time_coord)
temp_annual = ds_period["temp_c"].mean(dim=time_coord)
pressure_annual = ds_period["pressure_hpa"].mean(dim=time_coord)

label = "2025_04_to_2026_03"

def interpolate_to_fine_grid(data_array, resolution=250):
    lon = data_array["longitude"].values
    lat = data_array["latitude"].values

    lon2d, lat2d = np.meshgrid(lon, lat)
    values = data_array.values

    points = np.column_stack([lon2d.ravel(), lat2d.ravel()])
    vals = values.ravel()

    valid = np.isfinite(vals)
    points = points[valid]
    vals = vals[valid]

    fine_lon = np.linspace(lon.min(), lon.max(), resolution)
    fine_lat = np.linspace(lat.min(), lat.max(), resolution)
    fine_lon2d, fine_lat2d = np.meshgrid(fine_lon, fine_lat)

    fine_values = griddata(points, vals, (fine_lon2d, fine_lat2d), method="cubic")

    nearest_values = griddata(points, vals, (fine_lon2d, fine_lat2d), method="nearest")
    fine_values = np.where(np.isnan(fine_values), nearest_values, fine_values)

    return fine_lon2d, fine_lat2d, fine_values

def plot_annual_map(data_array, title, cbar_label, output_name, levels=15):
    lon2d, lat2d, values = interpolate_to_fine_grid(data_array)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    contour = ax.contourf(
        lon2d,
        lat2d,
        values,
        levels=levels,
        cmap="viridis"
    )

    cbar = plt.colorbar(contour, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label(cbar_label)

    ax.scatter(
        lon_ugm,
        lat_ugm,
        marker="*",
        s=140,
        color="red",
        edgecolor="black",
        linewidth=0.5,
        zorder=5
    )

    ax.text(
        lon_ugm + 0.01,
        lat_ugm + 0.01,
        "UGM",
        fontsize=9,
        weight="bold"
    )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontsize=12, weight="bold")
    ax.grid(True, linewidth=0.3, alpha=0.4)

    note = "ERA5-Land 0.1° grid; interpolated for visualization only"
    ax.text(
        0.01,
        0.01,
        note,
        transform=ax.transAxes,
        fontsize=7,
        alpha=0.75
    )

    plt.tight_layout()
    plt.savefig(output_dir / output_name, dpi=300)
    plt.close()

plot_annual_map(
    rain_annual,
    "Annual Total Rainfall around UGM\nApril 2025 – March 2026",
    "Rainfall (mm/year)",
    f"ugm_annual_rainfall_{label}.png",
    levels=15
)

plot_annual_map(
    temp_annual,
    "Annual Mean 2-m Air Temperature around UGM\nApril 2025 – March 2026",
    "Temperature (°C)",
    f"ugm_annual_temperature_{label}.png",
    levels=15
)

plot_annual_map(
    pressure_annual,
    "Annual Mean Surface Pressure around UGM\nApril 2025 – March 2026",
    "Surface pressure (hPa)",
    f"ugm_annual_pressure_{label}.png",
    levels=15
)

print("Annual maps saved in outputs/maps/")
for f in sorted(output_dir.glob(f"ugm_annual_*_{label}.png")):
    print(f)
