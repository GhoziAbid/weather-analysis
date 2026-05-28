from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

raw_files = sorted(Path("data_raw").glob("era5land_ugm_3vars_*.nc"))

if not raw_files:
    raise FileNotFoundError("No raw NetCDF files found in data_raw/")

output_dir = Path("outputs/maps")
output_dir.mkdir(parents=True, exist_ok=True)

lat_ugm = -7.7707
lon_ugm = 110.3777

# -----------------------------
# Open multi-file dataset
# -----------------------------
ds = xr.open_mfdataset(raw_files, combine="by_coords")
time_coord = "valid_time" if "valid_time" in ds.coords else "time"

ds = ds.sortby(time_coord)

# -----------------------------
# Unit conversions
# -----------------------------
ds["temp_c"] = ds["t2m"] - 273.15
ds["pressure_hpa"] = ds["sp"] / 100

# -----------------------------
# Handle accumulated rainfall
# -----------------------------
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

# -----------------------------
# Convert UTC to WIB
# -----------------------------
ds = ds.assign_coords({
    time_coord: ds[time_coord] + pd.Timedelta(hours=7)
})

# -----------------------------
# Select one month to map
# Change here if needed
# -----------------------------
target_start = np.datetime64("2025-11-01T00:00:00")
target_end   = np.datetime64("2025-12-01T00:00:00")
label = "2025_11"

ds_month = ds.where(
    (ds[time_coord] >= target_start) & (ds[time_coord] < target_end),
    drop=True
)

if ds_month[time_coord].size == 0:
    raise ValueError("No data found for selected month.")

# -----------------------------
# Aggregate for the month
# -----------------------------
temp_map = ds_month["temp_c"].mean(dim=time_coord)
pressure_map = ds_month["pressure_hpa"].mean(dim=time_coord)
rain_map = ds_month["rainfall_hourly_mm"].sum(dim=time_coord)

lons = ds_month["longitude"].values
lats = ds_month["latitude"].values

# -----------------------------
# Helper plotting function
# -----------------------------
def plot_grid_map(data_array, title, cbar_label, output_name):
    plt.figure(figsize=(7, 6))
    mesh = plt.pcolormesh(
        lons,
        lats,
        data_array.values,
        shading="auto"
    )
    plt.colorbar(mesh, label=cbar_label)

    # Mark UGM
    plt.scatter(lon_ugm, lat_ugm, marker="*", s=150)
    plt.text(lon_ugm + 0.01, lat_ugm + 0.01, "UGM", fontsize=10)

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_dir / output_name, dpi=300)
    plt.close()

# -----------------------------
# Create maps
# -----------------------------
plot_grid_map(
    temp_map,
    f"Monthly Mean Air Temperature around UGM ({label})",
    "Temperature (°C)",
    f"map_temperature_{label}.png"
)

plot_grid_map(
    rain_map,
    f"Monthly Total Rainfall around UGM ({label})",
    "Rainfall (mm)",
    f"map_rainfall_{label}.png"
)

plot_grid_map(
    pressure_map,
    f"Monthly Mean Surface Pressure around UGM ({label})",
    "Pressure (hPa)",
    f"map_pressure_{label}.png"
)

print("Maps saved in outputs/maps/")
print("Created files:")
for f in sorted(output_dir.glob("*.png")):
    print(f)
