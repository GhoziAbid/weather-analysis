from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import box

# -----------------------------
# Paths
# -----------------------------
raw_files = sorted(Path("data_raw_map").glob("era5land_diy_3vars_2025_*.nc"))

admin1_file = Path("data_admin/idn_adm1.geojson")
admin2_file = Path("data_admin/idn_adm2.geojson")

output_dir = Path("outputs/maps")
output_dir.mkdir(parents=True, exist_ok=True)

if not raw_files:
    raise FileNotFoundError("No NetCDF files found in data_raw_map/")

if not admin1_file.exists() or not admin2_file.exists():
    raise FileNotFoundError("Administrative boundary files not found in data_admin/")

print("Files to process:")
for f in raw_files:
    print(f)

# -----------------------------
# Study location and extent
# -----------------------------
lat_ugm = -7.7707
lon_ugm = 110.3777

# Plot extent for DIY + surroundings
west, east = 109.90, 111.05
south, north = -8.25, -7.35

bbox_geom = box(west, south, east, north)

# -----------------------------
# Open ERA5-Land
# -----------------------------
ds = xr.open_mfdataset(raw_files, combine="by_coords")
time_coord = "valid_time" if "valid_time" in ds.coords else "time"

ds = ds.sortby(time_coord)

# -----------------------------
# Unit conversion
# -----------------------------
ds["temp_c"] = ds["t2m"] - 273.15
ds["pressure_hpa"] = ds["sp"] / 100

# -----------------------------
# Convert accumulated precipitation to hourly increment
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
# Select November 2025 local time
# -----------------------------
target_start = np.datetime64("2025-11-01T00:00:00")
target_end = np.datetime64("2025-12-01T00:00:00")
label = "2025_11"

ds_month = ds.where(
    (ds[time_coord] >= target_start) & (ds[time_coord] < target_end),
    drop=True
)

if ds_month[time_coord].size == 0:
    raise ValueError("No data found for selected month.")

# -----------------------------
# Monthly aggregation
# -----------------------------
temp_map = ds_month["temp_c"].mean(dim=time_coord)
pressure_map = ds_month["pressure_hpa"].mean(dim=time_coord)
rain_map = ds_month["rainfall_hourly_mm"].sum(dim=time_coord)

lons = ds_month["longitude"].values
lats = ds_month["latitude"].values

# -----------------------------
# Load admin boundaries
# -----------------------------
adm1 = gpd.read_file(admin1_file)
adm2 = gpd.read_file(admin2_file)

# Ensure WGS84
if adm1.crs is None:
    adm1 = adm1.set_crs("EPSG:4326")
else:
    adm1 = adm1.to_crs("EPSG:4326")

if adm2.crs is None:
    adm2 = adm2.set_crs("EPSG:4326")
else:
    adm2 = adm2.to_crs("EPSG:4326")

# Filter DIY if NAME_1 exists; otherwise use bbox
if "NAME_1" in adm1.columns:
    adm1_diy = adm1[adm1["NAME_1"].str.contains("Yogyakarta", case=False, na=False)]
else:
    adm1_diy = adm1.cx[west:east, south:north]

if "NAME_1" in adm2.columns:
    adm2_diy = adm2[adm2["NAME_1"].str.contains("Yogyakarta", case=False, na=False)]
else:
    adm2_diy = adm2.cx[west:east, south:north]

# Fallback if filter returns empty
if adm1_diy.empty:
    adm1_diy = adm1.cx[west:east, south:north]

if adm2_diy.empty:
    adm2_diy = adm2.cx[west:east, south:north]

print("ADM1 rows:", len(adm1_diy))
print("ADM2 rows:", len(adm2_diy))

# -----------------------------
# Helper function
# -----------------------------
def plot_admin_map(data_array, title, cbar_label, output_name):
    fig, ax = plt.subplots(figsize=(8, 7))

    mesh = ax.pcolormesh(
        lons,
        lats,
        data_array.values,
        shading="auto"
    )

    cbar = plt.colorbar(mesh, ax=ax)
    cbar.set_label(cbar_label)

    # Administrative boundaries
    adm2_diy.boundary.plot(ax=ax, linewidth=0.7)
    adm1_diy.boundary.plot(ax=ax, linewidth=1.5)

    # UGM point
    ax.scatter(lon_ugm, lat_ugm, marker="*", s=180, zorder=5)
    ax.text(lon_ugm + 0.015, lat_ugm + 0.015, "UGM", fontsize=10)

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)

    ax.grid(True, linewidth=0.3, alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_dir / output_name, dpi=300)
    plt.close()

# -----------------------------
# Create maps
# -----------------------------
plot_admin_map(
    rain_map,
    f"Monthly Total Rainfall around DIY and UGM ({label})",
    "Rainfall (mm)",
    f"diy_admin_map_rainfall_{label}.png"
)

plot_admin_map(
    temp_map,
    f"Monthly Mean Air Temperature around DIY and UGM ({label})",
    "Temperature (°C)",
    f"diy_admin_map_temperature_{label}.png"
)

plot_admin_map(
    pressure_map,
    f"Monthly Mean Surface Pressure around DIY and UGM ({label})",
    "Surface pressure (hPa)",
    f"diy_admin_map_pressure_{label}.png"
)

print("Maps saved in outputs/maps/")
for f in sorted(output_dir.glob(f"diy_admin_map_*_{label}.png")):
    print(f)
