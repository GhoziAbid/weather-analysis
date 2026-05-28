from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from shapely.geometry import Point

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

# -----------------------------
# Study location and extent
# -----------------------------
lat_ugm = -7.7707
lon_ugm = 110.3777

west, east = 109.90, 111.05
south, north = -8.25, -7.35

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
# Convert accumulated rainfall to hourly increment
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
# Select target month
# -----------------------------
target_start = np.datetime64("2025-11-01T00:00:00")
target_end = np.datetime64("2025-12-01T00:00:00")
label = "November 2025"
file_label = "2025_11"

ds_month = ds.where(
    (ds[time_coord] >= target_start) & (ds[time_coord] < target_end),
    drop=True
)

# -----------------------------
# Monthly aggregation
# -----------------------------
temp_map = ds_month["temp_c"].mean(dim=time_coord)
pressure_map = ds_month["pressure_hpa"].mean(dim=time_coord)
rain_map = ds_month["rainfall_hourly_mm"].sum(dim=time_coord)

# -----------------------------
# Load admin boundaries
# -----------------------------
adm1 = gpd.read_file(admin1_file).to_crs("EPSG:4326")
adm2 = gpd.read_file(admin2_file).to_crs("EPSG:4326")

adm1_diy = adm1[adm1["NAME_1"].str.contains("Yogyakarta", case=False, na=False)]
adm2_diy = adm2[adm2["NAME_1"].str.contains("Yogyakarta", case=False, na=False)]

if adm1_diy.empty:
    raise ValueError("DIY boundary not found in ADM1.")
if adm2_diy.empty:
    raise ValueError("DIY boundary not found in ADM2.")

diy_geom = adm1_diy.geometry.union_all()

# -----------------------------
# Interpolation helper
# -----------------------------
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

    fine_values = griddata(
        points,
        vals,
        (fine_lon2d, fine_lat2d),
        method="cubic"
    )

    # Fallback for edge NaNs
    nearest_values = griddata(
        points,
        vals,
        (fine_lon2d, fine_lat2d),
        method="nearest"
    )

    fine_values = np.where(np.isnan(fine_values), nearest_values, fine_values)

    return fine_lon2d, fine_lat2d, fine_values

# -----------------------------
# Mask outside DIY
# -----------------------------
def mask_outside_diy(lon2d, lat2d, values):
    mask = np.zeros(values.shape, dtype=bool)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            pt = Point(float(lon2d[i, j]), float(lat2d[i, j]))
            mask[i, j] = diy_geom.contains(pt)

    return np.where(mask, values, np.nan)

# -----------------------------
# Plot helper
# -----------------------------
def plot_smooth_admin_map(data_array, title, cbar_label, output_name, levels=14):
    lon2d, lat2d, values = interpolate_to_fine_grid(data_array)
    values_masked = mask_outside_diy(lon2d, lat2d, values)

    fig, ax = plt.subplots(figsize=(8.5, 7.2))

    contour = ax.contourf(
        lon2d,
        lat2d,
        values_masked,
        levels=levels,
        cmap="viridis"
    )

    cbar = plt.colorbar(contour, ax=ax, shrink=0.86, pad=0.02)
    cbar.set_label(cbar_label)

    # Admin boundaries
    adm2_diy.boundary.plot(ax=ax, linewidth=0.7, color="black", alpha=0.55)
    adm1_diy.boundary.plot(ax=ax, linewidth=1.4, color="black", alpha=0.9)

    # UGM point
    ax.scatter(
        lon_ugm,
        lat_ugm,
        marker="*",
        s=130,
        color="red",
        edgecolor="black",
        linewidth=0.5,
        zorder=5
    )
    ax.text(
        lon_ugm + 0.015,
        lat_ugm + 0.015,
        "UGM",
        fontsize=9,
        weight="bold",
        color="black"
    )

    ax.set_xlim(110.0, 110.9)
    ax.set_ylim(-8.25, -7.45)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontsize=12, weight="bold")

    ax.grid(True, linewidth=0.3, alpha=0.35)

    note = "ERA5-Land 0.1° grid; interpolated and clipped to DIY for visualization"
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

# -----------------------------
# Create maps
# -----------------------------
plot_smooth_admin_map(
    rain_map,
    f"Monthly Total Rainfall, DIY Region ({label})",
    "Rainfall (mm)",
    f"diy_smooth_rainfall_{file_label}.png",
    levels=15
)

plot_smooth_admin_map(
    temp_map,
    f"Monthly Mean Air Temperature, DIY Region ({label})",
    "Temperature (°C)",
    f"diy_smooth_temperature_{file_label}.png",
    levels=15
)

plot_smooth_admin_map(
    pressure_map,
    f"Monthly Mean Surface Pressure, DIY Region ({label})",
    "Surface pressure (hPa)",
    f"diy_smooth_pressure_{file_label}.png",
    levels=15
)

print("Smooth maps saved in outputs/maps/")
for f in sorted(output_dir.glob(f"diy_smooth_*_{file_label}.png")):
    print(f)
