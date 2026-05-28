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
raw_files = sorted(Path("data_raw_map").glob("era5land_diy_3vars_*.nc"))
admin1_file = Path("data_admin/idn_adm1.geojson")
admin2_file = Path("data_admin/idn_adm2.geojson")

output_dir = Path("outputs/maps")
output_dir.mkdir(parents=True, exist_ok=True)

if not raw_files:
    raise FileNotFoundError("No NetCDF files found in data_raw_map/")
if not admin1_file.exists() or not admin2_file.exists():
    raise FileNotFoundError("Administrative boundary files not found in data_admin/")

# -----------------------------
# Study location
# -----------------------------
lat_ugm = -7.7707
lon_ugm = 110.3777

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
# Filter annual period
# -----------------------------
target_start = np.datetime64("2025-04-01T00:00:00")
target_end = np.datetime64("2026-04-01T00:00:00")

ds_period = ds.where(
    (ds[time_coord] >= target_start) & (ds[time_coord] < target_end),
    drop=True
)

if ds_period[time_coord].size == 0:
    raise ValueError("No data found for selected annual period.")

# -----------------------------
# Annual aggregation
# -----------------------------
rain_map = ds_period["rainfall_hourly_mm"].sum(dim=time_coord)
temp_map = ds_period["temp_c"].mean(dim=time_coord)
pressure_map = ds_period["pressure_hpa"].mean(dim=time_coord)

# -----------------------------
# Load admin boundaries
# -----------------------------
adm1 = gpd.read_file(admin1_file)
adm2 = gpd.read_file(admin2_file)

if adm1.crs is None:
    adm1 = adm1.set_crs("EPSG:4326")
else:
    adm1 = adm1.to_crs("EPSG:4326")

if adm2.crs is None:
    adm2 = adm2.set_crs("EPSG:4326")
else:
    adm2 = adm2.to_crs("EPSG:4326")

adm1_diy = adm1[adm1["NAME_1"].str.contains("Yogyakarta", case=False, na=False)]
adm2_diy = adm2[adm2["NAME_1"].str.contains("Yogyakarta", case=False, na=False)]

if adm1_diy.empty:
    raise ValueError("DIY boundary not found in ADM1.")
if adm2_diy.empty:
    raise ValueError("DIY boundary not found in ADM2.")

# compatibility for geopandas version
try:
    diy_geom = adm1_diy.geometry.union_all()
except Exception:
    diy_geom = adm1_diy.unary_union

# -----------------------------
# Interpolation helper
# -----------------------------
def interpolate_to_fine_grid(data_array, resolution=250, method="linear"):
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
        method=method
    )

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
def plot_annual_map(
    data_array,
    title,
    cbar_label,
    output_name,
    cmap="viridis",
    interpolation_method="linear",
    levels=15,
    min_clip=None,
    max_clip=None
):
    lon2d, lat2d, values = interpolate_to_fine_grid(
        data_array,
        resolution=250,
        method=interpolation_method
    )

    values_masked = mask_outside_diy(lon2d, lat2d, values)

    if min_clip is not None:
        values_masked = np.where(values_masked < min_clip, min_clip, values_masked)

    if max_clip is not None:
        values_masked = np.where(values_masked > max_clip, max_clip, values_masked)

    vmin = np.nanmin(values_masked)
    vmax = np.nanmax(values_masked)

    contour_levels = np.linspace(vmin, vmax, levels)

    fig, ax = plt.subplots(figsize=(8.6, 7.2))

    contour = ax.contourf(
        lon2d,
        lat2d,
        values_masked,
        levels=contour_levels,
        cmap=cmap,
        extend="neither"
    )

    cbar = plt.colorbar(contour, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label(cbar_label, fontsize=11)

    adm2_diy.boundary.plot(ax=ax, linewidth=0.8, color="black", alpha=0.6)
    adm1_diy.boundary.plot(ax=ax, linewidth=1.5, color="black", alpha=0.95)

    ax.scatter(
        lon_ugm,
        lat_ugm,
        marker="*",
        s=220,
        color="red",
        edgecolor="black",
        linewidth=0.8,
        zorder=5
    )
    ax.text(
        lon_ugm + 0.015,
        lat_ugm + 0.012,
        "UGM",
        fontsize=11,
        weight="bold",
        color="black"
    )

    minx, miny, maxx, maxy = adm1_diy.total_bounds
    ax.set_xlim(minx - 0.05, maxx + 0.05)
    ax.set_ylim(miny - 0.05, maxy + 0.05)

    ax.set_xlabel("Longitude", fontsize=11)
    ax.set_ylabel("Latitude", fontsize=11)
    ax.set_title(title, fontsize=16, weight="bold", pad=10)

    ax.grid(True, linewidth=0.35, alpha=0.35)

    note = "ERA5-Land 0.1° grid; interpolated and clipped to DIY for visualization"
    ax.text(
        0.01,
        0.01,
        note,
        transform=ax.transAxes,
        fontsize=8,
        alpha=0.75
    )

    plt.tight_layout()
    plt.savefig(output_dir / output_name, dpi=300, bbox_inches="tight")
    plt.close()

# -----------------------------
# File label
# -----------------------------
file_label = "2025_04_to_2026_03"

# -----------------------------
# Create maps
# -----------------------------
# Rainfall: linear interpolation + clip minimum to 0
plot_annual_map(
    rain_map,
    "Annual Total Rainfall, DIY Region\nApril 2025 – March 2026",
    "Rainfall (mm/year)",
    f"diy_annual_rainfall_{file_label}_v2.png",
    cmap="YlGnBu",
    interpolation_method="linear",
    levels=16,
    min_clip=0
)

# Temperature: smoother visual, still okay
plot_annual_map(
    temp_map,
    "Annual Mean 2-m Air Temperature, DIY Region\nApril 2025 – March 2026",
    "Temperature (°C)",
    f"diy_annual_temperature_{file_label}_v2.png",
    cmap="RdYlBu_r",
    interpolation_method="cubic",
    levels=16
)

# Pressure: use linear to avoid strong overshoot artifacts
plot_annual_map(
    pressure_map,
    "Annual Mean Surface Pressure, DIY Region\nApril 2025 – March 2026",
    "Surface Pressure (hPa)",
    f"diy_annual_pressure_{file_label}_v2.png",
    cmap="viridis",
    interpolation_method="linear",
    levels=16
)

print("Annual DIY maps saved in outputs/maps/")
for f in sorted(output_dir.glob(f"*{file_label}_v2.png")):
    print(f)
