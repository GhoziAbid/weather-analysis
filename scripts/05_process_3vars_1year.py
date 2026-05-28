from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

raw_files = sorted(Path("data_raw").glob("era5land_ugm_3vars_*.nc"))

processed_dir = Path("data_processed")
output_dir = Path("outputs/tables")

processed_dir.mkdir(exist_ok=True)
output_dir.mkdir(parents=True, exist_ok=True)

if not raw_files:
    raise FileNotFoundError("No 3-variable NetCDF files found in data_raw/")

print("Files to process:")
for f in raw_files:
    print(f)

lat_ugm = -7.7707
lon_ugm = 110.3777

ds = xr.open_mfdataset(raw_files, combine="by_coords")
time_coord = "valid_time" if "valid_time" in ds.coords else "time"

# Ambil grid terdekat ke UGM
point = ds.sel(latitude=lat_ugm, longitude=lon_ugm, method="nearest")

selected_lat = float(point.latitude.values)
selected_lon = float(point.longitude.values)

print("\nSelected ERA5-Land grid:")
print("Latitude :", selected_lat)
print("Longitude:", selected_lon)

# Sort time
point = point.sortby(time_coord)

# Konversi satuan untuk suhu dan tekanan
point["temp_c"] = point["t2m"] - 273.15
point["pressure_hpa"] = point["sp"] / 100

# -------------------------------------------------------------------
# IMPORTANT:
# ERA5-Land total precipitation is accumulated.
# Convert accumulated tp to hourly precipitation increment first.
# -------------------------------------------------------------------
tp_mm = point["tp"] * 1000

time_index_utc = pd.DatetimeIndex(point[time_coord].values)
hours_utc = xr.DataArray(
    time_index_utc.hour,
    coords={time_coord: point[time_coord]},
    dims=[time_coord]
)

tp_diff = tp_mm.diff(dim=time_coord)

# Pad diff so it has the same length as tp_mm
tp_diff = tp_diff.reindex({time_coord: tp_mm[time_coord]})

# Logic:
# - at 01 UTC, accumulation restarts, so hourly rainfall = tp at 01
# - at other hours, rainfall increment = difference from previous valid_time
# - clip negative values caused by reset
rain_hourly_mm = xr.where(hours_utc == 1, tp_mm, tp_diff)
rain_hourly_mm = rain_hourly_mm.clip(min=0)

point["rainfall_hourly_mm"] = rain_hourly_mm

# Convert UTC ke WIB setelah rainfall hourly sudah dihitung
point = point.assign_coords({
    time_coord: point[time_coord] + pd.Timedelta(hours=7)
})

# Filter periode lokal: 1 Apr 2025 - 31 Mar 2026
start = np.datetime64("2025-04-01T00:00:00")
end = np.datetime64("2026-04-01T00:00:00")

point = point.where(
    (point[time_coord] >= start) & (point[time_coord] < end),
    drop=True
)

# Agregasi harian
daily = xr.Dataset()

daily["temp_mean_c"] = point["temp_c"].resample({time_coord: "1D"}).mean()
daily["temp_max_c"] = point["temp_c"].resample({time_coord: "1D"}).max()
daily["temp_min_c"] = point["temp_c"].resample({time_coord: "1D"}).min()

daily["rainfall_total_mm"] = point["rainfall_hourly_mm"].resample({time_coord: "1D"}).sum()

daily["pressure_mean_hpa"] = point["pressure_hpa"].resample({time_coord: "1D"}).mean()
daily["pressure_max_hpa"] = point["pressure_hpa"].resample({time_coord: "1D"}).max()
daily["pressure_min_hpa"] = point["pressure_hpa"].resample({time_coord: "1D"}).min()

df_daily = daily.to_dataframe().reset_index()
df_daily = df_daily.rename(columns={time_coord: "date"})

drop_cols = [c for c in ["number", "expver"] if c in df_daily.columns]
if drop_cols:
    df_daily = df_daily.drop(columns=drop_cols)

df_daily["date"] = pd.to_datetime(df_daily["date"])
df_daily["year"] = df_daily["date"].dt.year
df_daily["month"] = df_daily["date"].dt.month
df_daily["day"] = df_daily["date"].dt.day
df_daily["selected_latitude"] = selected_lat
df_daily["selected_longitude"] = selected_lon

daily_csv = processed_dir / "ugm_era5land_3vars_daily_2025_04_to_2026_03.csv"
df_daily.to_csv(daily_csv, index=False)

# Agregasi bulanan
df = df_daily.set_index("date")

monthly = pd.DataFrame()

monthly["rainfall_total_mm"] = df["rainfall_total_mm"].resample("MS").sum()

monthly["temp_mean_c"] = df["temp_mean_c"].resample("MS").mean()
monthly["temp_max_c"] = df["temp_max_c"].resample("MS").max()
monthly["temp_min_c"] = df["temp_min_c"].resample("MS").min()

monthly["pressure_mean_hpa"] = df["pressure_mean_hpa"].resample("MS").mean()
monthly["pressure_max_hpa"] = df["pressure_max_hpa"].resample("MS").max()
monthly["pressure_min_hpa"] = df["pressure_min_hpa"].resample("MS").min()

monthly = monthly.reset_index()
monthly["year"] = monthly["date"].dt.year
monthly["month"] = monthly["date"].dt.month
monthly["selected_latitude"] = selected_lat
monthly["selected_longitude"] = selected_lon

monthly_csv = output_dir / "ugm_era5land_3vars_monthly_2025_04_to_2026_03.csv"
monthly.to_csv(monthly_csv, index=False)

# Ringkasan 1 tahun
period_summary = pd.DataFrame([{
    "period": "2025-04-01 to 2026-03-31",
    "rainfall_total_mm": df_daily["rainfall_total_mm"].sum(),
    "temp_mean_c": df_daily["temp_mean_c"].mean(),
    "temp_max_c": df_daily["temp_max_c"].max(),
    "temp_min_c": df_daily["temp_min_c"].min(),
    "pressure_mean_hpa": df_daily["pressure_mean_hpa"].mean(),
    "pressure_max_hpa": df_daily["pressure_max_hpa"].max(),
    "pressure_min_hpa": df_daily["pressure_min_hpa"].min(),
    "selected_latitude": selected_lat,
    "selected_longitude": selected_lon,
}])

summary_csv = output_dir / "ugm_era5land_3vars_period_summary_2025_04_to_2026_03.csv"
period_summary.to_csv(summary_csv, index=False)

excel_file = output_dir / "ugm_era5land_3vars_climate_summary_2025_04_to_2026_03.xlsx"

with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
    df_daily.to_excel(writer, sheet_name="daily", index=False)
    monthly.to_excel(writer, sheet_name="monthly", index=False)
    period_summary.to_excel(writer, sheet_name="period_summary", index=False)

print("\nSaved outputs:")
print(daily_csv)
print(monthly_csv)
print(summary_csv)
print(excel_file)

print("\nDaily rows:", len(df_daily))
print("Start:", df_daily["date"].min())
print("End:", df_daily["date"].max())

print("\nMonthly rows:", len(monthly))
print(monthly[["year", "month", "rainfall_total_mm", "temp_mean_c", "pressure_mean_hpa"]])

print("\nPeriod summary:")
print(period_summary)
