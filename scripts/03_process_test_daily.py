from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

input_file = Path("data_raw/era5land_ugm_test_2025_01.nc")
output_dir = Path("data_processed")
output_dir.mkdir(exist_ok=True)

lat_ugm = -7.7707
lon_ugm = 110.3777

ds = xr.open_dataset(input_file)

# ERA5-Land dari CDS biasanya pakai valid_time
time_coord = "valid_time" if "valid_time" in ds.coords else "time"

# Ambil grid terdekat ke UGM
point = ds.sel(latitude=lat_ugm, longitude=lon_ugm, method="nearest")

print("Selected grid:")
print("Latitude :", float(point.latitude.values))
print("Longitude:", float(point.longitude.values))

# Convert UTC ke WIB
point = point.assign_coords({
    time_coord: point[time_coord] + pd.Timedelta(hours=7)
})

# Konversi satuan
point["temp_c"] = point["t2m"] - 273.15
point["dewpoint_c"] = point["d2m"] - 273.15
point["soil_temp_l4_c"] = point["stl4"] - 273.15
point["pressure_hpa"] = point["sp"] / 100
point["rainfall_mm"] = point["tp"] * 1000
point["solar_mj_m2"] = point["ssrd"] / 1_000_000
point["soil_water_l4_m3m3"] = point["swvl4"]

# Hitung relative humidity dari temperature dan dewpoint
# Magnus formula
temp_c = point["temp_c"]
dew_c = point["dewpoint_c"]

rh = 100 * np.exp(
    (17.625 * dew_c / (243.04 + dew_c)) -
    (17.625 * temp_c / (243.04 + temp_c))
)

point["relative_humidity_percent"] = rh.clip(min=0, max=100)

# Agregasi harian
daily = xr.Dataset()

daily["temp_mean_c"] = point["temp_c"].resample({time_coord: "1D"}).mean()
daily["temp_max_c"] = point["temp_c"].resample({time_coord: "1D"}).max()
daily["temp_min_c"] = point["temp_c"].resample({time_coord: "1D"}).min()

daily["dewpoint_mean_c"] = point["dewpoint_c"].resample({time_coord: "1D"}).mean()
daily["relative_humidity_mean_percent"] = point["relative_humidity_percent"].resample({time_coord: "1D"}).mean()

daily["rainfall_total_mm"] = point["rainfall_mm"].resample({time_coord: "1D"}).sum()
daily["solar_total_mj_m2"] = point["solar_mj_m2"].resample({time_coord: "1D"}).sum()

daily["pressure_mean_hpa"] = point["pressure_hpa"].resample({time_coord: "1D"}).mean()
daily["pressure_max_hpa"] = point["pressure_hpa"].resample({time_coord: "1D"}).max()
daily["pressure_min_hpa"] = point["pressure_hpa"].resample({time_coord: "1D"}).min()

daily["soil_temp_l4_mean_c"] = point["soil_temp_l4_c"].resample({time_coord: "1D"}).mean()
daily["soil_water_l4_mean_m3m3"] = point["soil_water_l4_m3m3"].resample({time_coord: "1D"}).mean()

df = daily.to_dataframe().reset_index()

# Rename kolom waktu supaya rapi
df = df.rename(columns={time_coord: "date"})

output_file = output_dir / "ugm_era5land_daily_test_2025_01.csv"
df.to_csv(output_file, index=False)

print("\nPreview:")
print(df.head())
print("\nSaved:", output_file)
