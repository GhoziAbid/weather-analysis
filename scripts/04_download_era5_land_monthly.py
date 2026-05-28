import calendar
from pathlib import Path
import cdsapi

client = cdsapi.Client()

output_dir = Path("data_raw")
output_dir.mkdir(exist_ok=True)

area_ugm = [-7.65, 110.25, -7.90, 110.50]

variables = [
    "2m_dewpoint_temperature",
    "2m_temperature",
    "soil_temperature_level_4",
    "volumetric_soil_water_layer_4",
    "surface_solar_radiation_downwards",
    "surface_pressure",
    "total_precipitation",
]

times = [f"{h:02d}:00" for h in range(24)]

# Download Dec 2015 to Dec 2025
year_months = [(2015, 12)]
for year in range(2016, 2026):
    for month in range(1, 13):
        year_months.append((year, month))

for year, month in year_months:
    month_str = f"{month:02d}"
    output_file = output_dir / f"era5land_ugm_{year}_{month_str}.nc"

    if output_file.exists():
        print(f"Skip existing file: {output_file}")
        continue

    n_days = calendar.monthrange(year, month)[1]
    days = [f"{d:02d}" for d in range(1, n_days + 1)]

    request = {
        "variable": variables,
        "year": str(year),
        "month": month_str,
        "day": days,
        "time": times,
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": area_ugm,
    }

    print(f"Downloading {year}-{month_str}...")

    client.retrieve(
        "reanalysis-era5-land",
        request,
        str(output_file)
    )

    print(f"Finished: {output_file}")

print("All downloads completed.")
