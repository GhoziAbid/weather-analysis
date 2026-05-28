import calendar
from pathlib import Path
import cdsapi

client = cdsapi.Client()

output_dir = Path("data_raw")
output_dir.mkdir(exist_ok=True)

# Area sekitar UGM / Yogyakarta utara
# Format: [North, West, South, East]
area_ugm = [-7.65, 110.25, -7.90, 110.50]

variables = [
    "2m_temperature",
    "total_precipitation",
    "surface_pressure",
]

times = [f"{h:02d}:00" for h in range(24)]

# Periode analisis lokal: 1 Apr 2025 - 31 Mar 2026
# Kita download Mar 2025 juga untuk boundary UTC -> WIB
year_months = [(2025, 3)]

for month in range(4, 13):
    year_months.append((2025, month))

for month in range(1, 4):
    year_months.append((2026, month))

for year, month in year_months:
    month_str = f"{month:02d}"
    output_file = output_dir / f"era5land_ugm_3vars_{year}_{month_str}.nc"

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

print("Download completed.")
