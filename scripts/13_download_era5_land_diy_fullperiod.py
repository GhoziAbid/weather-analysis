import calendar
from pathlib import Path
import cdsapi

client = cdsapi.Client()

output_dir = Path("data_raw_map")
output_dir.mkdir(exist_ok=True)

# Area DIY + buffer
# Format: [North, West, South, East]
area_diy = [-7.35, 109.90, -8.25, 111.05]

variables = [
    "2m_temperature",
    "total_precipitation",
    "surface_pressure",
]

times = [f"{h:02d}:00" for h in range(24)]

# Download Mar 2025 to Mar 2026
year_months = [(2025, 3)]
year_months += [(2025, m) for m in range(4, 13)]
year_months += [(2026, m) for m in range(1, 4)]

for year, month in year_months:
    month_str = f"{month:02d}"
    output_file = output_dir / f"era5land_diy_3vars_{year}_{month_str}.nc"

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
        "area": area_diy,
    }

    print(f"Downloading {year}-{month_str}...")

    client.retrieve(
        "reanalysis-era5-land",
        request,
        str(output_file)
    )

    print(f"Finished: {output_file}")

print("Download completed.")
