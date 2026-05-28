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
days = [f"{d:02d}" for d in range(1, 32)]

requests_to_run = [
    {
        "label": "2025-03-to-2025-12",
        "year": "2025",
        "month": [f"{m:02d}" for m in range(3, 13)],
        "output": "era5land_ugm_2025_03_to_12.nc",
    },
    {
        "label": "2026-01-to-2026-04",
        "year": "2026",
        "month": [f"{m:02d}" for m in range(1, 5)],
        "output": "era5land_ugm_2026_01_to_04.nc",
    },
]

for item in requests_to_run:
    output_file = output_dir / item["output"]

    if output_file.exists():
        print(f"Skip existing file: {output_file}")
        continue

    print(f"Downloading {item['label']}...")

    request = {
        "variable": variables,
        "year": item["year"],
        "month": item["month"],
        "day": days,
        "time": times,
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": area_ugm,
    }

    client.retrieve(
        "reanalysis-era5-land",
        request,
        str(output_file)
    )

    print(f"Finished: {output_file}")

print("Download completed.")
