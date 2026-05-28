import cdsapi
from pathlib import Path

client = cdsapi.Client()

output_dir = Path("data_raw")
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "era5land_ugm_test_2025_01.nc"

request = {
    "variable": [
        "2m_dewpoint_temperature",
        "2m_temperature",
        "soil_temperature_level_4",
        "volumetric_soil_water_layer_4",
        "surface_solar_radiation_downwards",
        "surface_pressure",
        "total_precipitation",
    ],
    "year": "2025",
    "month": "01",
    "day": [f"{d:02d}" for d in range(1, 32)],
    "time": [f"{h:02d}:00" for h in range(24)],
    "data_format": "netcdf",
    "download_format": "unarchived",
    "area": [-7.65, 110.25, -7.90, 110.50],
}

client.retrieve(
    "reanalysis-era5-land",
    request,
    str(output_file)
)

print(f"Downloaded: {output_file}")
