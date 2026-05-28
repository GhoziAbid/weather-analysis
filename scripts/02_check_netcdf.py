from pathlib import Path
import xarray as xr

file_path = Path("data_raw/era5land_ugm_test_2025_01.nc")

if not file_path.exists():
    raise FileNotFoundError(f"File not found: {file_path}")

ds = xr.open_dataset(file_path)

print(ds)

print("\nVariables:")
print(list(ds.data_vars))

print("\nCoordinates:")
print(list(ds.coords))
