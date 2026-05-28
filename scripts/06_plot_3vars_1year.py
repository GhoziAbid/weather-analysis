from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

output_dir = Path("outputs/figures")
output_dir.mkdir(parents=True, exist_ok=True)

monthly_file = Path("outputs/tables/ugm_era5land_3vars_monthly_2025_04_to_2026_03.csv")
df = pd.read_csv(monthly_file)

df["period"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)

# Rainfall plot
plt.figure(figsize=(10, 5))
plt.bar(df["period"], df["rainfall_total_mm"])
plt.xticks(rotation=45, ha="right")
plt.ylabel("Monthly rainfall (mm)")
plt.xlabel("Month")
plt.title("Monthly Rainfall around UGM from ERA5-Land")
plt.tight_layout()
plt.savefig(output_dir / "monthly_rainfall_ugm_2025_04_to_2026_03.png", dpi=300)
plt.close()

# Temperature plot
plt.figure(figsize=(10, 5))
plt.plot(df["period"], df["temp_mean_c"], marker="o", label="Mean")
plt.plot(df["period"], df["temp_max_c"], marker="o", label="Max")
plt.plot(df["period"], df["temp_min_c"], marker="o", label="Min")
plt.xticks(rotation=45, ha="right")
plt.ylabel("Temperature (°C)")
plt.xlabel("Month")
plt.title("Monthly Air Temperature around UGM from ERA5-Land")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "monthly_temperature_ugm_2025_04_to_2026_03.png", dpi=300)
plt.close()

# Pressure plot
plt.figure(figsize=(10, 5))
plt.plot(df["period"], df["pressure_mean_hpa"], marker="o")
plt.xticks(rotation=45, ha="right")
plt.ylabel("Surface pressure (hPa)")
plt.xlabel("Month")
plt.title("Monthly Surface Pressure around UGM from ERA5-Land")
plt.tight_layout()
plt.savefig(output_dir / "monthly_pressure_ugm_2025_04_to_2026_03.png", dpi=300)
plt.close()

print("Figures saved to outputs/figures/")
