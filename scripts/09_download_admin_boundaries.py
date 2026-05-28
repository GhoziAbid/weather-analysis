from pathlib import Path
import requests

out_dir = Path("data_admin")
out_dir.mkdir(exist_ok=True)

urls = {
    "idn_adm1.geojson": "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IDN_1.json",
    "idn_adm2.geojson": "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IDN_2.json",
}

for filename, url in urls.items():
    out_file = out_dir / filename

    if out_file.exists():
        print(f"Skip existing file: {out_file}")
        continue

    print(f"Downloading {filename}...")
    r = requests.get(url, timeout=120)
    r.raise_for_status()

    out_file.write_bytes(r.content)
    print(f"Saved: {out_file}")

print("Administrative boundaries downloaded.")
