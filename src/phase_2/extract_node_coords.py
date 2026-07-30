import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path
import netCDF4 as nc
import numpy as np
import json

# 1. Locate the AirNow directory exactly as your old script did
airnow_dir = Path("/mnt/data3/veasl001/TEMPO_Replication/data/raw/epa/AirNow")
if not airnow_dir.exists():
    airnow_dir = Path("/mnt/data3/AirNow")

print(f"--- 1. Scanning AirNow directory: {airnow_dir} ---")
airnow_files = sorted(list(airnow_dir.glob("*.nc")))
if not airnow_files:
    raise FileNotFoundError("No AirNow .nc files found!")

print(f"Found {len(airnow_files)} AirNow files. Reading station coordinates from: {airnow_files[0].name}")

# 2. Extract raw station coordinates
with nc.Dataset(airnow_files[0], "r") as a_ds:
    stn_lats = a_ds.variables["latitude"][:]
    stn_lons = a_ds.variables["longitude"][:]
    stn_ids = [str(sid).strip() for sid in a_ds.variables["site"][:]]

# 3. Apply the exact California bounding box from your TEMPO/ERA5 grid
# California approximate bounds used in standard regional grid processing
lat_min, lat_max = 32.0, 42.5
lon_min, lon_max = -124.5, -114.0

valid_indices = np.where(
    (stn_lats >= lat_min)
    & (stn_lats <= lat_max)
    & (stn_lons >= lon_min)
    & (stn_lons <= lon_max)
)[0]

ca_lats = stn_lats[valid_indices]
ca_lons = stn_lons[valid_indices]
ca_ids = [stn_ids[i] for i in valid_indices]

print(f"Total California monitoring stations isolated: {len(ca_lats)}")

# 4. Load your master dataset to see which Group IDs are actively used
data_path = "data/processed/epa_point_dataset_14months_20features.npz"
with np.load(data_path, allow_pickle=True) as data:
    active_groups = sorted(list(set(data["groups_train"]).union(set(data["groups_test"]))))

print(f"Total active Group IDs in your master dataset: {len(active_groups)}")

# 5. Build our official Graph Node Coordinate Dictionary
node_coords = {}
print("\n--- First 10 Graph Nodes & Their Physical Coordinates ---")
print(f"{'Group ID':<10} | {'Station ID':<15} | {'Latitude':<12} | {'Longitude':<12}")
print("-" * 55)

for gid in active_groups:
    gid_int = int(gid)
    # Map the integer group ID directly to the array index
    if gid_int < len(ca_lats):
        lat = float(ca_lats[gid_int])
        lon = float(ca_lons[gid_int])
        sid = ca_ids[gid_int]
        node_coords[gid_int] = {"station_id": sid, "lat": lat, "lon": lon}
        if gid_int in active_groups[:10]:
            print(f"{gid_int:<10} | {sid:<15} | {lat:<12.6f} | {lon:<12.6f}")

# Save to file so we never have to recalculate this again!
out_file = "data/node_coordinates.json"
with open(out_file, "w") as f:
    json.dump(node_coords, f, indent=4)

print(f"\n✅ Successfully saved {len(node_coords)} node coordinates to '{out_file}'!")