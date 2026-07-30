import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import numpy as np

# 1. Load our saved 69 node coordinates
coords_path = "data/node_coordinates.json"
print(f"--- 1. Loading Node Coordinates from: {coords_path} ---")
with open(coords_path, "r") as f:
    node_coords = json.load(f)

# Ensure keys are sorted strictly from 0 to 68 so array indices match Group IDs exactly
num_nodes = len(node_coords)
lats = np.zeros(num_nodes)
lons = np.zeros(num_nodes)
station_ids = []

for i in range(num_nodes):
    node = node_coords[str(i)]
    lats[i] = node["lat"]
    lons[i] = node["lon"]
    station_ids.append(node["station_id"])

print(f"Loaded {num_nodes} stations. Generating 69x69 pairwise matrices...")

# 2. Convert coordinates to radians for spherical trigonometry
lat_rad = np.radians(lats)
lon_rad = np.radians(lons)

# 3. Compute the Pairwise Haversine Distance Matrix (in kilometers)
# R is Earth's approximate mean radius in km
R = 6371.0
dlat = lat_rad[:, None] - lat_rad[None, :]
dlon = lon_rad[:, None] - lon_rad[None, :]

a = np.sin(dlat / 2.0)**2 + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0)**2
c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
distance_matrix = R * c

# 4. Compute the Pairwise Forward Azimuth Bearing Matrix (in degrees from North: 0° to 360°)
# Formula: θ = atan2(sin(Δlong)*cos(lat2), cos(lat1)*sin(lat2) − sin(lat1)*cos(lat2)*cos(Δlong))
y = np.sin(dlon) * np.cos(lat_rad[None, :])
x = np.cos(lat_rad[:, None]) * np.sin(lat_rad[None, :]) - np.sin(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.cos(dlon)
bearing_rad = np.arctan2(y, x)
bearing_matrix = (np.degrees(bearing_rad) + 360.0) % 360.0

# Zero out self-loops (distance and bearing from Station A to Station A)
np.fill_diagonal(distance_matrix, 0.0)
np.fill_diagonal(bearing_matrix, 0.0)

# 5. Save matrices for instant loading in PyTorch Geometric
np.save("data/distance_matrix.npy", distance_matrix)
np.save("data/bearing_matrix.npy", bearing_matrix)
print("✅ Saved 'data/distance_matrix.npy' and 'data/bearing_matrix.npy'!")

# 6. Sanity Check: Show nearest downwind/upwind neighbors for Station 0 (Alameda County)
target_idx = 0
print(f"\n--- Sanity Check: Nearest 5 Neighbors to Station {target_idx} ({station_ids[target_idx]}) ---")
print(f"{'Neighbor ID':<12} | {'Distance (km)':<15} | {'Bearing (deg)':<15} | {'Compass Dir'}")
print("-" * 60)

# Get sorted indices by distance (excluding self at index 0)
sorted_neighbors = np.argsort(distance_matrix[target_idx])[1:6]

def get_compass_dir(degrees):
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int((degrees + 22.5) // 45) % 8
    return dirs[idx]

for idx in sorted_neighbors:
    dist = distance_matrix[target_idx, idx]
    bear = bearing_matrix[target_idx, idx]
    cdir = get_compass_dir(bear)
    print(f"{station_ids[idx]:<12} | {dist:<15.2f} | {bear:<15.1f} | {cdir}")