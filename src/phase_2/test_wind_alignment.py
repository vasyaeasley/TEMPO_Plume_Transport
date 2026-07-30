import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import json

# 1. Load static geometry and station metadata
dist_matrix = np.load("data/distance_matrix.npy")
bear_matrix = np.load("data/bearing_matrix.npy")
with open("data/node_coordinates.json", "r") as f:
    node_coords = json.load(f)

station_ids = [node_coords[str(i)]["station_id"] for i in range(len(node_coords))]

# 2. Load master dataset feature matrix
data_path = "data/processed/epa_point_dataset_14months_20features.npz"
with np.load(data_path, allow_pickle=True) as data:
    X_train = data["X_train"]
    groups_train = data["groups_train"]

# Feature indices from your earlier inspection:
# Index 2 = u10, Index 3 = v10, Index 5 = blh, Index 7 = elev
idx_u10, idx_v10, idx_blh, idx_elev = 2, 3, 5, 7

def compute_dynamic_edges(source_idx, u10, v10, blh, elev_source, all_elevs, max_dist_km=100.0, max_angle_deg=45.0):
    """
    Computes directed edge weights from source_idx to all other nodes based on wind and terrain.
    """
    # Convert u10 (East) and v10 (North) to compass direction blowing TOWARDS (0°=N, 90°=E)
    wind_dir_rad = np.arctan2(u10, v10)
    wind_dir_deg = (np.degrees(wind_dir_rad) + 360.0) % 360.0
    wind_speed = np.sqrt(u10**2 + v10**2)
    
    # Get static distances and bearings from source to all neighbors
    dists = dist_matrix[source_idx]
    bearings = bear_matrix[source_idx]
    
    # Calculate angular alignment difference (wrapped to 0-180 degrees)
    angle_diff = np.abs(bearings - wind_dir_deg)
    angle_diff = np.minimum(angle_diff, 360.0 - angle_diff)
    
    # Calculate elevation climb required to reach neighbor
    elev_climb = np.maximum(0.0, all_elevs - elev_source)
    
    # Apply physical gatekeeper conditions:
    # 1. Not a self-loop (dist > 0)
    # 2. Within advective range (dist <= max_dist_km)
    # 3. Wind aligns with city bearing (angle_diff <= max_angle_deg)
    # 4. Boundary layer ceiling clears the terrain barrier (blh >= elev_climb)
    valid_mask = (dists > 0) & (dists <= max_dist_km) & (angle_diff <= max_angle_deg) & (blh >= elev_climb)
    
    # Compute edge weight: strongest when wind aligns perfectly and distance is short
    weights = np.zeros_like(dists)
    weights[valid_mask] = np.cos(np.radians(angle_diff[valid_mask])) * (1.0 - (dists[valid_mask] / max_dist_km))
    
    return weights, wind_dir_deg, wind_speed, valid_mask

# 3. Dynamically pick the first available active Station ID in our training set (Station 2 in Alameda County)
source_node = int(np.unique(groups_train)[0])
print(f"--- Dynamic Wind Graph Simulation for Station {source_node} ({station_ids[source_node]}) ---")

# Extract approximate elevation for all nodes from dataset averages
num_nodes = len(node_coords)
node_elevations = np.zeros(num_nodes)
for i in range(num_nodes):
    rows = X_train[groups_train == i]
    if len(rows) > 0:
        node_elevations[i] = rows[0, idx_elev]

# Find all training rows belonging to our selected station
station_rows = X_train[groups_train == source_node]

# Test on two distinct weather rows (Row 0 and Row 500)
for test_run, row_idx in enumerate([0, min(500, len(station_rows) - 1)]):
    row = station_rows[row_idx]
    u, v, blh_val, elev_val = row[idx_u10], row[idx_v10], row[idx_blh], row[idx_elev]
    
    weights, w_dir, w_spd, mask = compute_dynamic_edges(source_node, u, v, blh_val, elev_val, node_elevations)
    
    print(f"\n[Simulation Hour {test_run + 1}] Wind Speed: {w_spd:.2f} m/s | Wind Blowing Toward: {w_dir:.1f}° | Mixing Ceiling (BLH): {blh_val:.1f}m")
    print(f"{'Target Station':<15} | {'Dist (km)':<10} | {'Bearing':<10} | {'Angle Diff':<12} | {'Edge Weight':<12} | {'Status'}")
    print("-" * 75)
    
    # Print out neighbors within 100 km to see which gates opened or closed
    nearby_nodes = np.where((dist_matrix[source_node] > 0) & (dist_matrix[source_node] <= 100.0))[0]
    for n in sorted(nearby_nodes, key=lambda x: dist_matrix[source_node, x])[:6]:
        dist_val = dist_matrix[source_node, n]
        bear_val = bear_matrix[source_node, n]
        diff_val = np.min([np.abs(bear_val - w_dir), 360.0 - np.abs(bear_val - w_dir)])
        w_val = weights[n]
        status = "🟢 OPEN (Plume Advecting)" if mask[n] else "🔴 CLOSED (Blocked/Wrong Dir)"
        print(f"{station_ids[n]:<15} | {dist_val:<10.2f} | {bear_val:<10.1f}° | {diff_val:<12.1f}° | {w_val:<12.4f} | {status}")