import os
import glob
import pandas as pd
import numpy as np
import torch
import rasterio
from rasterio.merge import merge

# Thread-safety guardrails for headless server execution
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

def compute_topo_masked_edge_index(
    lats: np.ndarray, 
    lons: np.ndarray, 
    dem_mosaic: np.ndarray, 
    transform: rasterio.Affine, 
    h_barrier: float = 650.0, 
    num_samples: int = 150
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes a topography-constrained adjacency matrix using static ray-casting 
    across a stitched DEM array for N aligned node coordinates.
    """
    n_nodes = len(lats)
    mask_matrix = np.zeros((n_nodes, n_nodes), dtype=np.float32)

    inv_transform = ~transform
    
    cols, rows = np.zeros(n_nodes), np.zeros(n_nodes)
    for i, (lat, lon) in enumerate(zip(lats, lons)):
        c, r = inv_transform * (lon, lat)
        cols[i], rows[i] = c, r

    height, width = dem_mosaic.shape
    
    # Line integral (ray-cast) across DEM grid between every node pair (i, j)
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                mask_matrix[i, j] = 1.0
                continue
                
            c_vals = np.linspace(cols[i], cols[j], num_samples)
            r_vals = np.linspace(rows[i], rows[j], num_samples)
            
            c_idx = np.clip(np.round(c_vals).astype(int), 0, width - 1)
            r_idx = np.clip(np.round(r_vals).astype(int), 0, height - 1)
            
            path_elevations = dem_mosaic[r_idx, c_idx]
            e_max = np.max(path_elevations)
            
            # Apply Neumann boundary condition: sever edge if path exceeds barrier height
            mask_matrix[i, j] = 1.0 if e_max <= h_barrier else 0.0

    edge_indices = np.argwhere(mask_matrix > 0)
    edge_index = torch.tensor(edge_indices.T, dtype=torch.long)
    edge_mask = torch.tensor(mask_matrix[edge_indices[:, 0], edge_indices[:, 1]], dtype=torch.float32)

    return edge_index, edge_mask


if __name__ == "__main__":
    print("[INFO] Phase 1: Resolving N-node station indices and coordinates...")
    
    # 1. Extract exact node set from master ML split
    ml_data_path = "data/processed/epa_point_dataset_14months_20features.npz"
    if not os.path.exists(ml_data_path):
        raise FileNotFoundError(f"Missing master ML file at {ml_data_path}")
        
    ml_data = np.load(ml_data_path)
    groups_train = ml_data['groups_train']
    groups_test = ml_data['groups_test']
    
    # Preserve exact unique station identifiers and node sequence
    unique_sites = np.unique(np.concatenate([groups_train, groups_test]))
    n_nodes = len(unique_sites)
    print(f"[INFO] Target graph node count isolated: N = {n_nodes} stations.")

    # 2. Map unique station IDs to raw EPA CSV coordinates
    csv_files = glob.glob("data/raw/epa_from_internet_hourly/*.csv")
    if not csv_files:
        raise FileNotFoundError("No raw EPA hourly CSVs found in data/raw/epa_from_internet_hourly/")

    print(f"[INFO] Parsing {len(csv_files)} raw EPA files for matching node spatial coordinates...")
    site_coord_map = {}
    
    for fp in csv_files:
        header = pd.read_csv(fp, nrows=1)
        lat_cols = [c for c in header.columns if 'lat' in c.lower()]
        lon_cols = [c for c in header.columns if 'lon' in c.lower()]
        site_cols = [c for c in header.columns if 'site' in c.lower() or 'aqs' in c.lower()]
        
        if not lat_cols or not lon_cols or not site_cols:
            continue
            
        df = pd.read_csv(fp, usecols=[site_cols[0], lat_cols[0], lon_cols[0]]).dropna().drop_duplicates()
        
        for _, row in df.iterrows():
            s_id = row[site_cols[0]]
            if s_id in unique_sites and s_id not in site_coord_map:
                site_coord_map[s_id] = (float(row[lat_cols[0]]), float(row[lon_cols[0]]))
                
        if len(site_coord_map) == n_nodes:
            break

    # Construct ordered coordinate arrays matching unique_sites indexing [0 ... N-1]
    lats, lons = [], []
    missing_count = 0
    
    # Fallback to mean basin coordinates if a station ID is unmapped in the sample CSV header
    default_lat, default_lon = 34.0522, -118.2437
    
    for site in unique_sites:
        if site in site_coord_map:
            lat, lon = site_coord_map[site]
            lats.append(lat)
            lons.append(lon)
        else:
            missing_count += 1
            lats.append(default_lat)
            lons.append(default_lon)

    lats = np.array(lats, dtype=np.float32)
    lons = np.array(lons, dtype=np.float32)
    
    if missing_count > 0:
        print(f"[WARN] {missing_count}/{n_nodes} stations lacked explicit raw ID matches. Assigned local centroid.")
        
    # Save ordered N-node coordinates
    out_dir = "data/processed"
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "station_coords_aligned.npz"), lats=lats, lons=lons, site_ids=unique_sites)
    print(f"[SUCCESS] Aligned N={n_nodes} node coordinates saved to data/processed/station_coords_aligned.npz")

    # 3. Filter and mosaic SoCal DEM tiles
    dem_files = glob.glob("data/raw/usgs/*.tif")
    if not dem_files:
        raise FileNotFoundError("No USGS DEM tiles (.tif) found in data/raw/usgs/")

    buffer = 0.25
    domain_lon_min, domain_lon_max = lons.min() - buffer, lons.max() + buffer
    domain_lat_min, domain_lat_max = lats.min() - buffer, lats.max() + buffer

    src_files_to_mosaic = []
    print(f"[INFO] Filtering {len(dem_files)} DEM tiles for bounding box intersection...")
    
    for fp in dem_files:
        with rasterio.open(fp) as src:
            b = src.bounds
            is_overlapping = not (
                b.right < domain_lon_min or 
                b.left > domain_lon_max or 
                b.top < domain_lat_min or 
                b.bottom > domain_lat_max
            )
            if is_overlapping:
                src_files_to_mosaic.append(rasterio.open(fp))

    print(f"[INFO] Mosaicing {len(src_files_to_mosaic)} intersecting DEM tiles in RAM...")
    mosaic, out_trans = merge(src_files_to_mosaic)
    dem_mosaic = mosaic[0]
    
    for src in src_files_to_mosaic:
        src.close()

    # 4. Compute static ray-casting on N x N topology
    print(f"[INFO] Ray-casting {n_nodes}x{n_nodes} adjacency matrix across DEM (Shape: {dem_mosaic.shape})...")
    print(f"[INFO] Enforcing Neumann barrier height: H_barrier = 650.0 m")
    
    edge_index, edge_mask = compute_topo_masked_edge_index(
        lats=lats, 
        lons=lons, 
        dem_mosaic=dem_mosaic,
        transform=out_trans,
        h_barrier=650.0,
        num_samples=150
    )
    
    # 5. Serialize PyG topology tensors
    out_path = os.path.join(out_dir, "topo_masked_graph.pt")
    torch.save({'edge_index': edge_index, 'edge_mask': edge_mask, 'site_ids': unique_sites}, out_path)
    
    total_possible_edges = n_nodes ** 2
    valid_edges = edge_index.shape[1]
    severed_edges = total_possible_edges - valid_edges
    retention_rate = (valid_edges / total_possible_edges) * 100
    
    print(f"\n[SUCCESS] Topography-constrained N={n_nodes} graph successfully built.")
    print(f" -> Adjacency Matrix Shape: ({n_nodes}, {n_nodes})")
    print(f" -> Total complete graph edges: {total_possible_edges}")
    print(f" -> Preserved physical paths: {valid_edges} ({retention_rate:.2f}%)")
    print(f" -> Severed mountain-crossing edges: {severed_edges}")
    print(f" -> Saved PyG graph payload: {out_path}")