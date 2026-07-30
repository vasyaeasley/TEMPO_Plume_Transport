import os
import glob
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
    across a stitched DEM array.
    """
    n_nodes = len(lats)
    mask_matrix = np.zeros((n_nodes, n_nodes), dtype=np.float32)

    # Invert affine transform to map geographic coords (lon, lat) to raster pixel coords (col, row)
    inv_transform = ~transform
    
    cols, rows = np.zeros(n_nodes), np.zeros(n_nodes)
    for i, (lat, lon) in enumerate(zip(lats, lons)):
        c, r = inv_transform * (lon, lat)
        cols[i], rows[i] = c, r

    height, width = dem_mosaic.shape
    
    # Line integral (ray-casting) across DEM grid between every node pair (i, j)
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                mask_matrix[i, j] = 1.0
                continue
                
            # Parameterize ray vector r(s) = r_i + s(r_j - r_i)
            c_vals = np.linspace(cols[i], cols[j], num_samples)
            r_vals = np.linspace(rows[i], rows[j], num_samples)
            
            # Bound check indices against mosaic limits
            c_idx = np.clip(np.round(c_vals).astype(int), 0, width - 1)
            r_idx = np.clip(np.round(r_vals).astype(int), 0, height - 1)
            
            path_elevations = dem_mosaic[r_idx, c_idx]
            e_max = np.max(path_elevations)
            
            # Apply Neumann boundary condition: sever edge if line-of-sight exceeds barrier height
            mask_matrix[i, j] = 1.0 if e_max <= h_barrier else 0.0

    # Format into PyTorch Geometric sparse COO indices and dense mask array
    edge_indices = np.argwhere(mask_matrix > 0)
    edge_index = torch.tensor(edge_indices.T, dtype=torch.long)
    edge_mask = torch.tensor(mask_matrix[edge_indices[:, 0], edge_indices[:, 1]], dtype=torch.float32)

    return edge_index, edge_mask


if __name__ == "__main__":
    print("[INFO] Initializing static ray-casting for topological constraint...")
    
    # 1. Load feature matrix to extract station spatial coordinates
    data_path = "data/processed/epa_point_dataset_14months_20features.npz"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing master dataset at: {data_path}")
        
    data = np.load(data_path)
    
    try:
        lats = data['lats']
        lons = data['lons']
    except KeyError:
        # Fallback key extraction if standard keys differ
        possible_lat_keys = [k for k in data.keys() if 'lat' in k.lower()]
        possible_lon_keys = [k for k in data.keys() if 'lon' in k.lower()]
        if possible_lat_keys and possible_lon_keys:
            lats = data[possible_lat_keys[0]]
            lons = data[possible_lon_keys[0]]
        else:
            raise KeyError(f"Could not resolve coordinate keys. Available keys: {list(data.keys())}")

    # 2. Filter USGS DEM tiles based on spatial bounding box intersection
    dem_files = glob.glob("data/raw/usgs/*.tif")
    if not dem_files:
        raise FileNotFoundError("No USGS DEM tiles (.tif) found in data/raw/usgs/")

    buffer = 0.25  # Spatial padding in degrees
    domain_lon_min, domain_lon_max = lons.min() - buffer, lons.max() + buffer
    domain_lat_min, domain_lat_max = lats.min() - buffer, lats.max() + buffer

    src_files_to_mosaic = []
    print(f"[INFO] Scanning {len(dem_files)} DEM tiles for bounding box intersection with SoCal basin...")
    
    for fp in dem_files:
        with rasterio.open(fp) as src:
            b = src.bounds
            # Check bounding box overlap
            is_overlapping = not (
                b.right < domain_lon_min or 
                b.left > domain_lon_max or 
                b.top < domain_lat_min or 
                b.bottom > domain_lat_max
            )
            if is_overlapping:
                src_files_to_mosaic.append(rasterio.open(fp))

    print(f"[INFO] Isolated {len(src_files_to_mosaic)} intersecting DEM tiles. Mosaicing in RAM...")
    
    # Merge filtered DEM tiles into a single array
    mosaic, out_trans = merge(src_files_to_mosaic)
    dem_mosaic = mosaic[0]
    
    # Close open handles
    for src in src_files_to_mosaic:
        src.close()
    
    print(f"[INFO] Processing {len(lats)} stations against DEM array (Shape: {dem_mosaic.shape})...")
    print(f"[INFO] Enforcing topographic boundary cutoff at H_barrier = 650.0 m")
    
    # 3. Perform ray-casting to generate masked graph topology
    edge_index, edge_mask = compute_topo_masked_edge_index(
        lats=lats, 
        lons=lons, 
        dem_mosaic=dem_mosaic,
        transform=out_trans,
        h_barrier=650.0,
        num_samples=150
    )
    
    # 4. Serialize PyG topology tensors
    out_dir = "data/processed"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "topo_masked_graph.pt")
    
    torch.save({'edge_index': edge_index, 'edge_mask': edge_mask}, out_path)
    
    # Metrics breakdown
    total_possible_edges = len(lats) ** 2
    valid_edges = edge_index.shape[1]
    severed_edges = total_possible_edges - valid_edges
    retention_rate = (valid_edges / total_possible_edges) * 100
    
    print(f"\n[SUCCESS] Topography-constrained graph generated.")
    print(f" -> Total complete graph edges: {total_possible_edges}")
    print(f" -> Topographically valid edges: {valid_edges} ({retention_rate:.2f}%)")
    print(f" -> Severed mountain-crossing edges: {severed_edges}")
    print(f" -> Saved PyG graph payload: {out_path}")