import os
import glob
import pandas as pd
import numpy as np

# Thread-safety guardrails for headless execution
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

def extract_station_coordinates(
    raw_dir: str = "data/raw/epa_from_internet_hourly",
    out_dir: str = "data/processed",
    decimals: int = 4
) -> None:
    """
    Parses raw EPA hourly CSVs to isolate unscaled (lat, lon) coordinates 
    for all monitoring station nodes and saves them to an NPZ archive.
    """
    csv_files = glob.glob(os.path.join(raw_dir, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files located in {raw_dir}")

    print(f"[INFO] Scanning {len(csv_files)} EPA hourly files for spatial coordinates...")

    coord_frames = []
    for fp in csv_files:
        # Inspect header to locate latitude and longitude column identifiers
        header = pd.read_csv(fp, nrows=1)
        lat_cols = [c for c in header.columns if 'lat' in c.lower()]
        lon_cols = [c for c in header.columns if 'lon' in c.lower()]

        if not lat_cols or not lon_cols:
            continue

        lat_col, lon_col = lat_cols[0], lon_cols[0]
        
        # Extract coordinate pairs, removing duplicates per file
        df = pd.read_csv(fp, usecols=[lat_col, lon_col]).dropna().drop_duplicates()
        coord_frames.append(df.rename(columns={lat_col: 'lat', lon_col: 'lon'}))

    if not coord_frames:
        raise ValueError("Failed to extract valid latitude/longitude columns from raw CSVs.")

    # Combine and deduplicate coordinates across all years/files
    combined = pd.concat(coord_frames, ignore_index=True)
    
    # Round to 4 decimal places (~11m spatial resolution) to collapse minor sensor GPS jitter
    unique_coords = combined.round({'lat': decimals, 'lon': decimals}).drop_duplicates()

    lats = unique_coords['lat'].values.astype(np.float32)
    lons = unique_coords['lon'].values.astype(np.float32)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "station_coords.npz")
    np.savez(out_path, lats=lats, lons=lons)

    print(f"[SUCCESS] Extracted {len(lats)} unique station coordinates.")
    print(f"[SUCCESS] Saved coordinate payload to: {out_path}")

if __name__ == "__main__":
    extract_station_coordinates()