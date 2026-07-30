import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import glob
import numpy as np
import pandas as pd

# 1. Filter raw EPA data for California (State Code == 6)
raw_no2_path = "data/raw/epa_from_internet_hourly/hourly_42602_2023.csv"
print("--- 1. California EPA Monitors in Raw Hourly Data ---")
if os.path.exists(raw_no2_path):
    # Read in chunks to keep memory usage low on the headless server
    df_iter = pd.read_csv(raw_no2_path, chunksize=50000, low_memory=False)
    ca_sites = pd.DataFrame()
    for chunk in df_iter:
        ca_chunk = chunk[chunk['State Code'] == 6]
        if not ca_chunk.empty:
            cols = ['State Code', 'County Code', 'Site Num', 'Latitude', 'Longitude', 'County Name']
            ca_sites = pd.concat([ca_sites, ca_chunk[cols].drop_duplicates()]).drop_duplicates()
            
    print(f"Total unique California EPA monitoring sites found: {len(ca_sites)}")
    print("\nFirst 10 California sites:")
    print(ca_sites.head(10).to_string(index=False))

# 2. Search original TEMPO_Replication folder for mapping files or preprocessing scripts
print("\n--- 2. Scanning original TEMPO_Replication folder for Station ID mappings ---")
rep_files = glob.glob("/mnt/data3/veasl001/TEMPO_Replication/**", recursive=True)
for f in sorted(rep_files):
    if os.path.isfile(f):
        fname = os.path.basename(f).lower()
        # Look for scripts or tables related to station mapping, clustering, or preprocessing
        keywords = ['map', 'site', 'station', 'group', 'coord', 'preprocess', 'dataset', 'split', 'cluster', 'meta']
        if any(k in fname for k in keywords) and not fname.endswith(('.nc4', '.tif', '.png', '.jpg', '.pdf', '.pyc')):
            print(f"Found candidate file: {f}")