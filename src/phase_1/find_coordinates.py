import glob
import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

data_path = "data/processed/epa_point_dataset_14months_20features.npz"

print("--- 1. What is inside 'groups_train'? ---")
with np.load(data_path, allow_pickle=True) as data:
    g_train = data['groups_train']
    unique_g = np.unique(g_train)
    print(f"Total rows: {len(g_train)} | Unique groups: {len(unique_g)}")
    print(f"Data type: {type(unique_g[0])}")
    print(f"First 10 unique values: {unique_g[:10]}")

print("\n--- 2. Filtered Search for EPA Metadata & CSVs (Ignoring Satellites) ---")
all_files = glob.glob("data/**", recursive=True)
for f in sorted(all_files):
    if os.path.isfile(f):
        # Only look for CSV, JSON, or text files; ignore .nc4 and .tif completely
        if f.endswith(('.csv', '.json', '.txt', '.meta', '.pkl')):
            print(f"Found metadata/tabular file: {f}")