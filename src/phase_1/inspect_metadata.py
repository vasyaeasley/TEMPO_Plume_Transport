import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import glob

# 1. Read the XGBoost model metadata JSON
json_path = "/mnt/data3/veasl001/TEMPO_Replication/models/xgboost_tempo_no2_metadata.json"
print(f"--- 1. Inspecting Model Metadata: {os.path.basename(json_path)} ---")
if os.path.exists(json_path):
    with open(json_path, 'r') as f:
        meta = json.load(f)
    print("Top-level keys in metadata JSON:", list(meta.keys()))
    
    # Print content of keys that might contain station or group mappings
    for k, v in meta.items():
        if any(term in k.lower() for term in ['station', 'group', 'site', 'cluster', 'map', 'id', 'split']):
            print(f"\n--> Key: '{k}'")
            print(v if isinstance(v, (str, int, float)) else f"{type(v)} of length {len(v)}")
            if isinstance(v, dict):
                print("    First 5 dictionary entries:", list(v.items())[:5])
            elif isinstance(v, list) and len(v) > 0:
                print("    First 5 list items:", v[:5])
else:
    print("JSON file not found!")

# 2. List all Python scripts (.py) in the original replication folder
print("\n--- 2. Locating Preprocessing Scripts in TEMPO_Replication ---")
py_files = glob.glob("/mnt/data3/veasl001/TEMPO_Replication/**/*.py", recursive=True)
for f in sorted(py_files):
    # Print script paths to identify the one that built the master .npz file
    print(f"Script: {f}")