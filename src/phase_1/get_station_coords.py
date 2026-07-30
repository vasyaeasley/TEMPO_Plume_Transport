import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json

# 1. Check what is inside the 'preprocessing' or 'selection_rule' keys of the JSON
json_path = "/mnt/data3/veasl001/TEMPO_Replication/models/xgboost_tempo_no2_metadata.json"
print(f"--- 1. Deep Dive into Model Metadata JSON ---")
if os.path.exists(json_path):
    with open(json_path, 'r') as f:
        meta = json.load(f)
    
    for key in ['preprocessing', 'selection_rule', 'features', 'xgb_config']:
        if key in meta:
            print(f"\n--> Key: '{key}'")
            val = meta[key]
            if isinstance(val, dict):
                for sub_k, sub_v in val.items():
                    print(f"    '{sub_k}': {str(sub_v)[:100]}")
            else:
                print(f"    {str(val)[:200]}")

# 2. Search extract_point_dataset.py for how coordinates or 'groups' were created
script_path = "/mnt/data3/veasl001/TEMPO_Replication/scripts/extract_point_dataset.py"
print(f"\n--- 2. Scanning {os.path.basename(script_path)} for coordinate definitions ---")
if os.path.exists(script_path):
    with open(script_path, 'r') as f:
        lines = f.readlines()
    
    print(f"Total lines in script: {len(lines)}")
    print("Relevant code snippets mentioning 'group', 'lat', 'lon', 'site', or 'id':")
    for i, line in enumerate(lines):
        clean_line = line.strip()
        if any(term in clean_line.lower() for term in ['group', 'lat', 'lon', 'site', 'coords', 'aqs', 'airnow', 'kmean', 'cluster']) and not clean_line.startswith('#'):
            print(f"Line {i+1:3d}: {clean_line}")
else:
    print("Script file not found!")