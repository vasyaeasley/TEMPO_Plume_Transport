import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

# Path to the symlinked processed dataset
data_path = "data/processed/epa_point_dataset_14months_20features.npz"

print("--- Inspecting Master Dataset Structure ---")
with np.load(data_path, allow_pickle=True) as data:
    print("Available keys in .npz file:", data.files)
    print("-" * 50)
    
    for key in data.files:
        val = data[key]
        shape_info = getattr(val, 'shape', len(val))
        print(f"Key: '{key:15}' | Type: {str(type(val)):25} | Shape: {shape_info}")
        
        # If the array contains feature names or column metadata, print the contents
        if any(term in key.lower() for term in ['name', 'col', 'feature', 'header', 'meta']):
            print(f"   --> Contents: {val}")
            print("-" * 50)