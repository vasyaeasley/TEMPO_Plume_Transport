import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pandas as pd
import numpy as np

# 1. Inspect the station inventory file
inventory_path = "data/processed/airnow_station_analysis/la_basin_station_inventory.csv"
print(f"--- 1. Reading Station Inventory: {inventory_path} ---")
if os.path.exists(inventory_path):
    df_inv = pd.read_csv(inventory_path)
    print("Columns available:", df_inv.columns.tolist())
    print("\nFirst 5 rows of inventory:")
    print(df_inv.head())
else:
    print("File not found! We will check the raw hourly files instead.")

# 2. Check headers of raw EPA hourly NO2 file to see how coordinates are structured
raw_no2_path = "data/raw/epa_from_internet_hourly/hourly_42602_2023.csv"
print(f"\n--- 2. Reading Raw EPA Hourly NO2 Headers: {raw_no2_path} ---")
if os.path.exists(raw_no2_path):
    # Read just the first 5 rows to keep terminal clean
    df_raw = pd.read_csv(raw_no2_path, nrows=5)
    print("Columns available:", df_raw.columns.tolist())
    # Look for ID and coordinate columns
    cols_of_interest = [c for c in df_raw.columns if any(k in c.lower() for k in ['site', 'lat', 'lon', 'id', 'state', 'county'])]
    print("\nKey Coordinate/ID columns in raw data:")
    print(df_raw[cols_of_interest].head())