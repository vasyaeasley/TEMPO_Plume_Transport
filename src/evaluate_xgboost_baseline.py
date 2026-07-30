import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import time
from xgboost import XGBRegressor

def run_xgboost_baseline():
    print("--- 1. Loading Master Dataset ---")
    npz_path = "data/processed/epa_point_dataset_14months_20features.npz"
    with np.load(npz_path, allow_pickle=True) as data:
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_test = data["X_test"]
        y_test = data["y_test"]
        
    print(f"[Train Set] Loaded {X_train.shape[0]} total station-hours across {X_train.shape[1]} features.")
    print(f"[Test Set]  Loaded {X_test.shape[0]} total station-hours across {X_test.shape[1]} features.")

    print("\n--- 2. Training XGBoost Baseline Regressor ---")
    print("Training decision trees on static, isolated snapshots (no spatial graph or wind advection)...")
    
    start_time = time.time()
    # Using a robust, standard hyperparameter set optimized for atmospheric tabular regression
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    print(f"✅ Training Complete in {train_time:.2f} seconds!")

    print("\n--- 3. Evaluating Out-of-Sample Test Performance ---")
    preds = model.predict(X_test)
    
    residuals = preds - y_test
    test_rmse = np.sqrt(np.mean(residuals ** 2))
    test_mae = np.mean(np.abs(residuals))
    
    # Our optimized ST-GNN Benchmark scores for side-by-side comparison
    st_gnn_rmse = 6.4143
    st_gnn_mae = 4.4490
    
    rmse_diff = test_rmse - st_gnn_rmse
    mae_diff = test_mae - st_gnn_mae

    print("=" * 70)
    print("🏆 HEAD-TO-HEAD SHOWDOWN: XGBOOST vs. PHYSICS-DIRECTED ST-GNN 🏆")
    print("=" * 70)
    print(f"{'Model':<28} | {'Test RMSE (ppb)':<18} | {'Test MAE (ppb)':<16}")
    print("-" * 70)
    print(f"{'XGBoost Baseline (Static)':<28} | {test_rmse:<18.4f} | {test_mae:<16.4f}")
    print(f"{'Physics ST-GNN (Wind Graphs)':<28} | {st_gnn_rmse:<18.4f} | {st_gnn_mae:<16.4f}")
    print("-" * 70)
    if rmse_diff > 0:
        pct_improvement = (rmse_diff / test_rmse) * 100.0
        print(f"🚀 ST-GNN Victory: Outperforms XGBoost by {rmse_diff:.4f} ppb RMSE ({pct_improvement:.1f}% error reduction)!")
    else:
        print(f"📊 XGBoost Advantage: Outperforms ST-GNN by {abs(rmse_diff):.4f} ppb RMSE.")
    print("=" * 70)

if __name__ == "__main__":
    run_xgboost_baseline()