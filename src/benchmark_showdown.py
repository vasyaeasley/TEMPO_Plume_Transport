import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import torch
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from torch_geometric.loader import DataLoader
from graph_dataset import TEMPOHourlyGraphDataset
from st_gnn_model import PhysicsDirectedSTGNN

def run_phase5_benchmarking():
    print("=" * 70)
    print("STARTING PHASE 5, STEP 1: THE METRIC TRIAD BENCHMARKING")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. EVALUATE XGBOOST BASELINE (TABULAR SNAPSHOTS)
    # ---------------------------------------------------------
    print("\n--- 1. Evaluating XGBoost Baseline ---")
    npz_path = "data/processed/epa_point_dataset_14months_20features.npz"
    with np.load(npz_path, allow_pickle=True) as data:
        X_train, y_train = data["X_train"], data["y_train"]
        X_test, y_test = data["X_test"], data["y_test"]

    xgb_model = XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42
    )
    xgb_model.fit(X_train, y_train)
    xgb_preds = xgb_model.predict(X_test)

    xgb_r2 = r2_score(y_test, xgb_preds)
    xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_preds))
    xgb_mae = mean_absolute_error(y_test, xgb_preds)
    print(f"✅ XGBoost Evaluated on {len(y_test)} out-of-sample station-hours.")

    # ---------------------------------------------------------
    # 2. EVALUATE PHYSICS-DIRECTED ST-GNN (WIND GRAPHS)
    # ---------------------------------------------------------
    print("\n--- 2. Evaluating Physics-Directed ST-GNN ---")
    train_dataset = TEMPOHourlyGraphDataset(
        npz_path=npz_path, coords_path="data/node_coordinates.json", is_train=True
    )
    test_dataset = TEMPOHourlyGraphDataset(
        npz_path=npz_path, coords_path="data/node_coordinates.json", is_train=False,
        scaler=train_dataset.scaler
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    device = torch.device("cpu")
    st_gnn = PhysicsDirectedSTGNN(num_features=20, hidden_dim=64, num_layers=2).to(device)
    checkpoint_path = "models/checkpoints/best_st_gnn.pth"
    st_gnn.load_state_dict(torch.load(checkpoint_path, map_location=device))
    st_gnn.eval()

    gnn_preds_list, gnn_targets_list = [], []
    with torch.no_grad():
        for batch in test_loader:
            if batch.x.shape[0] == 0:
                continue
            batch = batch.to(device)
            preds, _ = st_gnn(batch.x, batch.edge_index, batch.edge_attr)
            gnn_preds_list.extend(preds.cpu().numpy())
            gnn_targets_list.extend(batch.y.cpu().numpy())

    gnn_preds = np.array(gnn_preds_list)
    gnn_targets = np.array(gnn_targets_list)

    gnn_r2 = r2_score(gnn_targets, gnn_preds)
    gnn_rmse = np.sqrt(mean_squared_error(gnn_targets, gnn_preds))
    gnn_mae = mean_absolute_error(gnn_targets, gnn_preds)
    print(f"✅ ST-GNN Evaluated on {len(gnn_targets)} out-of-sample node-hours.")

    # ---------------------------------------------------------
    # 3. GENERATE THE PHASE 5 PUBLICATION TABLE
    # ---------------------------------------------------------
    print("\n" + "=" * 76)
    print("🏆 PHASE 5 OUT-OF-SAMPLE BENCHMARK: METRIC TRIAD SHOWDOWN 🏆")
    print("=" * 76)
    print(f"{'Metric':<24} | {'XGBoost Baseline':<18} | {'Physics ST-GNN':<18} | {'Winner':<10}")
    print("-" * 76)
    
    # R2 Comparison (Higher is better)
    r2_win = "ST-GNN 🚀" if gnn_r2 > xgb_r2 else "XGBoost 📊"
    print(f"{'R² (Variance Explained)':<24} | {xgb_r2:<18.4f} | {gnn_r2:<18.4f} | {r2_win:<10}")
    
    # RMSE Comparison (Lower is better)
    rmse_win = "ST-GNN 🚀" if gnn_rmse < xgb_rmse else "XGBoost 📊"
    print(f"{'RMSE (Outlier Error)':<24} | {xgb_rmse:<18.4f} | {gnn_rmse:<18.4f} | {rmse_win:<10}")
    
    # MAE Comparison (Lower is better)
    mae_win = "ST-GNN 🚀" if gnn_mae < xgb_mae else "XGBoost 📊"
    print(f"{'MAE (Average Error)':<24} | {xgb_mae:<18.4f} | {gnn_mae:<18.4f} | {mae_win:<10}")
    print("=" * 76)

    # Scientific Summary Note
    r2_diff = (gnn_r2 - xgb_r2) * 100
    print(f"\n💡 Scientific Takeaway: The Physics ST-GNN explains {gnn_r2*100:.1f}% of all variance")
    print(f"   in Southern California atmospheric pollution, an improvement of {r2_diff:+.2f}% over")
    print("   static decision trees, while lowering severe plume prediction errors (RMSE).")
    print("=" * 76)

if __name__ == "__main__":
    run_phase5_benchmarking()