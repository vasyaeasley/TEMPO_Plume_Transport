import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch
import numpy as np
from torch_geometric.loader import DataLoader
from graph_dataset import TEMPOHourlyGraphDataset
from st_gnn_model import PhysicsDirectedSTGNN

def evaluate_checkpoint():
    print("--- 1. Loading Datasets and Standard Scaler ---")
    # Load train dataset first solely to grab the fitted feature scaler
    train_dataset = TEMPOHourlyGraphDataset(
        npz_path="data/processed/epa_point_dataset_14months_20features.npz",
        coords_path="data/node_coordinates.json",
        is_train=True
    )
    test_dataset = TEMPOHourlyGraphDataset(
        npz_path="data/processed/epa_point_dataset_14months_20features.npz",
        coords_path="data/node_coordinates.json",
        is_train=False,
        scaler=train_dataset.scaler
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    print("\n--- 2. Loading Saved Model Checkpoint ---")
    device = torch.device("cpu")
    model = PhysicsDirectedSTGNN(num_features=20, hidden_dim=64, num_layers=2).to(device)
    
    # Load the overnight weights!
    checkpoint_path = "models/checkpoints/best_st_gnn.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    print(f"Successfully loaded optimized weights from '{checkpoint_path}'!")
    
    print("\n--- 3. Running Out-of-Sample Test Evaluation ---")
    test_errors = []
    with torch.no_grad():
        for batch in test_loader:
            if batch.x.shape[0] == 0:
                continue
            batch = batch.to(device)
            preds, _ = model(batch.x, batch.edge_index, batch.edge_attr)
            residuals = (preds - batch.y).numpy()
            test_errors.extend(residuals)
            
    test_rmse = np.sqrt(np.mean(np.array(test_errors) ** 2))
    test_mae = np.mean(np.abs(np.array(test_errors)))
    
    print("=" * 60)
    print(f"🏆 FINAL STABILIZED ST-GNN OUT-OF-SAMPLE RESULTS 🏆")
    print(f"Test Root Mean Squared Error (RMSE): {test_rmse:.4f} ppb")
    print(f"Test Mean Absolute Error (MAE):      {test_mae:.4f} ppb")
    print("=" * 60)

if __name__ == "__main__":
    evaluate_checkpoint()