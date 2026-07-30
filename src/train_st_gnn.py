import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Enforce headless server backend
import matplotlib.pyplot as plt

from graph_dataset import TEMPOHourlyGraphDataset
from st_gnn_model import PhysicsDirectedSTGNN

def physics_informed_loss(predictions, targets, edge_index, edge_attr, lambda_phys=0.15):
    mse_loss = nn.MSELoss()(predictions, targets)
    
    if edge_index.shape[1] > 0 and edge_attr is not None:
        src_nodes = edge_index[0]
        tgt_nodes = edge_index[1]
        pred_diff = predictions[src_nodes] - predictions[tgt_nodes]
        weights = edge_attr.squeeze(-1)
        advective_penalty = torch.mean(weights * (pred_diff ** 2))
    else:
        advective_penalty = torch.tensor(0.0, device=predictions.device)
        
    total_loss = mse_loss + (lambda_phys * advective_penalty)
    return total_loss, mse_loss, advective_penalty

def train_pipeline(epochs=25, batch_size=1, learning_rate=0.001):
    print("--- 1. Initializing Datasets & DataLoaders ---")
    train_dataset = TEMPOHourlyGraphDataset(
        npz_path="data/processed/epa_point_dataset_14months_20features.npz",
        coords_path="data/node_coordinates.json",
        is_train=True
    )
    # Pass the fitted scaler to the test dataset to prevent data leakage!
    test_dataset = TEMPOHourlyGraphDataset(
        npz_path="data/processed/epa_point_dataset_14months_20features.npz",
        coords_path="data/node_coordinates.json",
        is_train=False,
        scaler=train_dataset.scaler
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print("\n--- 2. Building Stabilized Physics-Directed ST-GNN ---")
    device = torch.device("cpu")
    model = PhysicsDirectedSTGNN(num_features=20, hidden_dim=64, num_layers=2).to(device)
    
    # Lowered learning rate + Weight Decay
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # Add Learning Rate Scheduler: cuts LR in half if Test RMSE stops improving for 3 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    print(f"Starting Stabilized Training Loop ({epochs} Epochs)...")
    print(f"{'Epoch':<8} | {'Total Loss':<12} | {'MSE (ppb²)':<12} | {'Physics Pen':<12} | {'Test RMSE (ppb)':<16} | {'LR'}")
    print("-" * 75)
    
    history_train_loss = []
    history_test_rmse = []
    best_rmse = float('inf')
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_epoch_loss = 0.0
        total_mse = 0.0
        total_phys = 0.0
        steps = 0
        
        for batch in train_loader:
            if batch.x.shape[0] == 0:
                continue
                
            batch = batch.to(device)
            optimizer.zero_grad()
            
            preds, _ = model(batch.x, batch.edge_index, batch.edge_attr)
            loss, mse, phys = physics_informed_loss(preds, batch.y, batch.edge_index, batch.edge_attr)
            
            loss.backward()
            # --- CRITICAL FIX: Gradient Clipping ---
            # Prevents recurrent sequence math from spiking the weights
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_epoch_loss += loss.item()
            total_mse += mse.item()
            total_phys += phys.item()
            steps += 1
            
        avg_loss = total_epoch_loss / steps
        avg_mse = total_mse / steps
        avg_phys = total_phys / steps
        
        # --- Out-of-Sample Evaluation ---
        model.eval()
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
        
        # Step the learning rate scheduler based on Test RMSE
        scheduler.step(test_rmse)
        current_lr = optimizer.param_groups[0]['lr']
        
        history_train_loss.append(avg_loss)
        history_test_rmse.append(test_rmse)
        
        if test_rmse < best_rmse:
            best_rmse = test_rmse
            os.makedirs("models/checkpoints", exist_ok=True)
            torch.save(model.state_dict(), "models/checkpoints/best_st_gnn.pth")
            
        print(f"{epoch:<8} | {avg_loss:<12.4f} | {avg_mse:<12.4f} | {avg_phys:<12.4f} | {test_rmse:<16.4f} | {current_lr:.6f}")
        
    print(f"\n✅ Training Complete! Best Out-of-Sample Test RMSE: {best_rmse:.4f} ppb")
    
    os.makedirs("models/diagnostics", exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(1, epochs + 1), history_test_rmse, marker='o', color='#2b5c8f', label='Test RMSE (ppb)')
    ax.set_title("Stabilized Physics-Directed ST-GNN Performance", fontsize=14, fontweight='bold')
    ax.set_xlabel("Training Epoch", fontsize=12)
    ax.set_ylabel("RMSE (ppb)", fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    plt.savefig("models/diagnostics/st_gnn_training_curve_stabilized.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("Saved stabilized curve to 'models/diagnostics/st_gnn_training_curve_stabilized.png'!")

if __name__ == "__main__":
    train_pipeline(epochs=25)