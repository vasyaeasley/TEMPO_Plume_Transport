import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class PhysicsDirectedSTGNN(nn.Module):
    def __init__(self, num_features=20, hidden_dim=64, num_layers=2, dropout=0.1):
        super(PhysicsDirectedSTGNN, self).__init__()
        
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        
        # 1. Spatial Graph Attention Layers (GATConv)
        # GATConv uses our dynamic wind edge weights as edge attributes to scale message passing
        self.spatial_conv1 = GATConv(
            in_channels=num_features, 
            out_channels=hidden_dim, 
            heads=2, 
            concat=False, 
            edge_dim=1  # We pass our 1D wind edge weight into the attention mechanism
        )
        self.spatial_conv2 = GATConv(
            in_channels=hidden_dim, 
            out_channels=hidden_dim, 
            heads=1, 
            concat=False, 
            edge_dim=1
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # 2. Temporal Sequence Layer (GRU - Gated Recurrent Unit)
        # Processes the spatial graph embeddings across chronological daylight sequences
        self.temporal_gru = nn.GRU(
            input_size=hidden_dim, 
            hidden_size=hidden_dim, 
            num_layers=num_layers, 
            batch_first=True
        )
        
        # 3. Regression Decoder (Predicts final ground-level NO2 mixing ratio in ppb)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, x, edge_index, edge_weight, hidden_state=None):
        """
        Forward pass for a single time step or sequence of spatial graphs.
        x: [num_nodes, num_features]
        edge_index: [2, num_edges]
        edge_weight: [num_edges, 1]
        """
        # --- Spatial Message Passing Along Wind Arrows ---
        # Layer 1: Pass features along open wind arrows
        h = self.spatial_conv1(x, edge_index, edge_attr=edge_weight)
        h = F.relu(h)
        h = self.dropout(h)
        
        # Layer 2: Refine regional plume embeddings
        h = self.spatial_conv2(h, edge_index, edge_attr=edge_weight)
        h = F.relu(h)
        
        # --- Temporal Sequence Update ---
        # Reshape to [batch_size=1, sequence_length=num_nodes, hidden_dim] for GRU step
        h_seq = h.unsqueeze(0)
        out_gru, new_hidden = self.temporal_gru(h_seq, hidden_state)
        
        # Remove batch dimension: [num_nodes, hidden_dim]
        out_dense = out_gru.squeeze(0)
        
        # --- Surface NO2 Prediction ---
        prediction = self.regressor(out_dense)
        
        return prediction.squeeze(-1), new_hidden

if __name__ == "__main__":
    print("--- Testing Physics-Directed ST-GNN Architecture Initialization ---")
    
    # Simulate a dummy graph with 69 California stations and 20 features
    dummy_x = torch.randn(69, 20)
    
    # Simulate 100 open wind edges connecting various stations
    dummy_sources = torch.randint(0, 69, (100,))
    dummy_targets = torch.randint(0, 69, (100,))
    dummy_edge_index = torch.stack([dummy_sources, dummy_targets], dim=0)
    dummy_edge_weight = torch.rand(100, 1)  # Edge weights between 0.0 and 1.0
    
    # Initialize model
    model = PhysicsDirectedSTGNN(num_features=20, hidden_dim=64)
    print("Model Architecture Successfully Assembled:\n", model)
    
    # Run a test forward pass
    out, h_state = model(dummy_x, dummy_edge_index, dummy_edge_weight)
    print(f"\nTest Forward Pass Output Shape: {out.shape} (Expected: torch.Size([69]))")
    print("✅ Phase 3 Model Assembly Verified!")