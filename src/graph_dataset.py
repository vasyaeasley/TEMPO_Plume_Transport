import os
# Strict thread-safety controls MUST precede numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import torch
from torch_geometric.data import Data, Dataset
import json
from sklearn.preprocessing import StandardScaler

class TEMPOHourlyGraphDataset(Dataset):
    def __init__(self, npz_path, coords_path, is_train=True, max_dist_km=100.0, scaler=None):
        super(TEMPOHourlyGraphDataset, self).__init__()
        
        self.max_dist_km = max_dist_km
        self.dist_matrix = np.load("data/distance_matrix.npy")
        self.bear_matrix = np.load("data/bearing_matrix.npy")
        
        with open(coords_path, "r") as f:
            self.node_coords = json.load(f)
        self.num_nodes = len(self.node_coords)
        
        # Load master dataset
        with np.load(npz_path, allow_pickle=True) as data:
            if is_train:
                raw_X = data["X_train"]
                self.y = data["y_train"]
                self.groups = data["groups_train"]
            else:
                raw_X = data["X_test"]
                self.y = data["y_test"]
                self.groups = data["groups_test"]
                
        # --- CRITICAL FIX: Feature Standardization ---
        if is_train:
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(raw_X)
        else:
            if scaler is None:
                raise ValueError("Test dataset requires the fitted scaler from the train dataset!")
            self.scaler = scaler
            self.X = self.scaler.transform(raw_X)
                
        # Feature indices: Index 2=u10, Index 3=v10, Index 5=blh, Index 7=elev
        self.idx_u = 2
        self.idx_v = 3
        self.idx_blh = 5
        self.idx_elev = 7
        
        # Calculate static node elevations from average of available rows (using raw or scaled is fine for diffs)
        self.node_elevs = np.zeros(self.num_nodes)
        for i in range(self.num_nodes):
            rows = raw_X[self.groups == i]
            if len(rows) > 0:
                self.node_elevs[i] = rows[0, self.idx_elev]
                
        counts_per_group = [np.sum(self.groups == i) for i in range(self.num_nodes)]
        self.total_hours = max(counts_per_group) if counts_per_group else 0
        print(f"[{'Train' if is_train else 'Test'} Dataset] Initialized with {self.total_hours} hourly graph snapshots across {self.num_nodes} stations (Features Scaled: Mean=0, Std=1).")

    def len(self):
        return self.total_hours

    def get(self, idx):
        x_list = []
        y_list = []
        active_nodes = []
        
        for node_id in range(self.num_nodes):
            node_rows = self.X[self.groups == node_id]
            node_targets = self.y[self.groups == node_id]
            
            if idx < len(node_rows):
                x_list.append(node_rows[idx])
                y_list.append(node_targets[idx])
                active_nodes.append(node_id)
                
        if not active_nodes:
            return Data(x=torch.empty((0, self.X.shape[1])), edge_index=torch.empty((2,0), dtype=torch.long))
            
        x_tensor = torch.tensor(np.array(x_list), dtype=torch.float)
        y_tensor = torch.tensor(np.array(y_list), dtype=torch.float)
        
        edge_sources = []
        edge_targets = []
        edge_weights = []
        
        for i, src_node in enumerate(active_nodes):
            u = x_list[i][self.idx_u]
            v = x_list[i][self.idx_v]
            blh = x_list[i][self.idx_blh]
            elev_src = self.node_elevs[src_node]
            
            w_dir = (np.degrees(np.arctan2(u, v)) + 360.0) % 360.0
            
            for j, tgt_node in enumerate(active_nodes):
                if i == j:
                    continue
                
                dist = self.dist_matrix[src_node, tgt_node]
                bear = self.bear_matrix[src_node, tgt_node]
                elev_tgt = self.node_elevs[tgt_node]
                
                if dist > 0 and dist <= self.max_dist_km:
                    angle_diff = np.min([np.abs(bear - w_dir), 360.0 - np.abs(bear - w_dir)])
                    elev_climb = max(0.0, elev_tgt - elev_src)
                    
                    if angle_diff <= 45.0 and blh >= elev_climb:
                        weight = np.cos(np.radians(angle_diff)) * (1.0 - (dist / self.max_dist_km))
                        edge_sources.append(i)
                        edge_targets.append(j)
                        edge_weights.append([weight])
                        
        if edge_sources:
            edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
            edge_attr = torch.tensor(edge_weights, dtype=torch.float)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 1), dtype=torch.float)
            
        return Data(x=x_tensor, edge_index=edge_index, edge_attr=edge_attr, y=y_tensor)