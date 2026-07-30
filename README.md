# TEMPO Plume Transport

A physics-directed Spatial-Temporal Graph Neural Network (ST-GNN) for predicting air quality plume transport using NASA's TEMPO satellite data.

## Overview

This project builds a graph-based deep learning model that leverages TEMPO satellite observations alongside EPA ground station measurements to nowcast and forecast atmospheric pollutant plume transport. Wind-aligned edge weights encode advective physics directly into the graph structure, guiding message passing between spatially adjacent monitoring nodes.

## Architecture

- **Model**: `PhysicsDirectedSTGNN` — Graph Attention Network (GATConv) layers for spatial message passing + GRU for temporal sequence modeling
- **Loss**: Physics-informed loss combining MSE with an advective penalty term weighted by wind edge attributes
- **Graph Construction**: Dynamic graph edges built from topographic and wind-alignment geometry

## Project Structure

```
src/
├── st_gnn_model.py          # Core ST-GNN model definition
├── graph_dataset.py         # PyTorch Geometric dataset (TEMPO hourly graphs)
├── train_st_gnn.py          # Training pipeline
├── evaluate_best.py         # Evaluation on best checkpoint
├── benchmark_showdown.py    # Comparison against baselines
├── evaluate_xgboost_baseline.py
├── generate_plume_animation.py   # Plume transport visualizations
├── generate_true_gis_nowcast.py
├── build_exact_topo_graph.py
├── phase_1/                 # Data exploration & station coordinate matching
├── phase_2/                 # Static geometry construction & wind alignment tests
models/
├── checkpoints/             # Saved model weights (best_st_gnn.pth)
├── diagnostics/             # Training curves, GIS nowcast animations
```

## Requirements

Install dependencies into a Python 3.10+ environment:

```bash
pip install torch torch-geometric numpy matplotlib xgboost
```

## Usage

### Train

```bash
cd src
python train_st_gnn.py
```

### Evaluate

```bash
cd src
python evaluate_best.py
```

### Generate Visualizations

```bash
cd src
python generate_plume_animation.py
python generate_true_gis_nowcast.py
```

## Data

The model expects preprocessed EPA + TEMPO data in `data/processed/epa_point_dataset_14months_20features.npz` and node coordinates in `data/node_coordinates.json`. Data is not included in this repository.

## Results

Diagnostic outputs including training curves, plume transport animations, and GIS nowcast storyboards are saved under `models/diagnostics/`.
