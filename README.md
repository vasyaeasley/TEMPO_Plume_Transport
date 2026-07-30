# TEMPO_Plume_Transport

Physics-directed Spatial-Temporal GNN for TEMPO satellite air quality plume transport forecasting.

> ⚠️ **Project status:** Yeah, this isn’t complete yet, but it would be good to take over from our last point since my results aren’t very accurate.

## Overview

This repository explores plume transport forecasting using a **physics-directed spatial-temporal graph neural network (GNN)** with data derived from the **TEMPO satellite**.  
The main goal is to improve short-term air quality plume movement prediction by combining:
- graph-based spatial structure,
- temporal dynamics,
- and physics-informed constraints.

## Current Status

This project is actively in progress and still experimental.

- Core modeling ideas are implemented in Python.
- Results are not yet as accurate as expected.
- The codebase is a solid checkpoint for continuing from previous work and iterating on model performance.

## Repository Structure

> Update this section to match your actual folders/files.

- `data/` – input datasets, preprocessing outputs, and split files  
- `src/` – model architecture, training loops, utilities  
- `notebooks/` – exploration and visualization notebooks  
- `results/` – experiment outputs, logs, and evaluation artifacts  
- `models/diagnostics/` – plots and images used in this README  

## Installation

```bash
git clone https://github.com/vasyaeasley/TEMPO_Plume_Transport.git
cd TEMPO_Plume_Transport
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

> Replace with your actual entry points/scripts.

### Train

```bash
python src/train.py --config configs/default.yaml
```

### Evaluate

```bash
python src/evaluate.py --checkpoint results/best_model.pt
```

### Predict / Forecast

```bash
python src/predict.py --checkpoint results/best_model.pt --input data/sample_input.csv
```

## Results (Work in Progress)

The current model performance is **not yet accurate enough**, and further tuning is needed.  
This repository is being shared as a continuation point for future improvement.

Potential next steps:
- improve feature engineering for transport-relevant variables,
- tune graph topology and edge weighting strategies,
- revisit loss balancing between data-fit and physics constraints,
- run more robust hyperparameter sweeps and ablations.

## Images

These images are pulled directly from `models/diagnostics/`.

### 1) ST-GNN training curve
![ST-GNN training curve](models/diagnostics/st_gnn_training_curve.png)

### 2) Perfect advection animation
![Perfect advection animation](models/diagnostics/tempo_perfect_advection_animation.gif)

### 3) Perfect advection storyboard
![Perfect advection storyboard](models/diagnostics/tempo_perfect_advection_storyboard.png)

## Contributing / Handoff Note

If you’re taking over this project:

- Start from the latest working training/evaluation scripts.
- Validate dataset preprocessing consistency first.
- Reproduce the most recent baseline before making architectural changes.
- Track experiment configs carefully for comparability.

Again: **yeah this isn’t complete but it would be good to take over from our last point since my results aren’t very accurate.**

## License

Add a license file (`LICENSE`) and update this section with the chosen license (e.g., MIT, Apache-2.0).
