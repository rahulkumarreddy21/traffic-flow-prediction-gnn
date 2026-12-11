# Source scripts

This directory contains preprocessing, graph construction, exploratory analysis, baseline, model-training and robustness-evaluation scripts.

## Data preparation and graph construction

- `eda.py`: traffic dataset inspection, zero-value analysis, temporal plots, feature correlation and sensor-level statistics.
- `preprocessing.py`: creates 12-step input / 1-step target flow forecasting sequences, performs chronological 70% / 15% / 15% splitting and normalizes using training-set statistics.
- `graph.py`: removes duplicate directed edges, creates distance and adjacency matrices, and saves the STGCN adjacency matrix.
- `create_robustness_data.py`: generates deterministic 10%, 20% and 30% sensor-masked test inputs.
- `baselines.py`: evaluates Historical Average and Persistence / Last Value baselines.

## Model training and clean evaluation

- `lstm.py`: trains and evaluates the LSTM model.
- `stgcn.py`: trains and evaluates the original STGCN implementation in this project.
- `stgcn_v2.py`: trains and evaluates STGCN V2, used in the final model comparison.
- `agcrn.py`: trains and evaluates the adaptive graph recurrent model.

## Robustness and efficiency evaluation

- `lstm_robustness.py`: evaluates LSTM under clean, 10%, 20% and 30% sensor-masking conditions.
- `stgcn_v2_robustness.py`: evaluates STGCN V2 under the same masking conditions.
- `agcrn_robustness.py`: evaluates original AGCRN under the same masking conditions.
- `agcrn_robust_train.py`: trains Robust AGCRN with 10% random sensor-masking augmentation.
- `agcrn_robust_evaluation.py`: evaluates the Robust AGCRN checkpoint under clean, 10%, 20% and 30% masking.
- `agcrn_robust_efficiency.py`: measures Robust AGCRN parameter count and inference time, and reports the recorded training time.

## Paths and execution

Run commands from the repository root. Source data and generated arrays are under `data/`; trained checkpoints are saved to and loaded from `models/`; result CSVs and plots belong in `results/`.

Run `preprocessing.py` and `graph.py` before model scripts. Run `create_robustness_data.py` before robustness evaluation scripts. See `data/README.md` for the exact generated files and expected shapes.

The scripts are supplied as the project's source code. A complete end-to-end rerun requires the PEMS08 source data and execution of preprocessing and graph-generation scripts. Existing checkpoints are supplied under `models/` for evaluation; training scripts can regenerate them.
