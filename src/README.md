# Source scripts

This directory contains the preprocessing, graph construction, exploratory analysis, baseline, model-training and robustness-evaluation scripts from the project code archive.

## Data preparation and graph construction

- `eda.py`: traffic dataset inspection, zero-value analysis, temporal plots, feature correlation and sensor-level statistics.
- `preprocessing.py`: creates 12-step input / 1-step target flow forecasting sequences, performs chronological 70% / 15% / 15% splitting and normalizes using training-set statistics.
- `graph.py`: removes duplicate directed edges, creates distance and adjacency matrices, and saves the STGCN adjacency matrix.
- `create_robustness_data.py`: generates 20% and 30% sensor-masked test inputs.
- `baselines.py`: evaluates Historical Average and Persistence / Last Value baselines.

## Model training and clean evaluation

- `lstm.py`: trains and evaluates the LSTM model.
- `stgcn.py`: trains and evaluates the original STGCN implementation in this project.
- `stgcn_v2.py`: trains and evaluates STGCN V2, used in the final model comparison.
- `agcrn.py`: trains and evaluates the adaptive graph recurrent model.

## Robustness and efficiency evaluation

- `lstm_robustness.py`: evaluates LSTM under clean, 10%, 20% and 30% sensor-masking conditions.
- `stgcn_v2_robustness.py`: evaluates STGCN V2 under the same masking conditions.
- `agcrn_robustness.py`: evaluates the original AGCRN under the same masking conditions.
- `agcrn_robust_train.py`: trains Robust AGCRN with 10% random sensor masking augmentation.
- `agcrn_robust_evaluation.py`: evaluates the Robust AGCRN checkpoint under clean, 10%, 20% and 30% masking.
- `agcrn_robust_efficiency.py`: measures the Robust AGCRN parameter count and inference time, and reports the recorded training time.

## Expected inputs

The scripts use relative paths and expect their input files under the repository's `data/` directory. See `data/README.md` for the required raw dataset, graph edge file, prepared arrays and adjacency matrix.

The scripts are provided as the project archive's source code; they have been syntax-compiled, but a complete end-to-end rerun requires the PEMS08 data, prepared NumPy arrays and model checkpoints.
