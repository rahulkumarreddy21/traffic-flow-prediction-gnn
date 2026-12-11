# Data

This folder is intended for the PEMS08 traffic-flow data and the prepared forecasting arrays used by the training scripts.

## Included file

- `PEMS08_edges_clean.csv`: directed road/sensor graph edges with columns `from`, `to`, and `cost`.

## Prepared arrays expected by the training scripts

Place the following files in this folder before running the model scripts:

- `X_train.npy`, `Y_train.npy`
- `X_val.npy`, `Y_val.npy`
- `X_test.npy`, `Y_test.npy`
- `PEMS08_stgcn_adjacency.npy` (required by the STGCN V2 scripts)

The documented forecasting setup uses 12 historical 5-minute flow observations to predict flow at the next 5-minute time step for 170 sensors.

The large raw dataset, prepared NumPy arrays, and model checkpoints are intentionally not committed. Obtain the PEMS08 dataset from its original distribution and follow the dataset terms. Generate or place the prepared arrays locally; do not upload data unless redistribution is permitted.

The model scripts use relative project paths and expect these files under `data/`.
