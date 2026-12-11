# Data

This directory contains the PEMS08 traffic dataset, the original road-network edge list, and generated arrays used by the forecasting scripts.

## Source files

- `PEMS08.npz`: PEMS08 traffic data archive. The preprocessing and EDA scripts expect the traffic array under the key `data`, with shape (time steps, sensors, features).
- `PEMS08.csv`: Original directed graph edge records with columns `from`, `to`, and `cost`. It contains 295 records.

Check the dataset's original distribution terms before redistributing it.

## Prepared forecasting arrays

Run `python src/preprocessing.py` from the repository root to generate:

- `X_train.npy`, `Y_train.npy`
- `X_val.npy`, `Y_val.npy`
- `X_test.npy`, `Y_test.npy`

The reported experiment shapes are:

- Train: `X_train (12490, 12, 170)`, `Y_train (12490, 170)`
- Validation: `X_val (2676, 12, 170)`, `Y_val (2676, 170)`
- Test: `X_test (2678, 12, 170)`, `Y_test (2678, 170)`

## Graph matrices

Run `python src/graph.py` from the repository root to regenerate:

- `PEMS08_distance.npy`
- `PEMS08_adjacency.npy`
- `PEMS08_stgcn_adjacency.npy`

These are derived artifacts and need not be committed if the graph-generation script is retained.

## Sensor-masking datasets

After preprocessing, run:

```bash
python src/create_robustness_data.py
```

This creates:

- `X_test_masked_10.npy` (17 of 170 sensors masked)
- `X_test_masked_20.npy` (34 of 170 sensors masked)
- `X_test_masked_30.npy` (51 of 170 sensors masked)

The selected sensor set is fixed across all samples and historical time steps. Random selection is deterministic for reproducibility. Each output has the same shape as `X_test.npy`.

Prepared arrays, graph matrices, and masked arrays are generated locally and do not need to be committed.
