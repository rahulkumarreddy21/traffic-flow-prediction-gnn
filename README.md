# Traffic Flow Prediction Using Graph Neural Networks

A deep-learning project for short-term traffic-flow forecasting on the PEMS08 highway sensor network, with experiments on model performance under simulated sensor failures.

## Project overview

Traffic conditions depend on both historical patterns and relationships between locations in a road network. This project compares temporal and graph-based forecasting approaches and investigates whether sensor-masking augmentation can improve prediction robustness when some sensor readings are unavailable.

## Dataset and forecasting task

- **Dataset:** PEMS08
- **Traffic sensors / graph nodes:** 170
- **Sampling interval:** 5 minutes
- **Input window:** 12 historical time steps (60 minutes)
- **Prediction horizon:** next 5-minute time step
- **Target used in the reported experiments:** traffic flow
- **Forecast output:** one predicted flow value for each of the 170 sensors

The prepared forecasting arrays reported during experimentation have these shapes:

| Split | Input | Target |
|---|---:|---:|
| Train | (12490, 12, 170) | (12490, 170) |
| Validation | (2676, 12, 170) | (2676, 170) |
| Test | (2678, 12, 170) | (2678, 170) |

The project also constructs a physical sensor graph. The reported graph contains 170 nodes and 277 non-zero directed connections after duplicate-edge removal.

## Models compared

- **Historical Average:** simple historical baseline.
- **Persistence:** predicts using the last observed traffic-flow value.
- **LSTM:** sequence model for temporal patterns.
- **STGCN V2:** temporal gated convolutions combined with graph-based information aggregation over the physical adjacency matrix.
- **AGCRN:** recurrent graph model using learnable node embeddings to construct an adaptive adjacency.
- **Robust AGCRN:** AGCRN trained with random sensor masking (10% during training) to improve performance when sensor observations are missing.

## Sensor-masking robustness experiment

The test inputs are evaluated under four conditions:

- 0% masking (unmodified test input)
- 10% sensor masking
- 20% sensor masking
- 30% sensor masking

The robust AGCRN is trained with 10% masking augmentation and evaluated at all four masking levels. These are simulated sensor outages, not tests on a live deployed traffic network.

## Clean-test results

Reported results from the completed experiments:

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Historical Average | 90.1685 | 113.1459 | 85.4001% |
| Persistence | 16.0205 | 24.7638 | 10.0710% |
| LSTM | 19.3833 | 29.2444 | 11.3684% |
| STGCN V2 | 14.9914 | 22.6058 | 8.5626% |
| AGCRN | **14.2054** | **21.6570** | **8.0853%** |
| Robust AGCRN | 18.5687 | 26.6726 | 11.4976% |

## Robustness results: MAE

| Sensor masking | LSTM | STGCN V2 | AGCRN | Robust AGCRN |
|---:|---:|---:|---:|---:|
| 0% | 19.3833 | 14.9914 | 14.2054 | 18.5687 |
| 10% | 23.7530 | 24.9328 | 24.2212 | **21.5210** |
| 20% | 26.0796 | 34.8685 | 34.1997 | **24.7434** |
| 30% | 32.1657 | 47.2494 | 46.5443 | **29.8285** |

The results show a clean-accuracy / robustness trade-off: original AGCRN has the best clean-test scores, while Robust AGCRN has lower MAE than the original AGCRN under the tested 10%, 20%, and 30% masking conditions.

## Efficiency measurements

| Model | Parameters | Training time (s) | Inference time (s) |
|---|---:|---:|---:|
| LSTM | 104746 | 12.14 | 0.07 |
| STGCN V2 | 29281 | 919.21 | 3.92 |
| AGCRN | 6697 | 332.40 | 2.27 |
| Robust AGCRN | 6697 | 456.16 | 2.02 |

Times are the measurements recorded in the project's experiments on CPU. They are environment-dependent and should not be treated as hardware-independent benchmarks.

## Evaluation metrics

- **MAE:** mean absolute prediction error.
- **RMSE:** root mean squared prediction error, which penalizes larger errors more strongly.
- **MAPE:** mean absolute percentage error. In the implementation, target values below 10 are excluded from the MAPE calculation to avoid unstable percentages near zero.

## Repository structure

The source code and data files are being added in stages. The intended organization is:

```text
traffic-flow-prediction-gnn/
├── data/                 # Prepared data and graph artifacts (large data may be excluded)
├── src/                  # Preprocessing, models, training and evaluation scripts
├── experiments/          # Experiment utilities and reproducibility scripts
├── results/              # Selected plots and tabular experiment outputs
├── README.md
├── requirements.txt
└── .gitignore
```

## Reproducibility and setup

The experiments were implemented in Python using NumPy and PyTorch. Exact package versions and the final run commands should be recorded in requirements.txt and the relevant source scripts.

1. Clone this repository.
2. Install the dependencies listed in requirements.txt.
3. Obtain the PEMS08 data from its original distribution and follow the preprocessing instructions in the project source.
4. Run preprocessing to create the train, validation, test and adjacency artifacts.
5. Train the selected models and run the evaluation scripts.

**Note:** The full dataset, prepared NumPy arrays and model checkpoints may be too large for a normal Git repository. This repository should contain code, documentation and selected lightweight result figures; provide dataset download instructions rather than committing restricted or bulky raw data.

## Limitations and future work

- Validate results across multiple random seeds and report mean and standard deviation.
- Investigate other masking patterns and sensor-failure distributions.
- Compare additional graph forecasting architectures.
- Explore multivariate inputs using flow, speed and occupancy.
- Evaluate on additional PEMS datasets and, where possible, real sensor outage records.
- Improve reproducibility by pinning package versions and documenting exact commands and hardware.

## Team

This is a four-member academic project. Add each member's name, contribution, and preferred contact/profile link here before presenting the repository as the final team release.
