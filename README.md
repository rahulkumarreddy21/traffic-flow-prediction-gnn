# Traffic Flow Prediction Using Graph Neural Networks

A deep-learning project for short-term traffic-flow forecasting on the PEMS08 highway sensor network, with experiments on model performance under simulated sensor failures.

## Project overview

The project compares temporal and graph-based forecasting approaches and investigates whether sensor-masking augmentation can improve prediction robustness when traffic-sensor observations are unavailable.

## Dataset and forecasting task

- **Dataset:** PEMS08
- **Traffic sensors / graph nodes:** 170
- **Original time steps:** 17,856
- **Sampling interval:** 5 minutes
- **Features in the source dataset:** flow, speed and occupancy
- **Target used in the reported experiments:** traffic flow (univariate)
- **Input window:** 12 historical time steps (60 minutes)
- **Prediction horizon:** next 5-minute time step

The prepared forecasting arrays have these shapes:

| Split | Input | Target |
|---|---:|---:|
| Train | `(12490, 12, 170)` | `(12490, 170)` |
| Validation | `(2676, 12, 170)` | `(2676, 170)` |
| Test | `(2678, 12, 170)` | `(2678, 170)` |

The split is chronological: 70% training, 15% validation and the remaining 15% testing.

## Physical sensor graph

The graph file contains 295 directed edge records. After removing 18 duplicate directed `from` / `to` records, 277 unique directed edges remain across 170 sensor nodes. The graph is represented by a 170 × 170 adjacency matrix for graph-based models.

## Models compared

- **Historical Average and Persistence:** baseline predictors.
- **LSTM:** learns temporal patterns from the 12-step input sequence.
- **STGCN:** an additional spatio-temporal graph convolution implementation.
- **STGCN V2:** temporal gated convolutions combined with graph-based information aggregation over the physical adjacency matrix.
- **AGCRN:** recurrent graph model using learnable node embeddings to construct an adaptive adjacency.
- **Robust AGCRN:** AGCRN trained with 10% random sensor-masking augmentation.

## Sensor-masking robustness experiment

The test inputs are evaluated under four conditions: 0%, 10%, 20% and 30% sensor masking. These are simulated sensor outages, not tests on a live deployed traffic network.

The Robust AGCRN model is trained using 10% sensor masking and evaluated at all four masking levels.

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

The results show a clean-accuracy / robustness trade-off: original AGCRN has the best clean-test scores, while Robust AGCRN has lower MAE than the original AGCRN under the tested 10%, 20% and 30% masking conditions.

## Efficiency measurements

| Model | Parameters | Training time (s) | Inference time (s) |
|---|---:|---:|---:|
| LSTM | 104746 | 12.14 | 0.07 |
| STGCN V2 | 29281 | 919.21 | 3.92 |
| AGCRN | 6697 | 332.40 | 2.27 |
| Robust AGCRN | 6697 | 456.16 | 2.02 |

Times are the measurements recorded in the project's CPU experiments. They are environment-dependent and should not be treated as hardware-independent benchmarks.

## Repository structure

```text
traffic-flow-prediction-gnn/
├── data/
│   ├── PEMS08.npz
│   ├── PEMS08.csv
│   └── README.md
├── models/
│   ├── lstm_model.pth
│   ├── stgcn_v2_model.pth
│   ├── agcrn_model.pth
│   ├── agcrn_robust_model.pth
│   └── README.md
├── results/
│   ├── clean_results.csv
│   ├── robustness_results.csv
│   ├── efficiency_results.csv
│   ├── result plots
│   └── README.md
├── src/
│   ├── eda.py
│   ├── preprocessing.py
│   ├── graph.py
│   ├── baselines.py
│   ├── lstm.py
│   ├── lstm_robustness.py
│   ├── stgcn.py
│   ├── stgcn_v2.py
│   ├── stgcn_v2_robustness.py
│   ├── agcrn.py
│   ├── agcrn_robustness.py
│   ├── agcrn_robust_train.py
│   ├── agcrn_robust_evaluation.py
│   ├── agcrn_robust_efficiency.py
│   ├── create_robustness_data.py
│   └── README.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup and execution

1. Clone the repository and install dependencies:

   `pip install -r requirements.txt`

2. The PEMS08 traffic archive is included at `data/PEMS08.npz`. The original directed graph edge list is included at `data/PEMS08.csv`. Check the dataset's original terms before redistributing it outside this repository.

3. Run exploratory analysis, preprocessing and graph construction:

   `python src/eda.py`

   `python src/preprocessing.py`

   `python src/graph.py`

4. Run the baseline and model scripts from the repository root. For example:

   `python src/baselines.py`

   `python src/lstm.py`

   `python src/stgcn_v2.py`

   `python src/agcrn.py`

5. Generate robustness test inputs with `python src/create_robustness_data.py`. This creates 10%, 20% and 30% masked test arrays.

6. For Robust AGCRN, train the model with `python src/agcrn_robust_train.py`, then evaluate it with `python src/agcrn_robust_evaluation.py`. Existing checkpoints are stored in `models/`; training scripts save updated checkpoints there.

The model scripts expect prepared NumPy arrays under `data/`, trained checkpoints under `models/`, and reported CSV/plot outputs under `results/`. Run preprocessing and graph construction before model training. Generate masked test arrays before running robustness evaluations. See `data/README.md` and `src/README.md` for details.

## Evaluation metrics

- **MAE:** mean absolute prediction error.
- **RMSE:** root mean squared prediction error, which penalizes larger errors more strongly.
- **MAPE:** mean absolute percentage error. The neural-model evaluation scripts exclude target values below 10 from the MAPE calculation to avoid unstable percentages near zero.

## Team

- **Digvijay Dodde:** Dataset overview and baseline experiments.
- **Molaka Rahul Kumar Reddy:** STGCN implementation and results.
- **Korla Benarjy Chowdary:** LSTM implementation and results.
- **Metta Chanakya:** AGCRN, Robust AGCRN and robustness experiments.

## Limitations and future work

- Validate results across multiple random seeds and report mean and standard deviation.
- Investigate other masking patterns and sensor-failure distributions.
- Compare additional graph forecasting architectures.
- Explore multivariate inputs using flow, speed and occupancy.
- Evaluate on additional PEMS datasets and, where possible, real sensor outage records.
- Pin package versions and document exact commands and hardware for stronger reproducibility.
