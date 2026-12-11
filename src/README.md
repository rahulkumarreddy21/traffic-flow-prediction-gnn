# Source scripts

The following training and evaluation scripts are currently included:

- `lstm.py`: LSTM training and clean-test evaluation.
- `stgcn_v2.py`: STGCN V2 training and clean-test evaluation.
- `stgcn_v2_robustness.py`: STGCN V2 evaluation with sensor masking.
- `agcrn.py`: adaptive graph recurrent model training and clean-test evaluation.
- `agcrn_robustness.py`: AGCRN sensor-masking robustness evaluation.

The scripts expect the prepared files described in `data/README.md`. Check each script's configuration and paths before running it. Some project utilities used during data preparation and exploratory analysis may still need to be added from the local project folder.
