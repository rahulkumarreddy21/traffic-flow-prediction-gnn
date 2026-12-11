import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path


# ============================================
# 1. Project paths
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================
# 2. Configuration
# ============================================

BATCH_SIZE = 64
HIDDEN_SIZE = 64
NUM_LAYERS = 2

NUM_NODES = 170

TRAIN_MEAN = 230.2604056971067
TRAIN_STD = 145.88189130336525

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "lstm_model.pth"


# ============================================
# 3. Device
# ============================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# ============================================
# 4. LSTM Model
# ============================================

class LSTMModel(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        output_size
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(
            hidden_size,
            output_size
        )

    def forward(self, x):

        # x:
        # (batch, 12, 170)

        output, (hidden, cell) = self.lstm(x)

        # Take output from last time step
        last_output = output[:, -1, :]

        # Predict 170 sensor values
        prediction = self.fc(last_output)

        return prediction


# ============================================
# 5. Create model
# ============================================

model = LSTMModel(
    input_size=NUM_NODES,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    output_size=NUM_NODES
).to(device)


# ============================================
# 6. Load trained checkpoint
# ============================================

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

print("\nLoaded model:")
print(MODEL_PATH)


# ============================================
# 7. Load test data
# ============================================

X_test = np.load(
    DATA_DIR / "X_test.npy"
)

X_test_masked_10 = np.load(
    DATA_DIR / "X_test_masked_10.npy"
)

X_test_masked_20 = np.load(
    DATA_DIR / "X_test_masked_20.npy"
)

X_test_masked_30 = np.load(
    DATA_DIR / "X_test_masked_30.npy"
)

Y_test = np.load(
    DATA_DIR / "Y_test.npy"
)


print("\nData shapes:")
print("X_test        :", X_test.shape)
print("X_test_masked_10:", X_test_masked_10.shape)
print("X_test_masked_20:", X_test_masked_20.shape)
print("X_test_masked_30:", X_test_masked_30.shape)
print("Y_test        :", Y_test.shape)


# ============================================
# 8. Evaluation function
# ============================================

def evaluate_model(X):

    dataset = TensorDataset(
        torch.tensor(
            X,
            dtype=torch.float32
        )
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    predictions_list = []

    with torch.no_grad():

        for (X_batch,) in loader:

            X_batch = X_batch.to(device)

            predictions = model(X_batch)

            predictions_list.append(
                predictions.cpu().numpy()
            )

    predictions = np.concatenate(
        predictions_list,
        axis=0
    )

    # Convert normalized values
    # back to original traffic-flow scale

    predictions_original = (
        predictions * TRAIN_STD
        + TRAIN_MEAN
    )

    actual_original = (
        Y_test * TRAIN_STD
        + TRAIN_MEAN
    )

    # MAE
    mae = np.mean(
        np.abs(
            predictions_original
            - actual_original
        )
    )

    # RMSE
    rmse = np.sqrt(
        np.mean(
            (
                predictions_original
                - actual_original
            ) ** 2
        )
    )

    # MAPE
    mape_mask = actual_original >= 10

    mape = np.mean(
        np.abs(
            (
                actual_original[mape_mask]
                - predictions_original[mape_mask]
            )
            / actual_original[mape_mask]
        )
    ) * 100

    return mae, rmse, mape


# ============================================
# 9. Evaluate all conditions
# ============================================

print("\nEvaluating NORMAL test data...")

normal_mae, normal_rmse, normal_mape = evaluate_model(
    X_test
)


print("\nEvaluating 10% MASKED test data...")

masked10_mae, masked10_rmse, masked10_mape = evaluate_model(
    X_test_masked_10
)


print("\nEvaluating 20% MASKED test data...")

masked20_mae, masked20_rmse, masked20_mape = evaluate_model(
    X_test_masked_20
)


print("\nEvaluating 30% MASKED test data...")

masked30_mae, masked30_rmse, masked30_mape = evaluate_model(
    X_test_masked_30
)


# ============================================
# 10. Calculate degradation
# ============================================

def calculate_degradation(
    normal_mae,
    normal_rmse,
    normal_mape,
    masked_mae,
    masked_rmse,
    masked_mape
):

    mae_degradation = (
        (masked_mae - normal_mae)
        / normal_mae
    ) * 100

    rmse_degradation = (
        (masked_rmse - normal_rmse)
        / normal_rmse
    ) * 100

    mape_degradation = (
        (masked_mape - normal_mape)
        / normal_mape
    ) * 100

    return (
        mae_degradation,
        rmse_degradation,
        mape_degradation
    )


deg10 = calculate_degradation(
    normal_mae,
    normal_rmse,
    normal_mape,
    masked10_mae,
    masked10_rmse,
    masked10_mape
)

deg20 = calculate_degradation(
    normal_mae,
    normal_rmse,
    normal_mape,
    masked20_mae,
    masked20_rmse,
    masked20_mape
)

deg30 = calculate_degradation(
    normal_mae,
    normal_rmse,
    normal_mape,
    masked30_mae,
    masked30_rmse,
    masked30_mape
)


# ============================================
# 11. Results
# ============================================

print("\n")
print("=" * 70)
print("LSTM ROBUSTNESS RESULTS")
print("=" * 70)


print("\n0% MASKING - NORMAL")
print("-" * 70)

print(f"MAE  : {normal_mae:.4f}")
print(f"RMSE : {normal_rmse:.4f}")
print(f"MAPE : {normal_mape:.4f}%")


print("\n10% SENSOR MASKING")
print("-" * 70)

print(f"MAE  : {masked10_mae:.4f}")
print(f"RMSE : {masked10_rmse:.4f}")
print(f"MAPE : {masked10_mape:.4f}%")

print(
    f"MAE degradation  : {deg10[0]:+.2f}%"
)

print(
    f"RMSE degradation : {deg10[1]:+.2f}%"
)

print(
    f"MAPE degradation : {deg10[2]:+.2f}%"
)


print("\n20% SENSOR MASKING")
print("-" * 70)

print(f"MAE  : {masked20_mae:.4f}")
print(f"RMSE : {masked20_rmse:.4f}")
print(f"MAPE : {masked20_mape:.4f}%")

print(
    f"MAE degradation  : {deg20[0]:+.2f}%"
)

print(
    f"RMSE degradation : {deg20[1]:+.2f}%"
)

print(
    f"MAPE degradation : {deg20[2]:+.2f}%"
)


print("\n30% SENSOR MASKING")
print("-" * 70)

print(f"MAE  : {masked30_mae:.4f}")
print(f"RMSE : {masked30_rmse:.4f}")
print(f"MAPE : {masked30_mape:.4f}%")

print(
    f"MAE degradation  : {deg30[0]:+.2f}%"
)

print(
    f"RMSE degradation : {deg30[1]:+.2f}%"
)

print(
    f"MAPE degradation : {deg30[2]:+.2f}%"
)


print("\n" + "=" * 70)