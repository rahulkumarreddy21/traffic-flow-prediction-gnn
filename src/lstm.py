import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
import time


# ============================================
# 1. Project paths
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# ============================================
# 2. Configuration
# ============================================

BATCH_SIZE = 64
HIDDEN_SIZE = 64
NUM_LAYERS = 2
EPOCHS = 10
LEARNING_RATE = 0.001


# ============================================
# 3. Load data
# ============================================

X_train = np.load(DATA_DIR / "X_train.npy")
Y_train = np.load(DATA_DIR / "Y_train.npy")

X_val = np.load(DATA_DIR / "X_val.npy")
Y_val = np.load(DATA_DIR / "Y_val.npy")

X_test = np.load(DATA_DIR / "X_test.npy")
Y_test = np.load(DATA_DIR / "Y_test.npy")


print("X_train:", X_train.shape)
print("Y_train:", Y_train.shape)

print("X_val:", X_val.shape)
print("Y_val:", Y_val.shape)

print("X_test:", X_test.shape)
print("Y_test:", Y_test.shape)


# ============================================
# 4. Convert NumPy → PyTorch tensors
# ============================================

X_train = torch.tensor(X_train, dtype=torch.float32)
Y_train = torch.tensor(Y_train, dtype=torch.float32)

X_val = torch.tensor(X_val, dtype=torch.float32)
Y_val = torch.tensor(Y_val, dtype=torch.float32)

X_test = torch.tensor(X_test, dtype=torch.float32)
Y_test = torch.tensor(Y_test, dtype=torch.float32)


# ============================================
# 5. DataLoaders
# ============================================

train_dataset = TensorDataset(X_train, Y_train)
val_dataset = TensorDataset(X_val, Y_val)
test_dataset = TensorDataset(X_test, Y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================
# 6. LSTM Model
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

        # x shape:
        # (batch, 12, 170)

        output, (hidden, cell) = self.lstm(x)

        # Take output from last time step
        last_output = output[:, -1, :]

        # Convert hidden representation
        # into 170 predicted sensor values
        prediction = self.fc(last_output)

        return prediction


# ============================================
# 7. Device
# ============================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing device:", device)


# ============================================
# 8. Create model
# ============================================

model = LSTMModel(
    input_size=170,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    output_size=170
)

model = model.to(device)


# ============================================
# 9. Loss and optimizer
# ============================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================
# 10. Training
# ============================================

print("\nStarting training...")

training_start = time.time()

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    for X_batch, Y_batch in train_loader:

        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)

        optimizer.zero_grad()

        predictions = model(X_batch)

        loss = criterion(
            predictions,
            Y_batch
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # ========================================
    # Validation
    # ========================================

    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for X_batch, Y_batch in val_loader:

            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)

            predictions = model(X_batch)

            loss = criterion(
                predictions,
                Y_batch
            )

            val_loss += loss.item()

    val_loss /= len(val_loader)


    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} "
        f"Val Loss: {val_loss:.6f}"
    )


training_time = time.time() - training_start

# =========================================
# Save trained model
# =========================================

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "lstm_model.pth"

torch.save(model.state_dict(), MODEL_PATH)

print(f"\nModel saved to: {MODEL_PATH}")


# ============================================
# 11. Test prediction
# ============================================

model.eval()

predictions_list = []
actual_list = []

inference_start = time.time()

with torch.no_grad():

    for X_batch, Y_batch in test_loader:

        X_batch = X_batch.to(device)

        predictions = model(X_batch)

        predictions_list.append(
            predictions.cpu().numpy()
        )

        actual_list.append(
            Y_batch.numpy()
        )

inference_time = time.time() - inference_start


predictions = np.concatenate(
    predictions_list,
    axis=0
)

actual = np.concatenate(
    actual_list,
    axis=0
)


# ============================================
# 12. Convert back to original scale
# ============================================

TRAIN_MEAN = 230.2604056971067
TRAIN_STD = 145.88189130336525

predictions_original = (
    predictions * TRAIN_STD
    + TRAIN_MEAN
)

actual_original = (
    actual * TRAIN_STD
    + TRAIN_MEAN
)


# ============================================
# 13. Calculate metrics
# ============================================

mae = np.mean(
    np.abs(
        predictions_original
        - actual_original
    )
)

rmse = np.sqrt(
    np.mean(
        (
            predictions_original
            - actual_original
        ) ** 2
    )
)


# Exclude zero actual values from MAPE

mape_mask = actual_original >= 10

mape = np.mean(
    np.abs(
        (
            actual_original[mape_mask]
            - predictions_original[mape_mask]
        )
        /
        actual_original[mape_mask]
    )
) * 100


# ============================================
# 14. Model information
# ============================================

parameter_count = sum(
    p.numel()
    for p in model.parameters()
)


# ============================================
# 15. Final results
# ============================================

print("\n========================================")
print("LSTM RESULTS")
print("========================================")

print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAPE : {mape:.4f}%")

print("\nEfficiency")
print("----------------------------------------")
print(f"Parameters     : {parameter_count:,}")
print(f"Training time  : {training_time:.2f} seconds")
print(f"Inference time : {inference_time:.2f} seconds")

