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

BATCH_SIZE = 32
HIDDEN_CHANNELS = 32
KERNEL_SIZE = 3
EPOCHS = 10
LEARNING_RATE = 0.001


# ============================================
# 3. Load forecasting data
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
# 4. Load STGCN adjacency matrix
# ============================================

adjacency = np.load(
    DATA_DIR / "PEMS08_stgcn_adjacency.npy"
)

print("\nAdjacency shape:", adjacency.shape)
print(
    "Non-zero connections:",
    np.count_nonzero(adjacency)
)


# ============================================
# 5. Convert adjacency to PyTorch tensor
# ============================================

adjacency = torch.tensor(
    adjacency,
    dtype=torch.float32
)


# ============================================
# 6. Convert data to tensors
# ============================================

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

Y_train = torch.tensor(
    Y_train,
    dtype=torch.float32
)

X_val = torch.tensor(
    X_val,
    dtype=torch.float32
)

Y_val = torch.tensor(
    Y_val,
    dtype=torch.float32
)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

Y_test = torch.tensor(
    Y_test,
    dtype=torch.float32
)


# ============================================
# 7. DataLoaders
# ============================================

train_dataset = TensorDataset(
    X_train,
    Y_train
)

val_dataset = TensorDataset(
    X_val,
    Y_val
)

test_dataset = TensorDataset(
    X_test,
    Y_test
)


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
# 8. Graph Convolution
# ============================================

class GraphConvolution(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):
        super().__init__()

        self.linear = nn.Linear(
            in_channels,
            out_channels
        )

    def forward(self, x, adjacency):

        # x:
        # (batch, time, nodes, features)

        # Aggregate information from
        # neighboring nodes.

        x = torch.einsum(
            "ij,btjf->btif",
            adjacency,
            x
        )

        x = self.linear(x)

        return x


# ============================================
# 9. STGCN Model
# ============================================

class STGCN(nn.Module):

    def __init__(
        self,
        num_nodes,
        hidden_channels,
        kernel_size
    ):
        super().__init__()

        self.num_nodes = num_nodes

        # First temporal convolution
        self.temporal1 = nn.Conv2d(
            in_channels=1,
            out_channels=hidden_channels,
            kernel_size=(kernel_size, 1),
            padding=(kernel_size // 2, 0)
        )

        # Graph convolution
        self.graph_conv = GraphConvolution(
            hidden_channels,
            hidden_channels
        )

        # Second temporal convolution
        self.temporal2 = nn.Conv2d(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            kernel_size=(kernel_size, 1),
            padding=(kernel_size // 2, 0)
        )

        # Final prediction layer
        self.output_layer = nn.Linear(
            hidden_channels,
            1
        )

        self.relu = nn.ReLU()

    def forward(self, x, adjacency):

        # Input:
        # (batch, time, nodes)

        # Add feature dimension
        x = x.unsqueeze(-1)

        # ------------------------------------
        # Temporal convolution 1
        # ------------------------------------

        # Convert:
        # (batch, time, nodes, 1)
        #
        # to:
        # (batch, 1, time, nodes)

        x = x.permute(
            0, 3, 1, 2
        )

        x = self.temporal1(x)

        x = self.relu(x)

        # Convert back:
        # (batch, time, nodes, hidden)

        x = x.permute(
            0, 2, 3, 1
        )

        # ------------------------------------
        # Graph convolution
        # ------------------------------------

        x = self.graph_conv(
            x,
            adjacency
        )

        x = self.relu(x)

        # ------------------------------------
        # Temporal convolution 2
        # ------------------------------------

        # (batch, time, nodes, hidden)
        #
        # → (batch, hidden, time, nodes)

        x = x.permute(
            0, 3, 1, 2
        )

        x = self.temporal2(x)

        x = self.relu(x)

        # ------------------------------------
        # Take last time step
        # ------------------------------------

        x = x[:, :, -1, :]

        # Shape:
        # (batch, hidden, nodes)

        x = x.permute(
            0, 2, 1
        )

        # Shape:
        # (batch, nodes, hidden)

        # ------------------------------------
        # Final prediction
        # ------------------------------------

        x = self.output_layer(x)

        # Shape:
        # (batch, nodes, 1)

        x = x.squeeze(-1)

        # Shape:
        # (batch, nodes)

        return x


# ============================================
# 10. Device
# ============================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing device:", device)


# ============================================
# 11. Create model
# ============================================

model = STGCN(
    num_nodes=170,
    hidden_channels=HIDDEN_CHANNELS,
    kernel_size=KERNEL_SIZE
)

model = model.to(device)

adjacency = adjacency.to(device)


# ============================================
# 12. Loss and optimizer
# ============================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================
# 13. Training
# ============================================

print("\nStarting STGCN training...")

training_start = time.time()

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    for X_batch, Y_batch in train_loader:

        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)

        optimizer.zero_grad()

        predictions = model(
            X_batch,
            adjacency
        )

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

            predictions = model(
                X_batch,
                adjacency
            )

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


# ============================================
# 14. Test prediction
# ============================================

model.eval()

predictions_list = []
actual_list = []

inference_start = time.time()

with torch.no_grad():

    for X_batch, Y_batch in test_loader:

        X_batch = X_batch.to(device)

        predictions = model(
            X_batch,
            adjacency
        )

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
# 15. Convert to original scale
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
# Prediction sanity check
# ============================================

print("\nPrediction statistics:")
print("Minimum:", predictions_original.min())
print("Maximum:", predictions_original.max())
print("Mean:", predictions_original.mean())
print("Std:", predictions_original.std())

print("\nActual statistics:")
print("Minimum:", actual_original.min())
print("Maximum:", actual_original.max())
print("Mean:", actual_original.mean())
print("Std:", actual_original.std())


# ============================================
# 16. Metrics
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


# Same MAPE threshold used for LSTM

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
# 17. Model information
# ============================================

parameter_count = sum(
    p.numel()
    for p in model.parameters()
)


# ============================================
# 18. Final results
# ============================================

print("\n========================================")
print("STGCN RESULTS")
print("========================================")

print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAPE : {mape:.4f}%")

print("\nEfficiency")
print("----------------------------------------")
print(
    f"Parameters     : {parameter_count:,}"
)

print(
    f"Training time  : {training_time:.2f} seconds"
)

print(
    f"Inference time : {inference_time:.2f} seconds"
)