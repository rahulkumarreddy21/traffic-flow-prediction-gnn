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
# 4. Load adjacency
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
# 5. Add self-loops
# ============================================

# Self-loops allow each sensor to retain
# information about its own traffic state.

adjacency = adjacency.copy()

np.fill_diagonal(adjacency, 1.0)


# Normalize rows again after adding self-loops

row_sum = adjacency.sum(
    axis=1,
    keepdims=True
)

row_sum[row_sum == 0] = 1.0

adjacency = adjacency / row_sum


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

        # Aggregate neighboring node features

        x = torch.einsum(
            "ij,btjf->btif",
            adjacency,
            x
        )

        x = self.linear(x)

        return x


# ============================================
# 9. Temporal Gated Convolution
# ============================================

class TemporalGatedConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels * 2,
            kernel_size=(kernel_size, 1),
            padding=(kernel_size // 2, 0)
        )

    def forward(self, x):

        # x:
        # (batch, channels, time, nodes)

        x = self.conv(x)

        # Split into feature and gate

        features, gate = torch.chunk(
            x,
            2,
            dim=1
        )

        # Gated activation

        return features * torch.sigmoid(gate)


# ============================================
# 10. STGCN Block
# ============================================

class STGCNBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        hidden_channels,
        kernel_size
    ):
        super().__init__()

        self.temporal1 = TemporalGatedConv(
            in_channels,
            hidden_channels,
            kernel_size
        )

        self.graph_conv = GraphConvolution(
            hidden_channels,
            hidden_channels
        )

        self.temporal2 = TemporalGatedConv(
            hidden_channels,
            hidden_channels,
            kernel_size
        )

        self.residual = nn.Conv2d(
            in_channels,
            hidden_channels,
            kernel_size=1
        )

        self.norm = nn.BatchNorm2d(
            hidden_channels
        )

    def forward(self, x, adjacency):

        # x:
        # (batch, channels, time, nodes)

        residual = self.residual(x)

        # ------------------------------------
        # Temporal convolution
        # ------------------------------------

        x = self.temporal1(x)

        # ------------------------------------
        # Graph convolution
        # ------------------------------------

        # Convert:
        # (batch, channels, time, nodes)
        #
        # to:
        # (batch, time, nodes, channels)

        x = x.permute(
            0, 2, 3, 1
        )

        x = self.graph_conv(
            x,
            adjacency
        )

        x = torch.relu(x)

        # Back to:
        # (batch, channels, time, nodes)

        x = x.permute(
            0, 3, 1, 2
        )

        # ------------------------------------
        # Second temporal convolution
        # ------------------------------------

        x = self.temporal2(x)

        # ------------------------------------
        # Residual connection
        # ------------------------------------

        x = x + residual

        x = self.norm(x)

        return torch.relu(x)


# ============================================
# 11. STGCN V2 Model
# ============================================

class STGCNV2(nn.Module):

    def __init__(
        self,
        hidden_channels,
        kernel_size
    ):
        super().__init__()

        self.input_projection = nn.Conv2d(
            in_channels=1,
            out_channels=hidden_channels,
            kernel_size=1
        )

        self.block1 = STGCNBlock(
            hidden_channels,
            hidden_channels,
            kernel_size
        )

        self.block2 = STGCNBlock(
            hidden_channels,
            hidden_channels,
            kernel_size
        )

        self.output_layer = nn.Conv2d(
            hidden_channels,
            1,
            kernel_size=1
        )

    def forward(self, x, adjacency):

        # Input:
        # (batch, time, nodes)

        x = x.unsqueeze(1)

        # (batch, 1, time, nodes)

        x = self.input_projection(x)

        # ------------------------------------
        # STGCN Block 1
        # ------------------------------------

        x = self.block1(
            x,
            adjacency
        )

        # ------------------------------------
        # STGCN Block 2
        # ------------------------------------

        x = self.block2(
            x,
            adjacency
        )

        # ------------------------------------
        # Last time step
        # ------------------------------------

        x = x[:, :, -1:, :]

        # ------------------------------------
        # Output projection
        # ------------------------------------

        x = self.output_layer(x)

        # Shape:
        # (batch, 1, 1, nodes)

        x = x.squeeze(1)
        x = x.squeeze(1)

        # Shape:
        # (batch, nodes)

        return x


# ============================================
# 12. Device
# ============================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing device:", device)


# ============================================
# 13. Create model
# ============================================

model = STGCNV2(
    hidden_channels=HIDDEN_CHANNELS,
    kernel_size=KERNEL_SIZE
)

model = model.to(device)

adjacency = adjacency.to(device)


# ============================================
# 14. Loss and optimizer
# ============================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================
# 15. Training
# ============================================

print("\nStarting STGCN V2 training...")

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

# =========================================
# Save trained model
# =========================================

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "stgcn_v2_model.pth"

torch.save(model.state_dict(), MODEL_PATH)

print(f"\nModel saved to: {MODEL_PATH}")

# ============================================
# 16. Test prediction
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
# 17. Convert to original scale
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
# 18. Prediction sanity check
# ============================================

print("\nPrediction statistics:")
print(
    "Minimum:",
    predictions_original.min()
)

print(
    "Maximum:",
    predictions_original.max()
)

print(
    "Mean:",
    predictions_original.mean()
)

print(
    "Std:",
    predictions_original.std()
)

print("\nActual statistics:")

print(
    "Minimum:",
    actual_original.min()
)

print(
    "Maximum:",
    actual_original.max()
)

print(
    "Mean:",
    actual_original.mean()
)

print(
    "Std:",
    actual_original.std()
)


# ============================================
# 19. Metrics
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


# Same MAPE threshold used
# for the other models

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
# 20. Model information
# ============================================

parameter_count = sum(
    p.numel()
    for p in model.parameters()
)


# ============================================
# 21. Final results
# ============================================

print("\n========================================")
print("STGCN V2 RESULTS")
print("========================================")

print(
    f"MAE  : {mae:.4f}"
)

print(
    f"RMSE : {rmse:.4f}"
)

print(
    f"MAPE : {mape:.4f}%"
)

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