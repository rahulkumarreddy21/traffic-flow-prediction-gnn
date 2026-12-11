import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path


# ============================================================
# 1. Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================================
# 2. Configuration
# ============================================================

BATCH_SIZE = 32

TRAIN_MEAN = 230.2604056971067
TRAIN_STD = 145.88189130336525

HIDDEN_CHANNELS = 32
KERNEL_SIZE = 3

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "stgcn_v2_model.pth"

ADJACENCY_PATH = DATA_DIR / "PEMS08_stgcn_adjacency.npy"


# ============================================================
# 3. Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# 4. Graph Convolution
# ============================================================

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

        x = torch.einsum(
        "ij,btjf->btif",
        adjacency,
        x
    )

        x = self.linear(x)

        return x


# ============================================================
# 5. Temporal Gated Convolution
# ============================================================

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

        features, gate = torch.chunk(
            x,
            2,
            dim=1
        )

        return features * torch.sigmoid(gate)


# ============================================================
# 6. STGCN Block
# ============================================================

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

        # First temporal convolution
        x = self.temporal1(x)

        # Convert:
        # (batch, channels, time, nodes)
        # to:
        # (batch, time, nodes, channels)

        # Convert:
        # (batch, channels, time, nodes)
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

        # Second temporal convolution

        x = self.temporal2(x)

        # Residual connection

        x = x + residual

        x = self.norm(x)

        return torch.relu(x)


# ============================================================
# 7. STGCN V2 Model
# ============================================================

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

        x = self.block1(
            x,
            adjacency
        )

        x = self.block2(
            x,
            adjacency
        )

        # Take last time step

        x = x[:, :, -1, :]

        # Add time dimension again

        x = x.unsqueeze(2)

        x = self.output_layer(x)

        # (batch, 1, 1, nodes)

        x = x.squeeze(1)
        x = x.squeeze(1)

        return x


# ============================================================
# 8. Load adjacency matrix
# ============================================================

adjacency = np.load(
    ADJACENCY_PATH
).astype(np.float32)

# Add self-loops

adjacency = adjacency + np.eye(
    adjacency.shape[0],
    dtype=np.float32
)

# Row normalization

row_sum = adjacency.sum(
    axis=1,
    keepdims=True
)

adjacency = adjacency / np.maximum(
    row_sum,
    1e-8
)

adjacency = torch.tensor(
    adjacency,
    dtype=torch.float32
).to(device)

print("\nAdjacency shape:", adjacency.shape)


# ============================================================
# 9. Create model
# ============================================================

model = STGCNV2(
    hidden_channels=HIDDEN_CHANNELS,
    kernel_size=KERNEL_SIZE
).to(device)


# ============================================================
# 10. Load trained checkpoint
# ============================================================

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

print("\nLoaded model:")
print(MODEL_PATH)


# ============================================================
# 11. Load test data
# ============================================================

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
print("X_test          :", X_test.shape)
print("X_test_masked_10:", X_test_masked_10.shape)
print("X_test_masked_20:", X_test_masked_20.shape)
print("X_test_masked_30:", X_test_masked_30.shape)
print("Y_test          :", Y_test.shape)


# ============================================================
# 12. Evaluation function
# ============================================================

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

            predictions = model(
                X_batch,
                adjacency
            )

            predictions_list.append(
                predictions.cpu().numpy()
            )

    predictions = np.concatenate(
        predictions_list,
        axis=0
    )

    # Convert back to original traffic-flow scale

    predictions_original = (
        predictions * TRAIN_STD
    ) + TRAIN_MEAN

    actual_original = (
        Y_test * TRAIN_STD
    ) + TRAIN_MEAN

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


# ============================================================
# 13. Evaluate all masking levels
# ============================================================

print("\nEvaluating NORMAL test data...")

normal_mae, normal_rmse, normal_mape = evaluate_model(
    X_test
)

print("\nEvaluating 10% MASKED test data...")

masked_10_mae, masked_10_rmse, masked_10_mape = evaluate_model(
    X_test_masked_10
)

print("\nEvaluating 20% MASKED test data...")

masked_20_mae, masked_20_rmse, masked_20_mape = evaluate_model(
    X_test_masked_20
)

print("\nEvaluating 30% MASKED test data...")

masked_30_mae, masked_30_rmse, masked_30_mape = evaluate_model(
    X_test_masked_30
)


# ============================================================
# 14. Calculate degradation
# ============================================================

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


deg_10 = calculate_degradation(
    normal_mae,
    normal_rmse,
    normal_mape,
    masked_10_mae,
    masked_10_rmse,
    masked_10_mape
)

deg_20 = calculate_degradation(
    normal_mae,
    normal_rmse,
    normal_mape,
    masked_20_mae,
    masked_20_rmse,
    masked_20_mape
)

deg_30 = calculate_degradation(
    normal_mae,
    normal_rmse,
    normal_mape,
    masked_30_mae,
    masked_30_rmse,
    masked_30_mape
)


# ============================================================
# 15. Results
# ============================================================

print("\n")
print("=" * 70)
print("STGCN V2 ROBUSTNESS RESULTS")
print("=" * 70)


print("\n0% MASKING - NORMAL")
print("-" * 70)

print(f"MAE  : {normal_mae:.4f}")
print(f"RMSE : {normal_rmse:.4f}")
print(f"MAPE : {normal_mape:.4f}%")


print("\n10% SENSOR MASKING")
print("-" * 70)

print(f"MAE  : {masked_10_mae:.4f}")
print(f"RMSE : {masked_10_rmse:.4f}")
print(f"MAPE : {masked_10_mape:.4f}%")

print(f"MAE degradation  : {deg_10[0]:+.2f}%")
print(f"RMSE degradation : {deg_10[1]:+.2f}%")
print(f"MAPE degradation : {deg_10[2]:+.2f}%")


print("\n20% SENSOR MASKING")
print("-" * 70)

print(f"MAE  : {masked_20_mae:.4f}")
print(f"RMSE : {masked_20_rmse:.4f}")
print(f"MAPE : {masked_20_mape:.4f}%")

print(f"MAE degradation  : {deg_20[0]:+.2f}%")
print(f"RMSE degradation : {deg_20[1]:+.2f}%")
print(f"MAPE degradation : {deg_20[2]:+.2f}%")


print("\n30% SENSOR MASKING")
print("-" * 70)

print(f"MAE  : {masked_30_mae:.4f}")
print(f"RMSE : {masked_30_rmse:.4f}")
print(f"MAPE : {masked_30_mape:.4f}%")

print(f"MAE degradation  : {deg_30[0]:+.2f}%")
print(f"RMSE degradation : {deg_30[1]:+.2f}%")
print(f"MAPE degradation : {deg_30[2]:+.2f}%")


print("=" * 70)