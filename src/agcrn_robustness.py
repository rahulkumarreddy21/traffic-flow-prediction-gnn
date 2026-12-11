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

NUM_NODES = 170
HIDDEN_SIZE = 32
EMBEDDING_SIZE = 10

BATCH_SIZE = 32

TRAIN_MEAN = 230.2604056971067
TRAIN_STD = 145.88189130336525

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "agcrn_model.pth"


# ============================================
# 3. Device
# ============================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================
# 4. Adaptive Graph Convolution
# ============================================

class AdaptiveGraphConv(nn.Module):

    def __init__(
        self,
        input_dim,
        output_dim,
        num_nodes,
        embedding_size
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.embedding_size = embedding_size

        # Learnable node embeddings
        self.node_embeddings = nn.Parameter(
            torch.randn(
                num_nodes,
                embedding_size
            )
        )

        # Feature transformation
        self.linear = nn.Linear(
            input_dim,
            output_dim
        )

    def get_adaptive_adjacency(self):

        # Node embeddings:
        # (N, embedding_size)

        similarity = torch.matmul(
            self.node_embeddings,
            self.node_embeddings.transpose(0, 1)
        )

        # Keep values positive and normalize
        adjacency = torch.softmax(
            torch.relu(similarity),
            dim=1
        )

        return adjacency

    def forward(self, x):

        # x:
        # (batch, nodes, features)

        adjacency = self.get_adaptive_adjacency()

        # Aggregate information from
        # learned neighboring relationships

        x = torch.einsum(
            "ij,bjf->bif",
            adjacency,
            x
        )

        x = self.linear(x)

        return x


# ============================================
# 5. AGCRN Cell
# ============================================

class AGCRNCell(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_nodes,
        embedding_size
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Update and reset gates
        self.gate_conv = AdaptiveGraphConv(
            input_dim + hidden_dim,
            2 * hidden_dim,
            num_nodes,
            embedding_size
        )

        # Candidate hidden state
        self.update_conv = AdaptiveGraphConv(
            input_dim + hidden_dim,
            hidden_dim,
            num_nodes,
            embedding_size
        )

    def forward(self, x, hidden):

        # x:
        # (batch, nodes, input_dim)

        # hidden:
        # (batch, nodes, hidden_dim)

        combined = torch.cat(
            [x, hidden],
            dim=-1
        )

        gates = self.gate_conv(
            combined
        )

        reset_gate, update_gate = torch.chunk(
            gates,
            2,
            dim=-1
        )

        reset_gate = torch.sigmoid(
            reset_gate
        )

        update_gate = torch.sigmoid(
            update_gate
        )

        # Reset hidden state
        reset_hidden = (
            reset_gate * hidden
        )

        candidate_input = torch.cat(
            [x, reset_hidden],
            dim=-1
        )

        candidate = self.update_conv(
            candidate_input
        )

        candidate = torch.tanh(
            candidate
        )

        # GRU-style update
        new_hidden = (
            update_gate * hidden
            +
            (1 - update_gate) * candidate
        )

        return new_hidden


# ============================================
# 6. AGCRN Model
# ============================================

class AGCRN(nn.Module):

    def __init__(
        self,
        num_nodes,
        hidden_dim,
        embedding_size
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim

        self.cell = AGCRNCell(
            input_dim=1,
            hidden_dim=hidden_dim,
            num_nodes=num_nodes,
            embedding_size=embedding_size
        )

        self.output_layer = nn.Linear(
            hidden_dim,
            1
        )

    def forward(self, x):

        # x:
        # (batch, time, nodes)

        batch_size = x.size(0)

        hidden = torch.zeros(
            batch_size,
            self.num_nodes,
            self.hidden_dim,
            device=x.device
        )

        # Process the 12 historical time steps
        for t in range(x.size(1)):

            current_x = x[:, t, :]

            # (batch, nodes)
            # → (batch, nodes, 1)

            current_x = current_x.unsqueeze(-1)

            hidden = self.cell(
                current_x,
                hidden
            )

        # Predict next time step
        prediction = self.output_layer(
            hidden
        )

        # (batch, nodes, 1)
        # → (batch, nodes)

        prediction = prediction.squeeze(-1)

        return prediction


# ============================================
# 7. Create model
# ============================================

model = AGCRN(
    num_nodes=NUM_NODES,
    hidden_dim=HIDDEN_SIZE,
    embedding_size=EMBEDDING_SIZE
).to(device)


# ============================================
# 8. Load trained checkpoint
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
# 9. Load test data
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
print("X_test          :", X_test.shape)
print("X_test_masked_10:", X_test_masked_10.shape)
print("X_test_masked_20:", X_test_masked_20.shape)
print("X_test_masked_30:", X_test_masked_30.shape)
print("Y_test          :", Y_test.shape)

# ============================================
# 10. Evaluation function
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

            predictions = model(
                X_batch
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


# ============================================
# 11. Evaluate all masking levels
# ============================================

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


# ============================================
# 12. Calculate degradation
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


# ============================================
# 13. Results
# ============================================

print("\n")
print("=" * 70)
print("AGCRN ROBUSTNESS RESULTS")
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