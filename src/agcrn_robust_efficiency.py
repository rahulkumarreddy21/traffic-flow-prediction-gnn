import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import time


# ============================================
# 1. Project paths
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================
# 2. Configuration
# ============================================

NUM_NODES = 170
HIDDEN_SIZE = 32
EMBEDDING_SIZE = 10
BATCH_SIZE = 32

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "agcrn_robust_model.pth"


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

        self.node_embeddings = nn.Parameter(
            torch.randn(
                num_nodes,
                embedding_size
            )
        )

        self.linear = nn.Linear(
            input_dim,
            output_dim
        )

    def get_adaptive_adjacency(self):

        similarity = torch.matmul(
            self.node_embeddings,
            self.node_embeddings.transpose(0, 1)
        )

        adjacency = torch.softmax(
            torch.relu(similarity),
            dim=1
        )

        return adjacency

    def forward(self, x):

        adjacency = self.get_adaptive_adjacency()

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

        self.gate_conv = AdaptiveGraphConv(
            input_dim + hidden_dim,
            2 * hidden_dim,
            num_nodes,
            embedding_size
        )

        self.update_conv = AdaptiveGraphConv(
            input_dim + hidden_dim,
            hidden_dim,
            num_nodes,
            embedding_size
        )

    def forward(self, x, hidden):

        combined = torch.cat(
            [x, hidden],
            dim=-1
        )

        gates = self.gate_conv(combined)

        reset_gate, update_gate = torch.chunk(
            gates,
            2,
            dim=-1
        )

        reset_gate = torch.sigmoid(reset_gate)
        update_gate = torch.sigmoid(update_gate)

        reset_hidden = reset_gate * hidden

        candidate_input = torch.cat(
            [x, reset_hidden],
            dim=-1
        )

        candidate = self.update_conv(
            candidate_input
        )

        candidate = torch.tanh(candidate)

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

        batch_size = x.size(0)

        hidden = torch.zeros(
            batch_size,
            self.num_nodes,
            self.hidden_dim,
            device=x.device
        )

        for t in range(x.size(1)):

            current_x = x[:, t, :]

            current_x = current_x.unsqueeze(-1)

            hidden = self.cell(
                current_x,
                hidden
            )

        prediction = self.output_layer(
            hidden
        )

        return prediction.squeeze(-1)


# ============================================
# 7. Load test data
# ============================================

X_test = np.load(
    DATA_DIR / "X_test.npy"
)

Y_test = np.load(
    DATA_DIR / "Y_test.npy"
)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

Y_test = torch.tensor(
    Y_test,
    dtype=torch.float32
)

test_dataset = TensorDataset(
    X_test,
    Y_test
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================
# 8. Create and load model
# ============================================

model = AGCRN(
    num_nodes=NUM_NODES,
    hidden_dim=HIDDEN_SIZE,
    embedding_size=EMBEDDING_SIZE
).to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

print("\nLoaded robust AGCRN:")
print(MODEL_PATH)


# ============================================
# 9. Parameter count
# ============================================

parameter_count = sum(
    p.numel()
    for p in model.parameters()
)

print("\nModel parameters:")
print(f"{parameter_count:,}")


# ============================================
# 10. Inference timing
# ============================================

print("\nMeasuring inference time...")

# Warm-up
with torch.no_grad():

    for X_batch, _ in test_loader:

        X_batch = X_batch.to(device)

        _ = model(X_batch)

        break


# Actual timing
inference_start = time.time()

with torch.no_grad():

    for X_batch, _ in test_loader:

        X_batch = X_batch.to(device)

        _ = model(X_batch)


inference_time = time.time() - inference_start


# ============================================
# 11. Final efficiency results
# ============================================

print("\n")
print("=" * 60)
print("ROBUST AGCRN EFFICIENCY RESULTS")
print("=" * 60)

print(
    f"\nParameters     : {parameter_count:,}"
)

print(
    f"Training time  : 456.16 seconds"
)

print(
    f"Inference time : {inference_time:.2f} seconds"
)

print("=" * 60)