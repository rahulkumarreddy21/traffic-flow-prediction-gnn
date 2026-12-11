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
RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================
# 2. Configuration
# ============================================

NUM_NODES = 170
INPUT_STEPS = 12

BATCH_SIZE = 32
HIDDEN_SIZE = 32
EMBEDDING_SIZE = 10

EPOCHS = 10
LEARNING_RATE = 0.001

# Proposed robustness improvement
TRAIN_MASK_RATIO = 0.10

# Separate checkpoint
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
# 4. Load data
# ============================================

X_train = np.load(
    DATA_DIR / "X_train.npy"
)

Y_train = np.load(
    DATA_DIR / "Y_train.npy"
)

X_val = np.load(
    DATA_DIR / "X_val.npy"
)

Y_val = np.load(
    DATA_DIR / "Y_val.npy"
)

print("\nData shapes:")
print("X_train:", X_train.shape)
print("Y_train:", Y_train.shape)

print("X_val  :", X_val.shape)
print("Y_val  :", Y_val.shape)


# ============================================
# 5. Convert to PyTorch tensors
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


# ============================================
# 6. DataLoaders
# ============================================

train_dataset = TensorDataset(
    X_train,
    Y_train
)

val_dataset = TensorDataset(
    X_val,
    Y_val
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


# ============================================
# 7. Training-time sensor masking
# ============================================

def apply_sensor_masking(
    X,
    mask_ratio=TRAIN_MASK_RATIO
):
    """
    Randomly masks the same sensor nodes across
    all 12 historical time steps.

    Masked values are set to 0, which corresponds
    to the training mean after normalization.
    """

    batch_size = X.size(0)

    num_masked = int(
        NUM_NODES * mask_ratio
    )

    masked_sensor_indices = torch.randperm(
        NUM_NODES,
        device=X.device
    )[:num_masked]

    X_masked = X.clone()

    X_masked[
        :,
        :,
        masked_sensor_indices
    ] = 0.0

    return X_masked


# ============================================
# 8. Adaptive Graph Convolution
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
# 9. AGCRN Cell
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

        new_hidden = (
            update_gate * hidden
            +
            (1 - update_gate) * candidate
        )

        return new_hidden


# ============================================
# 10. AGCRN Model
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

        # Process all 12 historical time steps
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

        prediction = prediction.squeeze(-1)

        return prediction


# ============================================
# 11. Create model
# ============================================

model = AGCRN(
    num_nodes=NUM_NODES,
    hidden_dim=HIDDEN_SIZE,
    embedding_size=EMBEDDING_SIZE
).to(device)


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

print("\nStarting ROBUST AGCRN training...")
print(
    f"Training sensor masking: "
    f"{TRAIN_MASK_RATIO * 100:.0f}%"
)

training_start = time.time()

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    for X_batch, Y_batch in train_loader:

        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)

        # ----------------------------------------
        # Apply random sensor masking
        # ----------------------------------------

        X_batch_masked = apply_sensor_masking(
            X_batch
        )

        optimizer.zero_grad()

        predictions = model(
            X_batch_masked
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

            # Validation remains CLEAN
            predictions = model(
                X_batch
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
# 14. Save robust model
# ============================================

torch.save(
    model.state_dict(),
    MODEL_PATH
)

print("\nSaved ROBUST AGCRN model:")
print(MODEL_PATH)

print(
    f"Training time: "
    f"{training_time:.2f} seconds"
)