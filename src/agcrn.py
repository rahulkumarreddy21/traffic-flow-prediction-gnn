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
# 4. Convert to PyTorch tensors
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
# 5. DataLoaders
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
# 6. Adaptive Graph Convolution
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
# 7. AGCRN Cell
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
# 8. AGCRN Model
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

    def get_adaptive_adjacency(self):

        return self.cell.gate_conv.get_adaptive_adjacency()


# ============================================
# 9. Device
# ============================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing device:", device)


# ============================================
# 10. Create model
# ============================================

model = AGCRN(
    num_nodes=NUM_NODES,
    hidden_dim=HIDDEN_SIZE,
    embedding_size=EMBEDDING_SIZE
)

model = model.to(device)


# ============================================
# 11. Loss and optimizer
# ============================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================
# 12. Training
# ============================================

print("\nStarting AGCRN training...")

training_start = time.time()

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    for X_batch, Y_batch in train_loader:

        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)

        optimizer.zero_grad()

        predictions = model(
            X_batch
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
# Save trained model
# ============================================

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "agcrn_model.pth"

torch.save(
    model.state_dict(),
    MODEL_PATH
)

print("\nSaved AGCRN model:")
print(MODEL_PATH)

# ============================================
# 13. Test prediction
# ============================================

model.eval()

predictions_list = []
actual_list = []

inference_start = time.time()

with torch.no_grad():

    for X_batch, Y_batch in test_loader:

        X_batch = X_batch.to(device)

        predictions = model(
            X_batch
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
# 14. Convert to original scale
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
# 15. Prediction statistics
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


# Same MAPE threshold as other models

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
# 18. Adaptive graph inspection
# ============================================

adaptive_adjacency = (
    model.get_adaptive_adjacency()
    .detach()
    .cpu()
    .numpy()
)

print("\nAdaptive adjacency statistics:")

print(
    "Shape:",
    adaptive_adjacency.shape
)

print(
    "Minimum:",
    adaptive_adjacency.min()
)

print(
    "Maximum:",
    adaptive_adjacency.max()
)

print(
    "Mean:",
    adaptive_adjacency.mean()
)


# ============================================
# 19. Final results
# ============================================

print("\n========================================")
print("AGCRN RESULTS")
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