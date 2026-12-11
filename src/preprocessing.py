import numpy as np
from pathlib import Path


# ============================================
# 1. Project paths
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# ============================================
# 2. Load traffic data
# ============================================

NPZ_PATH = DATA_DIR / "PEMS08.npz"

data_file = np.load(NPZ_PATH)

traffic_data = data_file["data"]

print("Original data shape:", traffic_data.shape)
print("Data type:", traffic_data.dtype)


# ============================================
# 3. Extract features
# ============================================

# Shape:
# time × sensors

flow = traffic_data[:, :, 0]
speed = traffic_data[:, :, 1]
occupancy = traffic_data[:, :, 2]

print("\nFlow shape:", flow.shape)
print("Speed shape:", speed.shape)
print("Occupancy shape:", occupancy.shape)


# ============================================
# 4. Forecasting configuration
# ============================================

INPUT_STEPS = 12
OUTPUT_STEPS = 1

print("\nInput time steps:", INPUT_STEPS)
print("Output time steps:", OUTPUT_STEPS)

print(
    "Input duration:",
    INPUT_STEPS * 5,
    "minutes"
)

print(
    "Prediction horizon:",
    OUTPUT_STEPS * 5,
    "minutes"
)


# ============================================
# 5. Create forecasting sequences
# ============================================

X = []
Y = []

for t in range(
    INPUT_STEPS,
    len(flow) - OUTPUT_STEPS + 1
):

    x = flow[
        t - INPUT_STEPS:t
    ]

    y = flow[
        t:t + OUTPUT_STEPS
    ]

    X.append(x)
    Y.append(y)


X = np.array(X)
Y = np.array(Y)


# ============================================
# 6. Remove output-step dimension
# ============================================

Y = Y[:, 0, :]

# ============================================
# 7. Chronological train/validation/test split
# ============================================

num_samples = len(X)

train_size = int(num_samples * 0.70)
val_size = int(num_samples * 0.15)

train_end = train_size
val_end = train_size + val_size

X_train = X[:train_end]
Y_train = Y[:train_end]

X_val = X[train_end:val_end]
Y_val = Y[train_end:val_end]

X_test = X[val_end:]
Y_test = Y[val_end:]


# ============================================
# 8. Print split sizes
# ============================================

print("\nDataset split:")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))

print("\nTraining shape:")
print("X_train:", X_train.shape)
print("Y_train:", Y_train.shape)

print("\nValidation shape:")
print("X_val:", X_val.shape)
print("Y_val:", Y_val.shape)

print("\nTest shape:")
print("X_test:", X_test.shape)
print("Y_test:", Y_test.shape)


# ============================================
# 9. Save split datasets
# ============================================

np.save(DATA_DIR / "X_train.npy", X_train)
np.save(DATA_DIR / "Y_train.npy", Y_train)

np.save(DATA_DIR / "X_val.npy", X_val)
np.save(DATA_DIR / "Y_val.npy", Y_val)

np.save(DATA_DIR / "X_test.npy", X_test)
np.save(DATA_DIR / "Y_test.npy", Y_test)

print("\nTrain/validation/test datasets saved.")

# ============================================
# 9. Normalize using training data only
# ============================================

train_mean = X_train.mean()
train_std = X_train.std()

print("\nNormalization statistics:")
print("Training mean:", train_mean)
print("Training std:", train_std)

if train_std == 0:
    train_std = 1.0

X_train = (X_train - train_mean) / train_std
X_val = (X_val - train_mean) / train_std
X_test = (X_test - train_mean) / train_std

Y_train = (Y_train - train_mean) / train_std
Y_val = (Y_val - train_mean) / train_std
Y_test = (Y_test - train_mean) / train_std


# ============================================
# 10. Check normalized values
# ============================================

print("\nNormalized training statistics:")
print("X_train mean:", X_train.mean())
print("X_train std:", X_train.std())

print("\nNormalized validation statistics:")
print("X_val mean:", X_val.mean())
print("X_val std:", X_val.std())

print("\nNormalized test statistics:")
print("X_test mean:", X_test.mean())
print("X_test std:", X_test.std())


# ============================================
# 11. Save normalized datasets
# ============================================

np.save(DATA_DIR / "X_train.npy", X_train)
np.save(DATA_DIR / "Y_train.npy", Y_train)

np.save(DATA_DIR / "X_val.npy", X_val)
np.save(DATA_DIR / "Y_val.npy", Y_val)

np.save(DATA_DIR / "X_test.npy", X_test)
np.save(DATA_DIR / "Y_test.npy", Y_test)

print("\nNormalized train/validation/test datasets saved.")