import numpy as np
from pathlib import Path


# ============================================
# 1. Project paths
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# ============================================
# 2. Load data
# ============================================

X_train = np.load(DATA_DIR / "X_train.npy")
Y_train = np.load(DATA_DIR / "Y_train.npy")

X_test = np.load(DATA_DIR / "X_test.npy")
Y_test = np.load(DATA_DIR / "Y_test.npy")

print("X_train shape:", X_train.shape)
print("Y_train shape:", Y_train.shape)

print("X_test shape:", X_test.shape)
print("Y_test shape:", Y_test.shape)


# ============================================
# 3. Training normalization statistics
# ============================================

TRAIN_MEAN = 230.2604056971067
TRAIN_STD = 145.88189130336525


# ============================================
# 4. Convert test data to original scale
# ============================================

Y_test_original = (
    Y_test * TRAIN_STD
    + TRAIN_MEAN
)


# ============================================
# 5. Persistence Baseline
# ============================================

predictions_persistence_normalized = X_test[:, -1, :]

predictions_persistence = (
    predictions_persistence_normalized
    * TRAIN_STD
    + TRAIN_MEAN
)


# ============================================
# 6. Persistence metrics
# ============================================

mae_persistence = np.mean(
    np.abs(
        predictions_persistence
        - Y_test_original
    )
)

rmse_persistence = np.sqrt(
    np.mean(
        (
            predictions_persistence
            - Y_test_original
        ) ** 2
    )
)

non_zero_mask = np.abs(Y_test_original) > 1e-8

mape_persistence = np.mean(
    np.abs(
        (
            Y_test_original[non_zero_mask]
            - predictions_persistence[non_zero_mask]
        )
        /
        Y_test_original[non_zero_mask]
    )
) * 100


# ============================================
# 7. Historical Average Baseline
# ============================================

# Calculate average flow for each sensor
# using TRAINING INPUT DATA only.

sensor_mean_normalized = X_train.mean(
    axis=(0, 1)
)

print("\nSensor mean shape:",
      sensor_mean_normalized.shape)


# Convert sensor averages back to original scale

sensor_mean = (
    sensor_mean_normalized
    * TRAIN_STD
    + TRAIN_MEAN
)


# Repeat the 170 sensor averages for
# every test sample

predictions_average = np.tile(
    sensor_mean,
    (len(Y_test_original), 1)
)


print("Historical average prediction shape:",
      predictions_average.shape)


# ============================================
# 8. Historical Average metrics
# ============================================

mae_average = np.mean(
    np.abs(
        predictions_average
        - Y_test_original
    )
)

rmse_average = np.sqrt(
    np.mean(
        (
            predictions_average
            - Y_test_original
        ) ** 2
    )
)

mape_average = np.mean(
    np.abs(
        (
            Y_test_original[non_zero_mask]
            - predictions_average[non_zero_mask]
        )
        /
        Y_test_original[non_zero_mask]
    )
) * 100


# ============================================
# 9. Print results
# ============================================

print("\n========================================")
print("BASELINE RESULTS")
print("========================================")

print("\nPersistence / Last Value")
print("------------------------")
print("MAE :", mae_persistence)
print("RMSE:", rmse_persistence)
print("MAPE:", mape_persistence, "%")


print("\nHistorical Average")
print("------------------")
print("MAE :", mae_average)
print("RMSE:", rmse_average)
print("MAPE:", mape_average, "%")