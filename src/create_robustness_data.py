import numpy as np
from pathlib import Path


# ============================================
# 1. Paths
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"


# ============================================
# 2. Load test data
# ============================================

X_test = np.load(
    DATA_DIR / "X_test.npy"
)

print("Original X_test shape:", X_test.shape)


# ============================================
# 3. Configuration
# ============================================

NUM_SENSORS = X_test.shape[2]

RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


# ============================================
# 4. Create 20% sensor masking
# ============================================

num_sensors_20 = int(
    NUM_SENSORS * 0.20
)

sensors_20 = rng.choice(
    NUM_SENSORS,
    size=num_sensors_20,
    replace=False
)

sensors_20 = np.sort(sensors_20)

X_test_masked_20 = X_test.copy()

X_test_masked_20[:, :, sensors_20] = 0


np.save(
    DATA_DIR / "X_test_masked_20.npy",
    X_test_masked_20
)


# ============================================
# 5. Create 30% sensor masking
# ============================================

num_sensors_30 = int(
    NUM_SENSORS * 0.30
)

sensors_30 = rng.choice(
    NUM_SENSORS,
    size=num_sensors_30,
    replace=False
)

sensors_30 = np.sort(sensors_30)

X_test_masked_30 = X_test.copy()

X_test_masked_30[:, :, sensors_30] = 0


np.save(
    DATA_DIR / "X_test_masked_30.npy",
    X_test_masked_30
)


# ============================================
# 6. Verification
# ============================================

print("\n20% MASKING")
print("----------------------------------------")
print("Number of sensors:", num_sensors_20)
print("Sensor IDs:", sensors_20)
print(
    "Saved:",
    DATA_DIR / "X_test_masked_20.npy"
)

print("\n30% MASKING")
print("----------------------------------------")
print("Number of sensors:", num_sensors_30)
print("Sensor IDs:", sensors_30)
print(
    "Saved:",
    DATA_DIR / "X_test_masked_30.npy"
)


# ============================================
# 7. Verify changed values
# ============================================

changed_20 = np.sum(
    X_test_masked_20 != X_test
)

changed_30 = np.sum(
    X_test_masked_30 != X_test
)

total_values = X_test.size


print("\nVerification")
print("----------------------------------------")

print(
    f"20% changed values: {changed_20:,} "
    f"/ {total_values:,}"
)

print(
    f"30% changed values: {changed_30:,} "
    f"/ {total_values:,}"
)

print(
    f"20% actual percentage: "
    f"{(changed_20 / total_values) * 100:.2f}%"
)

print(
    f"30% actual percentage: "
    f"{(changed_30 / total_values) * 100:.2f}%"
)