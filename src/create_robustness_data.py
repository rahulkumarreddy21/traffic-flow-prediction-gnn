import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def main():
    test_path = DATA_DIR / "X_test.npy"
    if not test_path.exists():
        raise FileNotFoundError(
            f"{test_path} not found. Run src/preprocessing.py first."
        )

    X_test = np.load(test_path)
    if X_test.ndim != 3:
        raise ValueError(
            "Expected X_test shape (samples, time_steps, sensors); "
            f"received {X_test.shape}."
        )

    num_sensors = X_test.shape[2]
    print("Original X_test shape:", X_test.shape)

    for percentage in (10, 20, 30):
        rng = np.random.default_rng(42 + percentage)
        num_masked = int(num_sensors * percentage / 100)
        sensor_indices = np.sort(
            rng.choice(num_sensors, size=num_masked, replace=False)
        )

        X_masked = X_test.copy()
        # The same unavailable sensors are masked for every sample and
        # historical time step, simulating fixed sensor outages.
        X_masked[:, :, sensor_indices] = 0

        output_path = DATA_DIR / f"X_test_masked_{percentage}.npy"
        np.save(output_path, X_masked)

        print(f"\n{percentage}% sensor masking")
        print("Masked sensors:", num_masked)
        print("Sensor indices:", sensor_indices.tolist())
        print("Saved:", output_path)
        print("Shape:", X_masked.shape)

    print("\nGenerated 10%, 20%, and 30% masked test datasets.")


if __name__ == "__main__":
    main()
