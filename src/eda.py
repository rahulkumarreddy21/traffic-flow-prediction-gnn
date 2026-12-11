print("EDA SCRIPT STARTED")
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================
# 1. Define project paths
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

NPZ_PATH = DATA_DIR / "PEMS08.npz"
CSV_PATH = DATA_DIR / "PEMS08.csv"


# ============================================
# 2. Load traffic data
# ============================================

data_file = np.load(NPZ_PATH)

print("NPZ file contents:")
print(data_file.files)

traffic_data = data_file["data"]

print("\nTraffic data information")
print("------------------------")
print("Shape:", traffic_data.shape)
print("Data type:", traffic_data.dtype)


# ============================================
# 3. Load graph data
# ============================================

graph_data = pd.read_csv(CSV_PATH)

print("\nGraph data information")
print("----------------------")
print("Shape:", graph_data.shape)
print("Columns:", graph_data.columns.tolist())

print("\nFirst 5 rows:")
print(graph_data.head())

# ============================================
# 4. Feature-level inspection
# ============================================

print("\nFeature-level statistics")
print("------------------------")

feature_names = ["Flow", "Speed", "Occupancy"]

for i, feature_name in enumerate(feature_names):

    feature = traffic_data[:, :, i]

    print(f"\n{feature_name}")
    print("Minimum:", np.min(feature))
    print("Maximum:", np.max(feature))
    print("Mean:", np.mean(feature))
    print("Standard deviation:", np.std(feature))


# ============================================
# 5. Missing and invalid values
# ============================================

print("\nData quality")
print("------------")

print("NaN values:", np.isnan(traffic_data).sum())
print("Infinite values:", np.isinf(traffic_data).sum())


# ============================================
# 6. Zero-value inspection
# ============================================

print("\nZero-value counts")
print("-----------------")

for i, feature_name in enumerate(feature_names):

    feature = traffic_data[:, :, i]

    print(
        f"{feature_name} zeros:",
        np.sum(feature == 0)
    )

    # ============================================
# 7. Investigate zero values
# ============================================

print("\nZero-value relationship")
print("-----------------------")

flow = traffic_data[:, :, 0]
speed = traffic_data[:, :, 1]
occupancy = traffic_data[:, :, 2]

flow_zero = (flow == 0)
speed_zero = (speed == 0)

print("Flow zeros:", flow_zero.sum())
print("Speed zeros:", speed_zero.sum())

print(
    "Flow and Speed both zero:",
    np.logical_and(flow_zero, speed_zero).sum()
)

print(
    "Flow zero but Speed non-zero:",
    np.logical_and(flow_zero, ~speed_zero).sum()
)

print(
    "Speed zero but Flow non-zero:",
    np.logical_and(speed_zero, ~flow_zero).sum()
)


# ============================================
# 8. Zero values by sensor
# ============================================

flow_zeros_per_sensor = flow_zero.sum(axis=0)
speed_zeros_per_sensor = speed_zero.sum(axis=0)

print("\nZero values by sensor")
print("---------------------")

print(
    "Flow zero count - minimum:",
    flow_zeros_per_sensor.min()
)

print(
    "Flow zero count - maximum:",
    flow_zeros_per_sensor.max()
)

print(
    "Speed zero count - minimum:",
    speed_zeros_per_sensor.min()
)

print(
    "Speed zero count - maximum:",
    speed_zeros_per_sensor.max()
)


# ============================================
# 9. Zero values by time step
# ============================================

flow_zeros_per_time = flow_zero.sum(axis=1)
speed_zeros_per_time = speed_zero.sum(axis=1)

print("\nZero values by time step")
print("------------------------")

print(
    "Flow zeros in a time step - minimum:",
    flow_zeros_per_time.min()
)

print(
    "Flow zeros in a time step - maximum:",
    flow_zeros_per_time.max()
)

print(
    "Speed zeros in a time step - minimum:",
    speed_zeros_per_time.min()
)

print(
    "Speed zeros in a time step - maximum:",
    speed_zeros_per_time.max()
)
# ============================================
# 10. Identify sensors with zero observations
# ============================================

print("\nSensors with zero observations")
print("------------------------------")

sensors_with_zeros = np.where(flow_zeros_per_sensor > 0)[0]

print("Number of sensors with zeros:",
      len(sensors_with_zeros))

print("Sensor IDs:")
print(sensors_with_zeros)

print("\nTop 10 sensors by zero count:")

top_sensors = np.argsort(flow_zeros_per_sensor)[::-1][:10]

for sensor in top_sensors:
    print(
        f"Sensor {sensor}: "
        f"{flow_zeros_per_sensor[sensor]} zero observations"
    )


# ============================================
# 11. Identify time steps containing zeros
# ============================================

print("\nTime steps containing zero observations")
print("---------------------------------------")

time_steps_with_zeros = np.where(flow_zeros_per_time > 0)[0]

print(
    "Number of time steps with at least one zero:",
    len(time_steps_with_zeros)
)

print(
    "First 20 time steps containing zeros:"
)

print(time_steps_with_zeros[:20])

# ============================================
# 12. Temporal analysis
# ============================================

import matplotlib.pyplot as plt

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

mean_flow_over_time = flow.mean(axis=1)

plt.figure(figsize=(14, 5))
plt.plot(mean_flow_over_time)
plt.title("Average Traffic Flow Across All Sensors")
plt.xlabel("Time Step (5-minute intervals)")
plt.ylabel("Average Flow")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "average_flow_over_time.png", dpi=300)
plt.show()


mean_speed_over_time = speed.mean(axis=1)

plt.figure(figsize=(14, 5))
plt.plot(mean_speed_over_time)
plt.title("Average Traffic Speed Across All Sensors")
plt.xlabel("Time Step (5-minute intervals)")
plt.ylabel("Average Speed")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "average_speed_over_time.png", dpi=300)
plt.show()


mean_occupancy_over_time = occupancy.mean(axis=1)

plt.figure(figsize=(14, 5))
plt.plot(mean_occupancy_over_time)
plt.title("Average Traffic Occupancy Across All Sensors")
plt.xlabel("Time Step (5-minute intervals)")
plt.ylabel("Average Occupancy")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "average_occupancy_over_time.png", dpi=300)
plt.show()

# ============================================
# 13. Feature correlation analysis
# ============================================

import pandas as pd
import matplotlib.pyplot as plt

# Flatten all time-sensor observations
flow_flat = flow.flatten()
speed_flat = speed.flatten()
occupancy_flat = occupancy.flatten()

feature_df = pd.DataFrame({
    "Flow": flow_flat,
    "Speed": speed_flat,
    "Occupancy": occupancy_flat
})

correlation_matrix = feature_df.corr()

print("\nFeature Correlation Matrix:")
print(correlation_matrix)

plt.figure(figsize=(7, 6))
plt.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)

plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
plt.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)

for i in range(len(correlation_matrix)):
    for j in range(len(correlation_matrix)):
        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.colorbar(label="Correlation")
plt.title("Correlation Between Traffic Features")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_correlation.png",
    dpi=300
)

plt.show()

# ============================================
# 14. Sensor-level traffic variation
# ============================================

mean_flow_per_sensor = flow.mean(axis=0)
std_flow_per_sensor = flow.std(axis=0)

print("\nSensor-level Flow Statistics:")
print("Minimum mean flow:", mean_flow_per_sensor.min())
print("Maximum mean flow:", mean_flow_per_sensor.max())
print("Average mean flow:", mean_flow_per_sensor.mean())

print("\nSensor with highest average flow:",
      np.argmax(mean_flow_per_sensor))

print("Sensor with lowest average flow:",
      np.argmin(mean_flow_per_sensor))


# Plot average flow for each sensor
plt.figure(figsize=(14, 5))

plt.bar(
    np.arange(len(mean_flow_per_sensor)),
    mean_flow_per_sensor
)

plt.title("Average Traffic Flow per Sensor")
plt.xlabel("Sensor ID")
plt.ylabel("Average Flow")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "average_flow_per_sensor.png",
    dpi=300
)

plt.show()