import numpy as np
import pandas as pd
from pathlib import Path


# ============================================
# 1. Project paths
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

CSV_PATH = DATA_DIR / "PEMS08.csv"


# ============================================
# 2. Load graph data
# ============================================

edges = pd.read_csv(CSV_PATH)

print("Graph data shape:", edges.shape)

print("\nColumns:")
print(edges.columns.tolist())

print("\nFirst 5 edges:")
print(edges.head())


# ============================================
# 3. Basic graph information
# ============================================

NUM_NODES = 170

print("\nNumber of nodes:", NUM_NODES)
print("Number of edges:", len(edges))


# ============================================
# 4. Check sensor IDs
# ============================================

source_nodes = edges["from"].astype(int)
target_nodes = edges["to"].astype(int)

print("\nSource node range:",
      source_nodes.min(), "to", source_nodes.max())

print("Target node range:",
      target_nodes.min(), "to", target_nodes.max())


# ============================================
# 5. Check self-loops
# ============================================

self_loops = (source_nodes == target_nodes).sum()

print("\nNumber of self-loops:", self_loops)


# ============================================
# 6. Remove duplicate directed edges
# ============================================

duplicate_count = edges.duplicated(
    subset=["from", "to"]
).sum()

print("Duplicate directed edges:", duplicate_count)

edges = edges.drop_duplicates(
    subset=["from", "to"],
    keep="first"
).reset_index(drop=True)

print("Edges after removing duplicates:", len(edges))


# ============================================
# 7. Analyze edge costs
# ============================================

edge_costs = edges["cost"].astype(float).values

print("\nEdge Cost Statistics:")
print("Minimum:", edge_costs.min())
print("Maximum:", edge_costs.max())
print("Mean:", edge_costs.mean())
print("Median:", np.median(edge_costs))
print("Standard deviation:", edge_costs.std())


# ============================================
# 8. Create distance matrix
# ============================================

distance_matrix = np.zeros(
    (NUM_NODES, NUM_NODES),
    dtype=np.float32
)

for _, row in edges.iterrows():

    source = int(row["from"])
    target = int(row["to"])
    cost = float(row["cost"])

    distance_matrix[source, target] = cost


# ============================================
# 9. Convert distance to Gaussian similarity
# ============================================

sigma = edge_costs.std()

print("\nGaussian kernel sigma:", sigma)

adjacency = np.zeros(
    (NUM_NODES, NUM_NODES),
    dtype=np.float32
)

for _, row in edges.iterrows():

    source = int(row["from"])
    target = int(row["to"])
    distance = float(row["cost"])

    weight = np.exp(
        -(distance ** 2) / (sigma ** 2)
    )

    adjacency[source, target] = weight


# ============================================
# 10. Apply threshold
# ============================================

EPSILON = 0.1

adjacency[adjacency < EPSILON] = 0


# ============================================
# 11. Graph statistics
# ============================================

number_of_connections = np.count_nonzero(adjacency)

print("\nFinal adjacency matrix shape:",
      adjacency.shape)

print("Non-zero connections after Gaussian transformation:",
      number_of_connections)

non_zero_weights = adjacency[adjacency > 0]

if len(non_zero_weights) > 0:

    print("Minimum non-zero weight:",
          non_zero_weights.min())

    print("Maximum weight:",
          non_zero_weights.max())

    print("Mean non-zero weight:",
          non_zero_weights.mean())


# ============================================
# 12. Degree information
# ============================================

out_degree = np.count_nonzero(adjacency, axis=1)
in_degree = np.count_nonzero(adjacency, axis=0)

print("\nFinal graph degree information:")

print("Minimum out-degree:",
      out_degree.min())

print("Maximum out-degree:",
      out_degree.max())

print("Minimum in-degree:",
      in_degree.min())

print("Maximum in-degree:",
      in_degree.max())


# ============================================
# 13. Save matrices
# ============================================

distance_path = DATA_DIR / "PEMS08_distance.npy"
adjacency_path = DATA_DIR / "PEMS08_adjacency.npy"

np.save(distance_path, distance_matrix)
np.save(adjacency_path, adjacency)

print("\nDistance matrix saved to:")
print(distance_path)

print("\nWeighted adjacency matrix saved to:")
print(adjacency_path)


# ============================================
# 14. Save edge list for modeling
# ============================================

final_edges = edges[["from", "to", "cost"]].copy()

final_edges["from"] = final_edges["from"].astype(int)
final_edges["to"] = final_edges["to"].astype(int)

edge_list_path = DATA_DIR / "PEMS08_edges_clean.csv"

final_edges.to_csv(edge_list_path, index=False)

print("\nClean edge list saved to:")
print(edge_list_path)

print("\nFinal graph summary:")
print("Nodes:", NUM_NODES)
print("Unique directed edges:", len(final_edges))
print("Self-loops:", self_loops)

# ============================================
# STGCN Adjacency Matrix
# ============================================

# Create adjacency using all unique directed edges.
# Weight = 1 / distance.
#
# Shorter connections receive larger weights.

stgcn_adjacency = np.zeros(
    (NUM_NODES, NUM_NODES),
    dtype=np.float32
)

for _, row in final_edges.iterrows():

    source = int(row["from"])
    target = int(row["to"])
    distance = float(row["cost"])

    stgcn_adjacency[source, target] = 1.0 / distance


# ============================================
# Row normalization
# ============================================

row_sum = stgcn_adjacency.sum(axis=1, keepdims=True)

row_sum[row_sum == 0] = 1.0

stgcn_adjacency = (
    stgcn_adjacency / row_sum
)


# ============================================
# Save
# ============================================

stgcn_path = DATA_DIR / "PEMS08_stgcn_adjacency.npy"

np.save(
    stgcn_path,
    stgcn_adjacency
)


# ============================================
# Verify
# ============================================

print("\nSTGCN adjacency matrix:")
print("Shape:", stgcn_adjacency.shape)

print(
    "Non-zero connections:",
    np.count_nonzero(stgcn_adjacency)
)

print(
    "Minimum non-zero weight:",
    stgcn_adjacency[
        stgcn_adjacency > 0
    ].min()
)

print(
    "Maximum weight:",
    stgcn_adjacency.max()
)

print(
    "Saved to:",
    stgcn_path
)