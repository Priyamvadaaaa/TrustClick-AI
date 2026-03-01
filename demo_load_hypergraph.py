"""Demo script: Load and inspect the generated hypergraph."""
import json
import numpy as np
from scipy import sparse

# Load incidence matrix
H = sparse.load_npz("outputs/hypergraph.npz")

# Load metadata
with open("outputs/hypergraph.npz.meta.json", "r") as f:
    meta = json.load(f)

print("=" * 60)
print("HYPERGRAPH SUMMARY")
print("=" * 60)
print(f"\nNumber of nodes:        {meta['num_nodes']}")
print(f"Number of hyperedges:   {meta['num_hyperedges']}")
print(f"\nIncidence Matrix Shape: {H.shape}")
print(f"Sparsity:               {1.0 - H.nnz / (H.shape[0] * H.shape[1]):.2%}")

print("\n" + "=" * 60)
print("NODE MAPPING")
print("=" * 60)
for node_key, idx in sorted(meta["node_mapping"].items(), key=lambda x: x[1]):
    print(f"  {idx:2d}  {node_key}")

print("\n" + "=" * 60)
print("HYPEREDGES")
print("=" * 60)
for j, he_type in enumerate(meta["hyperedge_types"]):
    # Get nodes in this hyperedge
    nodes = H[:, j].nonzero()[0]
    node_keys = [list(meta["node_mapping"].keys())[list(meta["node_mapping"].values()).index(n)] for n in nodes]
    print(f"  HE-{j:2d} (Type {he_type:6s}): {node_keys}")

print("\n" + "=" * 60)
print("INCIDENCE MATRIX (Dense)")
print("=" * 60)
print(H.toarray())

print("\n" + "=" * 60)
print("PyTorch Geometric Compatibility Note:")
print("=" * 60)
print("For PyTorch Geometric, you can create a bipartite graph where:")
print("  - Nodes 0 to n-1 represent data nodes (users, ips, devices)")
print("  - Nodes n to n+m-1 represent hyperedges")
print("  - Edges connect data nodes to their incident hyperedges")
