import os
import sys
import numpy as np
import scipy.sparse as sp

# Add parent directory to path so we can import src
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.hypergraph_transform import transform_csv_to_hypergraph


def test_transform_shapes_and_counts(tmp_path):
    # use included sample CSV
    base = os.path.dirname(os.path.dirname(__file__))
    csv = os.path.join(base, "data", "sample_clicks.csv")

    out = transform_csv_to_hypergraph(csv, time_window_minutes=10)

    H = out["H"]
    node_mapping = out["node_mapping"]
    hyperedges = out["hyperedges"]
    types = out["hyperedge_types"]

    # expected: nodes = users(3) + ips(2) + devices(2) = 7
    assert out["num_nodes"] == 7

    # expected: Type A per unique click after dedupe (3) and one Type B for ip1 -> total 4
    assert out["num_hyperedges"] == 4

    assert isinstance(H, sp.csr_matrix)
    assert H.shape == (7, 4)

    # check that Type B ip exists and links user1 and user2
    # find the hyperedge index with type 'B_ip'
    b_ip_indices = [i for i, t in enumerate(types) if t == "B_ip"]
    assert len(b_ip_indices) == 1

    b_idx = b_ip_indices[0]
    # get the rows with H[:, b_idx] == 1
    users = H[:, b_idx].nonzero()[0].tolist()
    # map back to keys and ensure two users present
    user_keys = [k for k, v in node_mapping.items() if v in users and k.startswith("user:")]
    assert set(user_keys) == {"user:user1", "user:user2"}
