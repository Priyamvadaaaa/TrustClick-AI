"""Transform raw clickstream CSV into a hypergraph incidence matrix.

- Loads CSV with columns: user_id, ip_address, device_id, ad_id, timestamp
- Cleans duplicates and missing values
- Label-encodes categorical IDs
- Groups clicks into time windows (default 10 minutes)
- Builds Type A (session-based) hyperedges: {user, ip, device} per click
- Builds Type B (attribute-based) hyperedges: users sharing same ip or device within a time window
- Returns incidence matrix H (scipy.sparse), bipartite `edge_index` for PyG compatibility, and mappings
"""
from __future__ import annotations

import os
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from scipy import sparse


def _ensure_datetime(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    df = df.copy()
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    return df


def transform_csv_to_hypergraph(csv_path_or_df: Any, time_window_minutes: int = 10) -> Dict[str, Any]:
    """Main entry: takes a path to CSV or a DataFrame and returns hypergraph data.

    Returns a dict with keys:
      - H: scipy.sparse.csr_matrix incidence matrix (n_nodes x n_hyperedges)
      - edge_index: numpy array shape (2, num_edges) for bipartite graph (node <-> hyperedge)
      - node_mapping: dict mapping node_key -> row index
      - hyperedges: list of lists of node indices (len = num_hyperedges)
      - hyperedge_types: list of strings for each hyperedge ('A' or 'B')
      - num_nodes, num_hyperedges
    """
    # Load
    if isinstance(csv_path_or_df, str):
        if not os.path.exists(csv_path_or_df):
            raise FileNotFoundError(csv_path_or_df)
        df = pd.read_csv(csv_path_or_df)
    elif isinstance(csv_path_or_df, pd.DataFrame):
        df = csv_path_or_df.copy()
    else:
        raise ValueError("csv_path_or_df must be a file path or a pandas DataFrame")

    expected_cols = {"user_id", "ip_address", "device_id", "ad_id", "timestamp"}
    if not expected_cols.issubset(set(df.columns)):
        raise ValueError(f"CSV must contain columns: {sorted(expected_cols)}")

    # Preprocessing
    df = _ensure_datetime(df)
    # drop duplicates
    df = df.drop_duplicates()
    # drop rows with missing essential values
    df = df.dropna(subset=["user_id", "ip_address", "device_id", "timestamp"])  # keep ad_id optional

    # create time windows
    window_freq = f"{time_window_minutes}min"
    df["window_start"] = df["timestamp"].dt.floor(window_freq)

    # Label encode categorical columns for internal consistency
    le_user = LabelEncoder()
    le_ip = LabelEncoder()
    le_device = LabelEncoder()
    le_ad = LabelEncoder()

    df["user_enc"] = le_user.fit_transform(df["user_id"])  # 0..n_users-1
    df["ip_enc"] = le_ip.fit_transform(df["ip_address"])  # 0..n_ips-1
    df["device_enc"] = le_device.fit_transform(df["device_id"])  # 0..n_devices-1
    df["ad_enc"] = le_ad.fit_transform(df["ad_id"])  # not used in hyperedges but encoded

    # Build node mapping with prefixes to keep categories distinct
    node_keys: List[str] = []
    node_mapping: Dict[str, int] = {}

    # users
    users = [f"user:{u}" for u in le_user.classes_]
    for k in users:
        node_mapping[k] = len(node_keys)
        node_keys.append(k)
    # ips
    ips = [f"ip:{i}" for i in le_ip.classes_]
    for k in ips:
        node_mapping[k] = len(node_keys)
        node_keys.append(k)
    # devices
    devices = [f"device:{d}" for d in le_device.classes_]
    for k in devices:
        node_mapping[k] = len(node_keys)
        node_keys.append(k)

    num_nodes = len(node_keys)

    hyperedges: List[List[int]] = []
    hyperedge_types: List[str] = []

    # Type A: session-based hyperedge for each click connecting user, ip, device
    for _, row in df.iterrows():
        u_key = f"user:{row['user_id']}"
        ip_key = f"ip:{row['ip_address']}"
        d_key = f"device:{row['device_id']}"
        he = [node_mapping[u_key], node_mapping[ip_key], node_mapping[d_key]]
        hyperedges.append(sorted(set(he)))
        hyperedge_types.append("A")

    # Type B: attribute-based within time window: users sharing same ip or same device
    # IP-based
    for (window, ip), g in df.groupby(["window_start", "ip_address"]):
        users_in_group = sorted(g["user_id"].unique())
        if len(users_in_group) > 1:
            he = [node_mapping[f"user:{u}"] for u in users_in_group]
            hyperedges.append(sorted(set(he)))
            hyperedge_types.append("B_ip")

    # Device-based
    for (window, device), g in df.groupby(["window_start", "device_id"]):
        users_in_group = sorted(g["user_id"].unique())
        if len(users_in_group) > 1:
            he = [node_mapping[f"user:{u}"] for u in users_in_group]
            hyperedges.append(sorted(set(he)))
            hyperedge_types.append("B_device")

    num_hyperedges = len(hyperedges)

    # Build incidence matrix H (n_nodes x num_hyperedges)
    H = sparse.lil_matrix((num_nodes, num_hyperedges), dtype=int)
    for j, he in enumerate(hyperedges):
        for i in he:
            H[i, j] = 1
    H = H.tocsr()

    # For PyG compatibility, create bipartite edge_index: connect node_i <-> hyperedge_j by creating
    # hyperedge nodes with indices offset by num_nodes. So for each (i,j) in H, add two directed edges (i, num_nodes+j) and (num_nodes+j, i) if desired; PyG commonly uses undirected edges with both directions; here we produce single-direction node->hyperedge for conciseness.
    rows = []
    cols = []
    for j in range(num_hyperedges):
        he = hyperedges[j]
        hyper_node_idx = num_nodes + j
        for node_idx in he:
            # connect node -> hyperedge
            rows.append(node_idx)
            cols.append(hyper_node_idx)
            # optional: also connect hyperedge -> node to be symmetric
            # rows.append(hyper_node_idx)
            # cols.append(node_idx)

    if len(rows) > 0:
        edge_index = np.vstack([np.array(rows, dtype=int), np.array(cols, dtype=int)])
    else:
        edge_index = np.zeros((2, 0), dtype=int)

    return {
        "H": H,
        "edge_index": edge_index,
        "node_mapping": node_mapping,
        "node_keys": node_keys,
        "hyperedges": hyperedges,
        "hyperedge_types": hyperedge_types,
        "num_nodes": num_nodes,
        "num_hyperedges": num_hyperedges,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Transform click CSV into hypergraph incidence format")
    parser.add_argument("csv", help="Path to input CSV")
    parser.add_argument("--window", type=int, default=10, help="Time window in minutes (default 10)")
    parser.add_argument("--out", default="outputs/hypergraph.npz", help="Output file path (npz)")

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    out = transform_csv_to_hypergraph(args.csv, time_window_minutes=args.window)

    # Save incidence as npz and metadata as json
    sparse.save_npz(args.out, out["H"])  # e.g., outputs/hypergraph.npz
    meta_path = args.out + ".meta.json"

    meta = {
        "num_nodes": out["num_nodes"],
        "num_hyperedges": out["num_hyperedges"],
        "node_mapping": out["node_mapping"],
        "hyperedge_types": out["hyperedge_types"],
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved incidence matrix to {args.out} and metadata to {meta_path}")
