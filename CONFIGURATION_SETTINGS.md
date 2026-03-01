# Configuration Settings Reference

This document provides a comprehensive reference for all configuration settings in the HGNN-TAF Click Fraud Detection System.

---

## Table of Contents

1. [Model Configuration](#model-configuration)
2. [Hypergraph Transform Configuration](#hypergraph-transform-configuration)
3. [Adversarial Training Configuration](#adversarial-training-configuration)
4. [API Configuration](#api-configuration)
5. [Web Interface Configuration](#web-interface-configuration)
6. [Training Configuration](#training-configuration)

---

## Model Configuration

The `HGNNTAFModel` accepts a configuration dictionary with the following parameters:

### Core Architecture Settings

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `node_feature_size` | int | 64 | Dimension of input features for each node in the hypergraph. Larger values capture more node characteristics but increase memory usage. |
| `temporal_feature_size` | int | 32 | Dimension of features for each time step in click sequences. Controls the richness of temporal information. |
| `hidden_size` | int | 128 | Hidden layer dimension used throughout the model. Affects model capacity and memory usage. Common values: 64, 128, 256. |
| `num_classes` | int | 2 | Number of output classes. Default is 2 for binary classification (Genuine/Fraud). |

### Spatial Stream (HGNN) Settings

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_hgnn_layers` | int | 2 | Number of Hypergraph Convolution layers. More layers capture higher-order relationships but may cause over-smoothing. Recommended: 1-3. |
| `attention_heads` | int | 4 | Number of attention heads in Graph Attention. Multiple heads capture different relationship patterns. Common values: 2, 4, 8. |

### Temporal Stream (GRU) Settings

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_gru_layers` | int | 2 | Number of GRU layers for temporal processing. More layers capture complex temporal dependencies. Recommended: 1-3. |

### Regularization Settings

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dropout` | float | 0.2 | Dropout probability applied throughout the model. Prevents overfitting. Range: 0.1-0.5. Higher values for smaller datasets. |

### Example Configuration

```python
config = {
    'node_feature_size': 64,      # Input node features
    'temporal_feature_size': 32,  # Input temporal features
    'hidden_size': 128,           # Hidden layer size
    'num_hgnn_layers': 2,         # HGNN depth
    'num_gru_layers': 2,          # GRU depth
    'attention_heads': 4,         # Multi-head attention
    'dropout': 0.2,               # Regularization
    'num_classes': 2              # Binary classification
}

model = HGNNTAFModel(config)
```

---

## Hypergraph Transform Configuration

Settings for transforming raw click data into hypergraph structure.

### Transform Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `time_window_minutes` | int | 10 | Time window in minutes for grouping clicks. Clicks within the same window are analyzed together. Smaller windows = more granular analysis. |

### Required CSV Columns

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | string | Unique user identifier |
| `ip_address` | string | IP address of the click |
| `device_id` | string | Device identifier |
| `ad_id` | string | Advertisement ID |
| `timestamp` | datetime | Click timestamp (ISO format) |

### Hyperedge Types

| Type | Description | Generated From |
|------|-------------|----------------|
| `A` | Session-based hyperedge | Each click connects {user, ip, device} |
| `B_ip` | IP-sharing hyperedge | Users sharing the same IP within a time window |
| `B_device` | Device-sharing hyperedge | Users sharing the same device within a time window |

### Example Usage

```python
from hypergraph_transform import transform_csv_to_hypergraph

result = transform_csv_to_hypergraph(
    csv_path_or_df="data/clicks.csv",
    time_window_minutes=10  # 10-minute grouping windows
)

# Output contains:
# - H: Incidence matrix (scipy.sparse.csr_matrix)
# - edge_index: Bipartite edge index for PyG
# - node_mapping: Node key to index mapping
# - hyperedges: List of node indices per hyperedge
# - hyperedge_types: Type labels ('A', 'B_ip', 'B_device')
```

---

## Adversarial Training Configuration

The `AdversarialConfig` dataclass controls adversarial training for model robustness.

### Attack Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `epsilon` | float | 0.1 | Overall perturbation magnitude. Controls attack strength. Range: 0.01-0.5. |
| `attack_ratio` | float | 0.1 | Ratio of training samples to apply adversarial attacks. Range: 0.0-1.0. Higher = more robust but slower training. |
| `attack_types` | List | All types | List of attack types to use. Options: `FEATURE_NOISE`, `EDGE_PERTURBATION`, `NODE_INJECTION`, `GRAPH_POISONING`. |

### Feature Attack Settings

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `feature_noise_std` | float | 0.1 | Standard deviation of Gaussian noise added to node features. Simulates data corruption or measurement errors. |

### Structure Attack Settings

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_poison_nodes` | int | 5 | Number of fake nodes to inject in node injection attacks. Simulates Sybil attacks. |
| `num_poison_edges` | int | 10 | Number of fake hyperedges to create in graph poisoning attacks. Simulates structure manipulation. |
| `edge_drop_rate` | float | 0.1 | Probability of dropping existing edges during perturbation. Range: 0.0-0.3. |
| `edge_add_rate` | float | 0.05 | Probability of adding random edges during perturbation. Range: 0.0-0.2. |

### Attack Types Explained

| Attack Type | Description | What It Simulates |
|-------------|-------------|-------------------|
| `FEATURE_NOISE` | Adds Gaussian noise to node features | Data corruption, sensor errors |
| `EDGE_PERTURBATION` | Randomly adds/removes hyperedge connections | Network manipulation, VPN usage |
| `NODE_INJECTION` | Injects fake nodes connected to existing nodes | Sybil attacks, bot accounts |
| `GRAPH_POISONING` | Creates fake hyperedges connecting random nodes | Coordinated fraud rings |

### Example Configuration

```python
from xai_explainer import AdversarialConfig, AdversarialAttackType

adv_config = AdversarialConfig(
    epsilon=0.1,                    # Perturbation magnitude
    attack_ratio=0.1,               # 10% adversarial samples
    attack_types=[                  # Specific attacks to use
        AdversarialAttackType.FEATURE_NOISE,
        AdversarialAttackType.EDGE_PERTURBATION,
        AdversarialAttackType.NODE_INJECTION
    ],
    num_poison_nodes=5,             # Fake nodes per attack
    num_poison_edges=10,            # Fake edges per attack
    feature_noise_std=0.1,          # Noise strength
    edge_drop_rate=0.1,             # Edge removal probability
    edge_add_rate=0.05              # Edge addition probability
)
```

---

## API Configuration

Settings for the FastAPI REST server.

### API Data Models

#### ClickEvent (Input)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `user_id` | string | Yes | Unique user identifier |
| `ip_address` | string | Yes | IP address of the click |
| `device_id` | string | Yes | Device identifier |
| `ad_id` | string | Yes | Advertisement ID |
| `timestamp` | string | Yes | ISO format timestamp |
| `session_id` | string | No | Optional session ID |
| `user_agent` | string | No | Browser user agent |
| `referrer` | string | No | Referrer URL |

#### PredictionResponse (Output)

| Field | Type | Description |
|-------|------|-------------|
| `click_id` | string | Unique identifier for the prediction |
| `prediction` | string | "GENUINE" or "FRAUD" |
| `fraud_probability` | float | Probability of fraud (0.0-1.0) |
| `confidence` | float | Model confidence in prediction |
| `risk_level` | string | "LOW", "MEDIUM", "HIGH", or "CRITICAL" |
| `processing_time_ms` | float | Inference time in milliseconds |
| `timestamp` | string | Prediction timestamp |

### Database Configuration

| Database | Use Case | Connection |
|----------|----------|------------|
| SQLite | Development, small deployments | File-based, no setup |
| MongoDB | Production, high-scale | Requires MongoDB server |
| In-Memory | Testing, prototyping | No persistence |

### Risk Level Thresholds

| Risk Level | Fraud Probability Range |
|------------|-------------------------|
| LOW | 0.0 - 0.3 |
| MEDIUM | 0.3 - 0.6 |
| HIGH | 0.6 - 0.85 |
| CRITICAL | 0.85 - 1.0 |

---

## Web Interface Configuration

Settings available in the Streamlit web interface sidebar.

### Data Generation Settings

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| Number of Users | 20-200 | 100 | Simulated user accounts in demo data |
| Number of IPs | 5-50 | 20 | IP addresses in the network |
| Number of Devices | 10-50 | 30 | Devices in the simulation |
| Number of Clicks | 100-1000 | 500 | Total click events to generate |
| Fraud Ratio | 0.05-0.5 | 0.1 | Percentage of fraudulent clicks (10% default) |

### Model Architecture Settings

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| Hidden Size | 64, 128, 256 | 128 | Neural network hidden layer size |
| HGNN Layers | 1, 2, 3 | 2 | Number of hypergraph convolution layers |
| GRU Layers | 1, 2, 3 | 2 | Number of temporal GRU layers |
| Attention Heads | 2, 4, 8 | 4 | Number of multi-head attention heads |

### Training Demo Settings

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| Number of Epochs | 5-50 | 10 | Training iterations |
| Learning Rate | 1e-4 to 1e-2 | 1e-3 | Optimizer step size |

---

## Training Configuration

Settings for the `FraudDetectionTrainer` class.

### Trainer Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `device` | string | 'cpu' | Training device ('cpu' or 'cuda') |
| `learning_rate` | float | 1e-3 | Adam optimizer learning rate |
| `weight_decay` | float | 1e-5 | L2 regularization strength |
| `class_weights` | Tensor | None | Optional class weights for imbalanced data |

### Training Batch Format

| Key | Shape | Description |
|-----|-------|-------------|
| `node_features` | (num_nodes, node_feature_size) | All node features |
| `H` | (num_nodes, num_hyperedges) | Incidence matrix |
| `temporal_sequences` | (batch_size, seq_len, temporal_feature_size) | Click sequences |
| `node_indices` | (batch_size,) | Node indices for batch |
| `labels` | (batch_size,) | Ground truth labels (0=genuine, 1=fraud) |

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| `loss` | Cross-entropy loss |
| `accuracy` | Overall prediction accuracy |
| `precision` | True positives / All positive predictions |
| `recall` | True positives / All actual positives |
| `f1` | Harmonic mean of precision and recall |

### Example Training Setup

```python
from hgnn_model import HGNNTAFModel, FraudDetectionTrainer

# Create model
config = {
    'node_feature_size': 64,
    'temporal_feature_size': 32,
    'hidden_size': 128,
    'num_hgnn_layers': 2,
    'num_gru_layers': 2,
    'attention_heads': 4,
    'dropout': 0.2,
    'num_classes': 2
}
model = HGNNTAFModel(config)

# Create trainer
trainer = FraudDetectionTrainer(
    model=model,
    device='cuda',       # Use GPU if available
    learning_rate=1e-3,  # Learning rate
)

# Training loop
for epoch in range(num_epochs):
    metrics = trainer.train_step(batch)
    print(f"Epoch {epoch}: Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.2%}")
```

---

## Configuration Best Practices

### For Small Datasets (<10,000 clicks)

```python
config = {
    'hidden_size': 64,
    'num_hgnn_layers': 1,
    'num_gru_layers': 1,
    'attention_heads': 2,
    'dropout': 0.3  # Higher dropout
}
```

### For Large Datasets (>100,000 clicks)

```python
config = {
    'hidden_size': 256,
    'num_hgnn_layers': 3,
    'num_gru_layers': 2,
    'attention_heads': 8,
    'dropout': 0.1  # Lower dropout
}
```

### For High Fraud Ratio (>30%)

- Use balanced class weights
- Increase `num_poison_nodes` for adversarial training
- Consider lower `attack_ratio` initially

### For Low Fraud Ratio (<5%)

- Use weighted loss function with higher fraud weight
- Increase `recall` priority in evaluation
- Use `edge_perturbation` attacks in adversarial training

---

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `CUDA_VISIBLE_DEVICES` | GPU device selection | All GPUs |
| `MONGODB_URI` | MongoDB connection string | localhost:27017 |
| `API_PORT` | FastAPI server port | 8000 |
| `LOG_LEVEL` | Logging verbosity | INFO |

---

## File Paths

| Path | Description |
|------|-------------|
| `data/sample_clicks.csv` | Sample input data |
| `outputs/hypergraph.npz` | Saved incidence matrix |
| `outputs/hypergraph.npz.meta.json` | Hypergraph metadata |
| `models/` | Saved model checkpoints (if configured) |
