# HGNN-TAF — Click Fraud Detection System

This project implements a Hypergraph Neural Network with Temporal Attention Fusion (HGNN-TAF) for click fraud detection.

## Phases

- **Phase 1**: Data Engineering & Hypergraph Construction ✅
- **Phase 2**: Hybrid Learning Engine & Feature Fusion ✅
- **Phase 3**: Trustworthy Explainability (XAI) & Adversarial Robustness ✅ NEW
- **Phase 4**: Deployment, Evaluation & Real-time Integration ✅ NEW

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt  # Full install with PyTorch

# 2. Phase 1: Transform CSV to hypergraph
python -m src.hypergraph_transform data/sample_clicks.csv

# 3. Phase 1: View the results
python demo_load_hypergraph.py

# 4. Phase 2: Run HGNN-TAF model demo
python -m src.hgnn_model

# 5. Phase 3: Run XAI explainability demo
python -m src.xai_explainer

# 6. Phase 4: Run deployment demo
python -m src.api_server

# 7. Run all tests
pytest tests/ -v

# 8. Start web dashboard
streamlit run webapp.py
```

## Project Structure

```
Phase-1/
├── src/
│   ├── hypergraph_transform.py    # Phase 1: Data preprocessing
│   ├── hgnn_model.py              # Phase 2: Deep learning model
│   ├── xai_explainer.py           # Phase 3: XAI & Adversarial training
│   └── api_server.py              # Phase 4: REST API & Database
├── tests/
│   ├── test_transform.py          # Phase 1 tests
│   ├── test_hgnn_model.py         # Phase 2 tests
│   ├── test_xai_explainer.py      # Phase 3 tests
│   └── test_api_server.py         # Phase 4 tests
├── data/sample_clicks.csv         # Example input
├── outputs/                       # Generated outputs
├── webapp.py                      # Streamlit web dashboard
├── PHASE_1_DETAILS.md             # Phase 1 documentation
├── PHASE_2_DETAILS.md             # Phase 2 documentation
├── PHASE_3_DETAILS.md             # Phase 3 documentation
├── PHASE_4_DETAILS.md             # Phase 4 documentation
├── PHASE_2_EXPLAINED.md           # Simple Phase 2 explanation
├── PHASE_3_EXPLAINED.md           # Simple Phase 3 explanation
├── PHASE_4_EXPLAINED.md           # Simple Phase 4 explanation
└── README.md
```

## Phase 1: Data Engineering

Transforms raw clickstream CSV data into a hypergraph incidence matrix.

### Input Format

CSV with columns: `user_id`, `ip_address`, `device_id`, `ad_id`, `timestamp`

Example:
```csv
user_id,ip_address,device_id,ad_id,timestamp
user1,ip1,dev1,ad1,2025-01-01 00:01:00
user2,ip1,dev2,ad2,2025-01-01 00:02:00
```

### Processing Steps

1. **Data Cleaning**: Removes duplicates and missing values
2. **Label Encoding**: Converts categorical IDs to integers
3. **Temporal Windowing**: Groups clicks into time windows (default 10 minutes)
4. **Hyperedge Construction**:
   - **Type A (Session-based)**: Each click creates a hyperedge connecting user, ip, and device
   - **Type B (Attribute-based)**: Groups users sharing the same ip or device within a time window
5. **Output Generation**: Produces incidence matrix (H) and PyG-compatible edge_index

### Output Files

- **outputs/hypergraph.npz**: Scipy sparse incidence matrix (nodes × hyperedges)
- **outputs/hypergraph.npz.meta.json**: Metadata including node mapping and hyperedge types

## Phase 2: Hybrid Learning Engine

Implements a deep learning architecture combining spatial and temporal learning.

### Architecture

```
┌─────────────────┐     ┌─────────────────┐
│ Spatial Stream  │     │ Temporal Stream │
│     (HGNN)      │     │     (GRU)       │
│ + Graph Attn    │     │ + Temporal Attn │
└────────┬────────┘     └────────┬────────┘
         │                       │
         └───────────┬───────────┘
                     ▼
            ┌─────────────────┐
            │  Feature Fusion │
            │   + Classifier  │
            └────────┬────────┘
                     ▼
            [Genuine | Fraud]
```

### Components

- **Spatial Stream**: Hypergraph Neural Network learns high-order relationships
- **Temporal Stream**: Bidirectional GRU captures click behavior patterns
- **Dual Attention**: Graph attention + Temporal attention for interpretability
- **Feature Fusion**: Concatenation + FC layers for binary classification

### Usage

```python
from src.hgnn_model import HGNNTAFModel, FraudDetectionTrainer

# Configure model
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

# Create model
model = HGNNTAFModel(config)

# Train
trainer = FraudDetectionTrainer(model, device='cuda')
metrics = trainer.train_step(batch)
```

## Installation

### Full Installation (Recommended)
```bash
pip install -r requirements.txt
```
Includes: pandas, numpy, scikit-learn, scipy, pytest, PyTorch, torch-geometric

### Development Only (Phase 1)
```bash
pip install -r requirements-dev.txt
```
Lightweight install without PyTorch

## Makefile Commands

| Command | Description |
|---------|-------------|
| `make install` | Full installation with PyTorch |
| `make dev-install` | Lightweight dev installation |
| `make test` | Run all tests |
| `make test-phase1` | Run Phase 1 tests only |
| `make test-phase2` | Run Phase 2 tests only |
| `make run` | Run Phase 1 transformation |
| `make demo` | Demo Phase 1 outputs |
| `make demo-phase2` | Demo Phase 2 model |
| `make clean` | Clean generated files |

## Documentation

- [PHASE_1_DETAILS.md](PHASE_1_DETAILS.md) - Complete Phase 1 documentation
- [PHASE_2_DETAILS.md](PHASE_2_DETAILS.md) - Complete Phase 2 documentation
- [PHASE_3_DETAILS.md](PHASE_3_DETAILS.md) - Complete Phase 3 documentation
- [PHASE_4_DETAILS.md](PHASE_4_DETAILS.md) - Complete Phase 4 documentation
- [PHASE_2_EXPLAINED.md](PHASE_2_EXPLAINED.md) - Simple Phase 2 explanation
- [PHASE_3_EXPLAINED.md](PHASE_3_EXPLAINED.md) - Simple Phase 3 explanation
- [PHASE_4_EXPLAINED.md](PHASE_4_EXPLAINED.md) - Simple Phase 4 explanation

## Phase 3: XAI & Adversarial Robustness

Implements explainability and robustness features:

### Components
- **HypergraphExplainer**: GNNExplainer adapted for hypergraphs
- **AdversarialTrainer**: Defense against graph attacks
- **FraudReasonGenerator**: Human-readable fraud reports

### Attack Types Defended
1. Feature Noise
2. Edge Perturbation
3. Node Injection
4. Graph Poisoning

## Phase 4: Deployment & Evaluation

Production-ready deployment with REST API:

### API Endpoints
| Endpoint | Description |
|----------|-------------|
| `/health` | System health check |
| `/predict` | Single fraud prediction |
| `/predict/detailed` | Prediction with explanation |
| `/predict/batch` | Batch predictions |
| `/stats` | Fraud statistics |

### Start API Server
```bash
pip install fastapi uvicorn
uvicorn src.api_server:app --host 0.0.0.0 --port 8000
```

## License & Attribution

HGNN-TAF - Click Fraud Detection System

