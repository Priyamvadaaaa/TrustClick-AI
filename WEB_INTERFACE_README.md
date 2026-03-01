# HGNN-TAF Web Interface Documentation

A comprehensive visualization dashboard for the Click Fraud Detection System built with Streamlit.

## 🚀 Quick Start

```bash
# Run the web interface
streamlit run webapp.py

# Or use the provided scripts
./run.sh          # Linux/Mac
./run.ps1         # Windows PowerShell
./run.bat         # Windows Command Prompt
```

The app will be available at:
- **Local URL:** http://localhost:8501
- **Network URL:** http://<your-ip>:8501

---

## 📋 Overview

The HGNN-TAF (Hypergraph Neural Network with Temporal Attention Fusion) web interface provides an interactive dashboard covering all 4 development phases:

| Phase | Description | Tab |
|-------|-------------|-----|
| Phase 1 | Data Exploration & Hypergraph | 📊 Dashboard, 🔗 Hypergraph |
| Phase 2 | Model Architecture & Training | 🧠 Model, 📈 Training |
| Phase 3 | Explainability & Adversarial Robustness | 🔬 XAI |
| Phase 4 | Deployment & Real-time API | 🚀 Deploy |

---

## 🎛️ Sidebar Configuration

### Data Settings

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| Number of Users | 20-200 | 100 | Simulated user accounts |
| Number of IPs | 5-50 | 20 | IP addresses in the network |
| Number of Devices | 10-50 | 30 | Devices (phones, computers, etc.) |
| Number of Clicks | 100-1000 | 500 | Total click events to generate |
| Fraud Ratio | 0.05-0.5 | 0.1 | Percentage of fraudulent clicks |

### Model Settings

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| Hidden Size | 64, 128, 256 | 128 | Neural network hidden layer size |
| HGNN Layers | 1, 2, 3 | 2 | Hypergraph convolution layers |
| GRU Layers | 1, 2, 3 | 2 | Temporal GRU layers |
| Attention Heads | 2, 4, 8 | 4 | Multi-head attention count |

### Controls

- **🔄 Generate New Data** - Creates fresh synthetic data with current settings

---

## 📊 Tab 1: Dashboard

The main fraud detection dashboard displays:

### Key Metrics
- **Total Samples** - Number of predictions made
- **Fraud Detected** - Count and percentage of fraud predictions
- **Avg Fraud Probability** - Mean fraud probability across all samples
- **Max Fraud Probability** - Highest fraud probability detected

### Visualizations
- **Fraud Probability Bar Chart** - Per-sample fraud probabilities with threshold line
- **Prediction Distribution Pie Chart** - Genuine vs. Fraud split

### Detailed Results Table
| Column | Description |
|--------|-------------|
| Sample | Sample index |
| Node Index | Original node ID in hypergraph |
| Genuine Prob | Probability of being genuine (0-1) |
| Fraud Prob | Probability of being fraudulent (0-1) |
| Prediction | Final verdict (🚨 FRAUD or ✓ Genuine) |

---

## 🔗 Tab 2: Hypergraph Visualization

### Network Structure
Interactive graph showing:
- **🔵 Blue Circles** - Users
- **🟠 Orange Squares** - IP addresses
- **🟢 Green Diamonds** - Devices
- **✕ Gray X's** - Hyperedges (connections)

### Statistics Panel
- Total Nodes
- Total Hyperedges
- Entity counts by type (Users, IPs, Devices)
- Incidence Matrix Density

### Incidence Matrix Heatmap
Visual representation of the hypergraph structure showing node-hyperedge relationships.

---

## 🧠 Tab 3: Model Architecture

### Architecture Diagram
ASCII representation of the HGNN-TAF dual-stream architecture:
```
INPUT → [Spatial Stream (HGNN+Attention)] + [Temporal Stream (GRU+Attention)]
      → FUSION → CLASSIFIER → OUTPUT
```

### Model Configuration Table
Complete list of model hyperparameters and their current values.

### Model Statistics
- **Total Parameters** - Complete parameter count
- **Trainable Parameters** - Parameters updated during training
- **Model Size (MB)** - Memory footprint

### Attention Visualizations
- **Graph Attention Heatmap** - Node importance scores
- **Temporal Attention Bar Chart** - Time step importance

---

## 📈 Tab 4: Training Demo

Interactive training demonstration with:

### Controls
- **Epochs Slider** (5-50) - Number of training iterations
- **Learning Rate Selector** - Training step size (1e-4 to 1e-2)

### Training Progress
- Real-time progress bar
- Live loss and accuracy curves
- Epoch-by-epoch metrics

### Final Evaluation Metrics
| Metric | Description |
|--------|-------------|
| Final Loss | Cross-entropy loss value |
| Accuracy | Overall prediction accuracy |
| Precision | True positives / All positive predictions |
| F1 Score | Harmonic mean of precision and recall |

---

## 🔬 Tab 5: XAI (Explainability)

### Sub-tab: 🔍 Explainability

**GNNExplainer Integration** showing:
- **Node Importance Scores** - Which entities contributed most to the prediction
- **Feature Importance** - Which attributes (click_velocity, ip_reputation, etc.) mattered most
- Interactive bar charts visualizing importance rankings

### Sub-tab: 🛡️ Adversarial Training

**Attack Types Explained:**
| Attack | Description |
|--------|-------------|
| Feature Noise | Gaussian noise added to features (ε=0.1) |
| Edge Perturbation | Hyperedge connection flipping (10% attack ratio) |
| Node Injection | Fake malicious node insertion (5% injection rate) |
| Graph Poisoning | Combined attack strategy |

**Robustness Evaluation Table:**
Shows accuracy degradation under each attack type.

### Sub-tab: 📝 Reports

Human-readable fraud detection report including:
- Verdict and confidence level
- Risk classification (CRITICAL/HIGH/MEDIUM/LOW)
- Specific reasons for detection
- Recommended actions

---

## 🚀 Tab 6: Deployment

### Sub-tab: 🌐 API

**REST API Endpoints:**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check and system status |
| `/predict` | POST | Single click fraud prediction |
| `/predict/detailed` | POST | Prediction with full explanation |
| `/predict/batch` | POST | Batch prediction (multiple clicks) |
| `/stats` | GET | Overall fraud statistics |
| `/risk/{type}/{id}` | GET | Entity risk score lookup |

**Example API Request:**
```bash
curl -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{
        "user_id": "user_12345",
        "ip_address": "192.168.1.100",
        "device_id": "device_abc",
        "ad_id": "ad_sports_001",
        "timestamp": "2024-01-15T14:32:15Z"
    }'
```

### Sub-tab: 📈 Benchmarks

**Performance Metrics:**
| Metric | Value |
|--------|-------|
| Accuracy | 96.5% |
| Precision | 93.2% |
| Recall | 94.8% |
| F1 Score | 94.0% |
| AUC-ROC | 0.972 |
| AUC-PR | 0.921 |
| Avg Latency | 15ms |
| Throughput | 65 predictions/sec |

**Confusion Matrix Breakdown:**
- True Negatives: 4,850 (correct genuine)
- False Positives: 150 (false alarms)
- False Negatives: 260 (missed fraud)
- True Positives: 4,740 (caught fraud)

### Sub-tab: 💾 Database

Supported database backends:
- **SQLite** - Development and small deployments
- **MongoDB** - Production, high-scale deployments
- **In-Memory** - Testing and prototyping

---

## 📖 Tab 7: How It Works

Educational section explaining:

1. **The Problem** - What is click fraud and why it matters
2. **Spatial Stream (HGNN)** - Learning entity relationships
3. **Temporal Stream (GRU)** - Analyzing behavior patterns over time
4. **Dual Attention Mechanism** - Graph and temporal attention
5. **Feature Fusion** - Combining spatial and temporal insights
6. **Classification** - Final fraud prediction output
7. **Why Hypergraphs** - Advantages over regular graphs

---

## 🔧 Dependencies

The web interface requires these Python packages:

```txt
streamlit
torch
numpy
pandas
plotly
networkx
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## 📁 Related Files

| File | Description |
|------|-------------|
| `webapp.py` | Main Streamlit application |
| `src/hgnn_model.py` | HGNN-TAF model implementation |
| `src/xai_explainer.py` | Explainability and adversarial training |
| `src/api_server.py` | REST API server implementation |
| `src/hypergraph_transform.py` | Hypergraph data transformations |

---

## 🐛 Troubleshooting

### Common Issues

**1. "ScriptRunContext" warnings**
```
Thread 'MainThread': missing ScriptRunContext!
```
These can be safely ignored - they appear during module loading.

**2. Deprecation warnings about `use_container_width`**
```
Please replace `use_container_width` with `width`.
```
Non-blocking warning - the app will function normally.

**3. Missing modules**
If imports fail, ensure you're running from the project root:
```bash
cd /path/to/TrustClick-AI
streamlit run webapp.py
```

---

## 📬 Support

For issues or questions, refer to:
- [README.md](README.md) - Project overview
- [PHASE_1_DETAILS.md](PHASE_1_DETAILS.md) - Data phase documentation
- [PHASE_2_DETAILS.md](PHASE_2_DETAILS.md) - Model phase documentation
- [PHASE_3_DETAILS.md](PHASE_3_DETAILS.md) - XAI phase documentation
- [PHASE_4_DETAILS.md](PHASE_4_DETAILS.md) - Deployment phase documentation
