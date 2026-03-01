# Dataset Documentation - TrustClick-AI

## Overview

This document explains the click fraud dataset used for training and testing the HGNN-TAF (Hypergraph Neural Network with Temporal Attention Fusion) model in the TrustClick-AI system.

## Dataset Files

### 1. Sample Dataset
- **File**: `data/sample_clicks.csv`
- **Size**: 5 records
- **Purpose**: Minimal example for quick testing and demonstration

### 2. Training Dataset
- **File**: `data/clicks_dataset.csv`
- **Size**: 15,626 records
- **Purpose**: Comprehensive training dataset with realistic fraud patterns
- **Date Range**: January 1-31, 2025
- **Generation**: Synthetically generated using `generate_dataset.py`

## Dataset Schema

Each record in the CSV file contains the following fields:

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `user_id` | String | Unique identifier for the user | `user_318`, `fraud_42` |
| `ip_address` | String | IP address from which the click originated | `192.168.3.14` |
| `device_id` | String | Unique identifier for the device used | `device_6`, `bot_device_5` |
| `ad_id` | String | Identifier of the advertisement clicked | `ad_18` |
| `timestamp` | DateTime | When the click occurred | `2025-01-01 00:00:39` |

### Data Format Example

```csv
user_id,ip_address,device_id,ad_id,timestamp
user_318,192.168.3.14,device_6,ad_18,2025-01-01 00:00:39
user_353,192.168.11.16,device_59,ad_5,2025-01-01 00:02:29
fraud_7,192.168.1.5,farm_device_12,ad_3,2025-01-01 00:05:00
```

## Dataset Statistics

### Training Dataset (`clicks_dataset.csv`)

- **Total Records**: 15,626 clicks
- **Unique Users**: 601
  - Normal users: 500 (prefix: `user_`)
  - Fraudulent users: 100 (prefix: `fraud_`)
- **Unique IP Addresses**: 1,432
- **Unique Devices**: 380
- **Unique Advertisements**: 50
- **Time Span**: 31 days (full month)
- **Missing Values**:
  - User IDs: 244 (1.6%)
  - IP Addresses: 130 (0.8%)
  - Device IDs: 153 (1.0%)

## Fraud Patterns Included

The dataset contains six distinct patterns designed to simulate real-world click fraud scenarios:

### 1. Normal User Clicks (60% of data)
**Pattern**: Legitimate user behavior
- **Characteristics**:
  - Diverse IP addresses
  - Random device usage
  - Variable click timing
  - Multiple different ads clicked
- **Records**: ~9,376 clicks
- **Purpose**: Baseline for genuine traffic

### 2. Click Farms (10% of data)
**Pattern**: Organized click fraud operations
- **Characteristics**:
  - Same IP address shared across many users
  - Concentrated in specific IP ranges (first 20 IPs)
  - Multiple devices from same location
  - Targeting specific ads (first 10 ads)
  - Device naming: `farm_device_*`
- **Records**: ~1,563 clicks
- **Detection Signals**:
  - High click density from single IP
  - Unusual user-device-IP correlation

### 3. Repeated Clicks (10% of data)
**Pattern**: Burst clicking behavior
- **Characteristics**:
  - Same user, device, and IP combination
  - Multiple clicks on same ad
  - Clicks occur in rapid succession (1-30 seconds apart)
  - Burst size: 3-10 clicks per session
- **Records**: ~1,563 clicks (in bursts)
- **Detection Signals**:
  - Temporal clustering
  - Duplicate click signatures
  - Unnatural frequency

### 4. Bot Behavior (10% of data)
**Pattern**: Automated clicking programs
- **Characteristics**:
  - High frequency from single device
  - Device naming: `bot_device_*`
  - Systematic clicking patterns
  - Mixed user identities
- **Records**: ~1,563 clicks
- **Detection Signals**:
  - Device-centric abnormality
  - Consistent time intervals
  - High click volume per device

### 5. IP Spoofing (5% of data)
**Pattern**: IP address manipulation
- **Characteristics**:
  - One user appears from many different IPs
  - Random IP generation (10.x.x.x range)
  - Same device used across IPs
  - Device naming: `spoof_device_*`
- **Records**: ~781 clicks
- **Detection Signals**:
  - Impossible geographic mobility
  - User-IP mismatch
  - Suspicious IP diversity

### 6. Missing Data (5% of data)
**Pattern**: Incomplete or suspicious records
- **Characteristics**:
  - Random missing user_id (50% probability)
  - Random missing ip_address (30% probability)
  - Random missing device_id (30% probability)
  - Empty string values: `""`
- **Records**: ~781 clicks
- **Detection Signals**:
  - Data quality issues
  - Potential evasion attempts
  - Incomplete tracking

## How the Dataset is Processed

### Phase 1: Data Engineering & Hypergraph Construction

1. **Data Loading**
   ```bash
   python -m src.hypergraph_transform data/clicks_dataset.csv
   ```

2. **Preprocessing Steps**:
   - **Deduplication**: Removes exact duplicate rows
   - **Missing Value Handling**: Filters or flags incomplete records
   - **Label Encoding**: Converts categorical IDs to integers
     - Users → 0, 1, 2, ...
     - IPs → 0, 1, 2, ...
     - Devices → 0, 1, 2, ...
     - Ads → 0, 1, 2, ...

3. **Temporal Windowing**:
   - Default window: 10 minutes
   - Groups clicks occurring within same time window
   - Enables temporal pattern detection

4. **Hypergraph Construction**:

   **Type A - Session-Based Hyperedges**:
   - Each click creates a hyperedge
   - Connects: [user_id, ip_address, device_id]
   - Captures: Individual click signatures
   
   **Type B - Attribute-Based Hyperedges**:
   - Groups users sharing same IP in time window
   - Groups users sharing same device in time window
   - Captures: Collaborative fraud patterns

5. **Output Generation**:
   - **Incidence Matrix (H)**: Shape (num_nodes × num_hyperedges)
     - Sparse matrix format
     - Saved as: `outputs/hypergraph.npz`
   - **Metadata**: JSON format
     - Node mappings
     - Hyperedge types
     - Temporal information
     - Saved as: `outputs/hypergraph.npz.meta.json`

### Phase 2: Model Training

The hypergraph data is fed into the HGNN-TAF model:

```bash
python -m src.hgnn_model
```

**Model Architecture**:
- **Input**: Node features from hypergraph
- **Layers**: 
  - Hypergraph Convolutional Layers
  - GRU for temporal sequences
  - Attention mechanisms
  - Output classification layer
- **Output**: Binary classification (Genuine=0, Fraud=1)

**Training Results** (with 15K+ dataset):
- Accuracy: ~90.62%
- Training epochs: 3
- Parameters: 204,354

### Phase 3: Explainability

```bash
python -m src.xai_explainer
```

**Explanation Process**:
1. Identifies important hyperedges contributing to fraud prediction
2. Highlights critical node features
3. Generates human-readable fraud reports
4. Tests adversarial robustness

## Using the Dataset

### Option 1: Use Existing Training Dataset

The generated dataset is ready to use:
```bash
python -m src.hypergraph_transform data/clicks_dataset.csv
python -m src.hgnn_model
python -m src.xai_explainer
```

### Option 2: Generate Custom Dataset

Modify `generate_dataset.py` to customize:

```python
# Configuration options
NUM_NORMAL_USERS = 500        # Number of legitimate users
NUM_FRAUD_USERS = 100          # Number of fraudulent users
NUM_LEGITIMATE_ADS = 50        # Number of ads
NUM_TOTAL_CLICKS = 10000       # Total click records
START_DATE = datetime(2025, 1, 1)
END_DATE = datetime(2025, 1, 31)
```

Then regenerate:
```bash
python generate_dataset.py
```

### Option 3: Use Your Own Real Dataset

Create a CSV file matching the schema:
```csv
user_id,ip_address,device_id,ad_id,timestamp
your_user_1,192.168.1.1,device_abc,ad_xyz,2025-01-01 12:00:00
```

Process it:
```bash
python -m src.hypergraph_transform path/to/your_data.csv
```

## Fraud Detection Methodology

### How Hypergraphs Capture Fraud

Traditional graphs connect pairs of nodes (edges). Hypergraphs can connect multiple nodes simultaneously (hyperedges), which is ideal for fraud detection:

**Example: Click Farm Detection**

Traditional Graph Limitation:
```
User1 ---> IP_A
User2 ---> IP_A
User3 ---> IP_A
(3 separate edges, pattern not obvious)
```

Hypergraph Advantage:
```
Hyperedge_1: [User1, User2, User3, IP_A, Device_X]
(Single hyperedge captures the entire pattern)
```

### Temporal Patterns

The timestamp field enables detection of:
- **Burst clicking**: Multiple clicks in short time
- **Time-based clustering**: Coordinated fraud activities
- **Temporal anomalies**: Unusual timing patterns

### Multi-dimensional Analysis

The model analyzes correlations across:
1. **User-IP relationships**
2. **User-Device relationships**
3. **IP-Device relationships**
4. **Temporal sequences**
5. **Click frequency patterns**

## Data Quality Considerations

### Intentional Data Issues

The dataset includes realistic data quality issues:
- Missing user IDs (simulates tracking failures)
- Missing IP addresses (simulates proxy/VPN usage)
- Missing device IDs (simulates cookie blocking)

These teach the model to handle real-world imperfect data.

### Balanced Distribution

The 60-40 split (normal vs. fraud patterns) provides:
- Enough normal data to learn legitimate behavior
- Sufficient fraud examples to identify patterns
- Realistic class imbalance similar to production

## Evaluation Metrics

When testing the model with this dataset, key metrics include:

- **Accuracy**: Overall correct predictions
- **Precision**: Of flagged fraud, how many were actually fraud
- **Recall**: Of actual fraud, how many were detected
- **F1 Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Model's ability to distinguish classes

## Visualization

The Streamlit web dashboard (`webapp.py`) visualizes:
- Click distribution over time
- IP address heat maps
- Device usage patterns
- Fraud vs. genuine click ratios
- Hypergraph structure
- Model predictions and explanations

Access via:
```bash
streamlit run webapp.py
# Open: http://localhost:8501
```

## Dataset Limitations

### As a Synthetic Dataset

1. **Simplified Patterns**: Real fraud is more sophisticated
2. **Clean Boundaries**: Actual fraud patterns overlap more
3. **Limited Diversity**: Real-world has more fraud variations
4. **Static Adversaries**: Real fraudsters adapt to detection

### Recommendations for Production

For real-world deployment:
1. **Collect Real Data**: Use actual click logs
2. **Label Ground Truth**: Manual fraud investigation
3. **Continuous Updates**: Fraudsters evolve, dataset must too
4. **Privacy Compliance**: Anonymize sensitive information
5. **Regular Retraining**: Model degrades without fresh data

## Further Reading

- [PHASE_1_DETAILS.md](PHASE_1_DETAILS.md) - Data engineering details
- [PHASE_2_DETAILS.md](PHASE_2_DETAILS.md) - Model architecture
- [PHASE_3_DETAILS.md](PHASE_3_DETAILS.md) - Explainability features
- [README.md](README.md) - Project overview

## Summary

The TrustClick-AI dataset is a comprehensive, synthetic click fraud dataset containing 15,626 records across 6 distinct fraud patterns. It simulates realistic click fraud scenarios including click farms, bot behavior, IP spoofing, and burst clicking. The dataset is processed through a hypergraph construction pipeline that captures complex multi-entity relationships, enabling effective fraud detection through the HGNN-TAF deep learning model.

**Key Strength**: The hypergraph representation naturally captures the multi-party nature of click fraud, where patterns emerge from combinations of users, IPs, devices, and temporal sequences rather than simple pairwise relationships.
