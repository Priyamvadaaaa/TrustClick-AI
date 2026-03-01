# How HGNN-TAF Works: A Simple Explanation

## What Does This System Do?

HGNN-TAF detects **click fraud** - when bots or malicious users fake clicks on ads to steal money from advertisers.

---

## The Two-Brain Approach

Think of HGNN-TAF as having **two brains** that work together:

### 🧠 Brain 1: Spatial Stream (Who is connected to whom?)

This brain looks at **relationships** between users, IP addresses, and devices.

**Example:**
```
User A clicks from IP-1 using Phone-1
User B clicks from IP-1 using Phone-2  ← Same IP as User A!
User C clicks from IP-2 using Phone-1  ← Same Phone as User A!
```

The Spatial Brain thinks: *"Hmm, User A, B, and C are suspiciously connected. They might be working together to commit fraud!"*

### 🧠 Brain 2: Temporal Stream (How do they behave over time?)

This brain looks at **click patterns** over time.

**Example - Normal User:**
```
9:00 AM  - 1 click
9:30 AM  - 1 click  
2:00 PM  - 1 click
6:00 PM  - 1 click
```
*Spread out, natural pattern*

**Example - Fraudulent Bot:**
```
9:00:00 AM - 1 click
9:00:01 AM - 1 click
9:00:02 AM - 1 click
9:00:03 AM - 1 click
... 100 clicks in 1 minute!
```
*Suspicious burst pattern!*

---

## How It Works Step-by-Step

### Step 1: Build the Hypergraph (Phase 1)

From raw click data, we create a **hypergraph** - a special structure that connects multiple things at once.

```
Click Event: User-1, IP-A, Device-X, Ad-5, 10:00 AM
                    ↓
         Creates a HYPEREDGE
                    ↓
    ┌─────────────────────────────────┐
    │  Hyperedge connects:            │
    │  • User-1  ●────────────●       │
    │  • IP-A    ●────────────●       │
    │  • Device-X●────────────●       │
    └─────────────────────────────────┘
```

### Step 2: Spatial Learning (HGNN)

The hypergraph neural network learns **who is suspicious** based on connections.

```python
# Simplified concept:
for each node (user/IP/device):
    1. Look at all connected hyperedges
    2. Gather information from neighbors
    3. Update understanding of this node
    
# After learning:
# - Nodes in many fraud-like patterns → High fraud score
# - Nodes in normal patterns → Low fraud score
```

**Visual Example:**
```
Before Learning:          After Learning:
                          
User-1  ○                 User-1  ○ (score: 0.2 - normal)
   │                         │
   ├── IP-A ○                ├── IP-A ○ (score: 0.8 - suspicious!)
   │    │                    │    │
   │    └── User-2 ○         │    └── User-2 ○ (score: 0.7)
   │                         │
   └── Device-X ○            └── Device-X ○ (score: 0.3 - normal)
```

### Step 3: Temporal Learning (GRU)

The GRU processes click **sequences** to spot unusual timing.

```python
# User's click history (sequence):
clicks = [
    {"time": "10:00", "ad": "ad-1"},
    {"time": "10:01", "ad": "ad-2"},  # Only 1 min later!
    {"time": "10:02", "ad": "ad-3"},  # Again 1 min!
    {"time": "10:03", "ad": "ad-4"},  # Pattern detected!
]

# GRU processes this sequence:
# Step 1: See click 1 → "Normal"
# Step 2: See click 2 → "Quick, but okay"
# Step 3: See click 3 → "Very fast clicking..."
# Step 4: See click 4 → "ALERT! Suspicious pattern!"
```

### Step 4: Attention (Focus on What Matters)

**Graph Attention:** "Which users/IPs are most important?"
```
IP-A used by 50 users in 1 hour → HIGH ATTENTION (very suspicious!)
IP-B used by 2 users in 1 day  → low attention (normal)
```

**Temporal Attention:** "Which time window is most suspicious?"
```
10:00-10:05 AM: 100 clicks → HIGH ATTENTION (suspicious burst!)
10:05-10:10 AM: 2 clicks   → low attention (normal)
```

### Step 5: Combine and Decide

```
Spatial Embedding (from HGNN):  [0.8, 0.3, 0.6, ...]  "Who they're connected to"
                                        +
Temporal Embedding (from GRU):  [0.9, 0.7, 0.4, ...]  "How they behave over time"
                                        ↓
                                   CONCATENATE
                                        ↓
Fused Features:                 [0.8, 0.3, 0.6, 0.9, 0.7, 0.4, ...]
                                        ↓
                                 CLASSIFIER (FC layers)
                                        ↓
                            Genuine: 15%  |  Fraud: 85%
                                        ↓
                                   FRAUD DETECTED! 🚨
```

---

## Real Code Example

```python
from src.hgnn_model import HGNNTAFModel, create_demo_data
import torch

# 1. Create sample data
data = create_demo_data(
    num_users=100,    # 100 users
    num_ips=20,       # 20 unique IP addresses
    num_devices=30,   # 30 unique devices
    num_clicks=500,   # 500 click events
    fraud_ratio=0.1   # 10% are fraudulent
)

# 2. Configure the model
config = {
    'node_feature_size': 64,      # Size of node embeddings
    'temporal_feature_size': 32,  # Size of click features
    'hidden_size': 128,           # Hidden layer size
    'num_hgnn_layers': 2,         # HGNN depth
    'num_gru_layers': 2,          # GRU depth
    'attention_heads': 4,         # Multi-head attention
    'dropout': 0.2,               # Regularization
    'num_classes': 2              # Genuine (0) or Fraud (1)
}

# 3. Create the model
model = HGNNTAFModel(config)

# 4. Run prediction
model.eval()
with torch.no_grad():
    output = model(
        node_features=data['node_features'],      # Features for users, IPs, devices
        H=data['H'],                               # Hypergraph connections
        temporal_sequences=data['temporal_sequences'],  # Click sequences
        node_indices=data['node_indices']          # Which users to classify
    )

# 5. See results
print("Predictions:", output['predictions'])
# Output: tensor([0, 1, 0, 0, 1, 0, ...])
#         0 = Genuine, 1 = Fraud

print("Probabilities:", output['probabilities'][:3])
# Output: tensor([[0.85, 0.15],   # 85% genuine, 15% fraud
#                 [0.20, 0.80],   # 20% genuine, 80% fraud ← FRAUD!
#                 [0.92, 0.08]])  # 92% genuine, 8% fraud
```

---

## End-to-End Pipeline

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         CLICK FRAUD DETECTION                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  1. RAW DATA (CSV)                                                      │
│     ┌─────────────────────────────────────────────────────┐            │
│     │ user_id, ip_address, device_id, ad_id, timestamp    │            │
│     │ user1,   ip1,        dev1,      ad1,   10:00:00     │            │
│     │ user2,   ip1,        dev2,      ad2,   10:00:05     │            │
│     └─────────────────────────────────────────────────────┘            │
│                              ↓                                          │
│  2. PHASE 1: Build Hypergraph                                          │
│     • Create incidence matrix H                                         │
│     • Map users, IPs, devices to node indices                          │
│                              ↓                                          │
│  3. PHASE 2: Neural Network Processing                                 │
│                                                                         │
│     ┌──────────────┐          ┌──────────────┐                         │
│     │   SPATIAL    │          │   TEMPORAL   │                         │
│     │  (Hypergraph │          │    (GRU +    │                         │
│     │   + Graph    │          │   Temporal   │                         │
│     │  Attention)  │          │  Attention)  │                         │
│     └──────┬───────┘          └──────┬───────┘                         │
│            │                         │                                  │
│            └────────────┬────────────┘                                  │
│                         ↓                                               │
│                 ┌───────────────┐                                       │
│                 │ FEATURE FUSION │                                      │
│                 │  (Concatenate) │                                      │
│                 └───────┬───────┘                                       │
│                         ↓                                               │
│                 ┌───────────────┐                                       │
│                 │  CLASSIFIER   │                                       │
│                 │  (FC + Softmax)│                                      │
│                 └───────┬───────┘                                       │
│                         ↓                                               │
│  4. OUTPUT                                                              │
│     ┌─────────────────────────────────────────────────────┐            │
│     │ Click 1: Genuine (95%)                              │            │
│     │ Click 2: FRAUD (87%)  🚨                            │            │
│     │ Click 3: Genuine (91%)                              │            │
│     └─────────────────────────────────────────────────────┘            │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Why This Approach Works

| Traditional Methods | HGNN-TAF |
|---------------------|----------|
| Look at one click at a time | Sees connections between clicks |
| Miss coordinated attacks | Catches fraud rings sharing IPs/devices |
| Fixed rules (if clicks > 100, fraud) | Learns patterns automatically |
| Can't adapt | Improves with more data |

---

## Key Takeaways

1. **Hypergraph** = Captures group relationships (user + IP + device together)
2. **GRU** = Understands behavior patterns over time
3. **Attention** = Focuses on suspicious nodes and time windows
4. **Fusion** = Combines spatial + temporal for final decision

---

## Run the Demo

```bash
cd /home/amilmether/Code/CEA-Project/Phase-1
python -m src.hgnn_model
```

This runs a demo with synthetic data showing the model in action!
