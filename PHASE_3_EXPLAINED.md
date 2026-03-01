# Phase 3 Explained: XAI & Adversarial Robustness

## Simple Overview

Phase 3 makes our fraud detection system **explainable** and **robust**. Think of it like this:

- **Phase 2** = The brain that detects fraud
- **Phase 3** = The ability to explain WHY it's fraud + defending against attacks

---

## 🎯 The Three Main Features

### 1. Explainability (XAI) - "Show Your Work"

**The Problem**: The model says "FRAUD" but nobody knows why.

**The Solution**: Like a teacher asking a student to show their work, we make the model explain its reasoning.

```
Before Phase 3:
┌─────────────┐     ┌─────────────┐
│ Click Data  │ ──▶ │   Model     │ ──▶ "FRAUD" 
└─────────────┘     └─────────────┘      (but why?? 🤷)

After Phase 3:
┌─────────────┐     ┌─────────────┐     ┌──────────────────────────┐
│ Click Data  │ ──▶ │   Model     │ ──▶ │ "FRAUD because:         │
└─────────────┘     └─────────────┘     │ • Same IP as known bot  │
                                        │ • 50 clicks in 10 secs  │
                                        │ • Device used by 100    │
                                        │   different accounts"   │
                                        └──────────────────────────┘
```

### 2. Adversarial Training - "Defense Training"

**The Problem**: Smart fraudsters might try to fool our model.

**The Solution**: We train the model to recognize attack patterns, like vaccinating it against fraud tricks.

```
Normal Training:          Adversarial Training:
                          
Learn: Click → Fraud?     Learn: Click → Fraud?
       Click → Fraud?            Tricky Click → Fraud?
       Click → Fraud?            Fake Pattern → Fraud?
                                 Poisoned Data → Fraud?
                          
Result: Smart, but naive  Result: Smart AND street-smart
```

### 3. Human Reports - "Plain English Please"

**The Problem**: Technical explanations are confusing for analysts.

**The Solution**: Convert technical scores into plain English reports.

```
Technical (Confusing):
{node_mask: [0.92, 0.03, 0.87], edge_mask: [0.76, 0.23], probability: 0.89}

Human-Readable (Clear):
╔══════════════════════════════════════╗
║   🔴 FRAUD DETECTED - HIGH RISK      ║
╠══════════════════════════════════════╣
║   Why this is fraud:                 ║
║   • User clicked 50 times in 10 sec  ║
║   • IP shared by 100 accounts        ║
║   • Device fingerprint = known bot   ║
║                                      ║
║   Recommendation:                    ║
║   • Block immediately                ║
║   • Add IP to blacklist              ║
╚══════════════════════════════════════╝
```

---

## 🔍 How It Works: Step by Step

### Step 1: Make a Prediction

```
User clicks ad
     ↓
Model analyzes:
  - User's click history
  - IP connections
  - Device patterns
  - Time patterns
     ↓
Output: 89% fraud probability
```

### Step 2: Generate Explanation

```
For each component, ask: "How much did you contribute?"

Node Importance (0-100%):
┌─────────────────────────────────────────────┐
│ suspicious_user:   ████████████████  92%    │
│ botnet_ip:         ██████████████    87%    │
│ shared_device:     ██████████        65%    │
│ normal_user:       ██                12%    │
└─────────────────────────────────────────────┘

Feature Importance:
┌─────────────────────────────────────────────┐
│ click_velocity:    █████████████████  95%   │
│ ip_reputation:     ███████████████    88%   │
│ time_of_day:       █████████          55%   │
│ ad_category:       ████               25%   │
└─────────────────────────────────────────────┘
```

### Step 3: Generate Report

```python
# The explanation gets converted to English
{
    "verdict": "FRAUD",
    "confidence": "89%",
    "reasons": [
        "Click velocity 50x above normal (5 clicks/sec vs 0.1)",
        "IP address linked to 100+ accounts",
        "Device used by 15 different users today"
    ],
    "action": "BLOCK"
}
```

---

## 🛡️ Adversarial Attacks Explained

### What Are Adversarial Attacks?

Imagine fraudsters trying to trick the model:

```
Normal Fraud (Easy to Catch):
┌─────────────────────────────────────┐
│ 🤖 Bot clicks 1000 times            │
│    Same IP, same device             │
│    → Model: "Obviously fraud!"      │
└─────────────────────────────────────┘

Adversarial Fraud (Tricky):
┌─────────────────────────────────────┐
│ 🎭 Bot pretends to be human         │
│    Adds random delays               │
│    Uses rotating IPs                │
│    Mimics human patterns            │
│    → Model: "Hmm, not sure..."      │
└─────────────────────────────────────┘
```

### Our Four Defense Types

#### 1. Feature Noise Defense
```
Attack: Add tiny changes to fool model
Defense: Train with noisy data

Original: [0.5, 0.3, 0.8]
Noisy:    [0.52, 0.28, 0.81]

Model learns: "Small changes don't fool me!"
```

#### 2. Edge Perturbation Defense
```
Attack: Add/remove fake connections
Defense: Train with modified graphs

Original:  User ─── IP
Attack:    User ─── Fake_IP

Model learns: "I check connection validity!"
```

#### 3. Node Injection Defense
```
Attack: Add fake users to dilute patterns
Defense: Train with injected nodes

Original:  [Real User 1, Real User 2]
Attack:    [Real User 1, Fake User, Real User 2]

Model learns: "I spot fake nodes!"
```

#### 4. Graph Poisoning Defense
```
Attack: Corrupt training data
Defense: Train with poisoned samples

Model learns: "I'm skeptical of everything!"
```

---

## 📊 Real-World Example

### Scenario: Detecting a Click Farm

```
Incoming Click:
├── user_id: "u_12345"
├── ip_address: "192.168.1.100"
├── device_id: "dev_abc123"
├── ad_id: "ad_sports_gear"
└── timestamp: "2024-01-15 14:32:15"
```

### Phase 3 Analysis:

```
┌─────────────────────────────────────────────────────────────┐
│                    FRAUD ANALYSIS REPORT                     │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  VERDICT: 🔴 FRAUD DETECTED                                  │
│  Confidence: 94.7%                                           │
│  Risk Level: CRITICAL                                        │
│                                                              │
├─────────────────────────────────────────────────────────────┤
│  WHY THIS IS FRAUD:                                          │
│                                                              │
│  1. VELOCITY ANOMALY                                         │
│     This IP made 127 clicks in last hour                     │
│     Normal: 2-5 clicks/hour                                  │
│     ├─ Contribution to detection: 34%                        │
│                                                              │
│  2. DEVICE SHARING                                           │
│     Device "dev_abc123" used by 45 accounts                  │
│     Normal: 1-3 accounts per device                          │
│     ├─ Contribution to detection: 28%                        │
│                                                              │
│  3. IP CLUSTERING                                            │
│     IP connected to known click farm network                 │
│     Related IPs: 192.168.1.101-192.168.1.150                │
│     ├─ Contribution to detection: 25%                        │
│                                                              │
│  4. TIMING PATTERN                                           │
│     Clicks exactly every 2.3 seconds (bot pattern)           │
│     Human variation: 0.5-30 seconds                          │
│     ├─ Contribution to detection: 13%                        │
│                                                              │
├─────────────────────────────────────────────────────────────┤
│  RECOMMENDED ACTIONS:                                        │
│                                                              │
│  ⛔ IMMEDIATE: Block this click                              │
│  📋 SHORT-TERM: Add IP range to watchlist                    │
│  🔍 INVESTIGATION: Review all clicks from this device        │
│  💰 FINANCIAL: Do not bill advertiser for this click         │
│                                                              │
├─────────────────────────────────────────────────────────────┤
│  RELATED ENTITIES TO INVESTIGATE:                            │
│                                                              │
│  Users:   u_12345, u_67890, u_11111 (same device)           │
│  IPs:     192.168.1.100-192.168.1.150 (cluster)             │
│  Devices: dev_abc123, dev_def456 (same network)             │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 💻 Using Phase 3

### Quick Start

```python
from src.hgnn_model import HGNNTAFModel
from src.xai_explainer import ExplainableFraudDetector

# Load your trained model
model = HGNNTAFModel(config)
model.load_state_dict(torch.load('model.pt'))

# Create explainable detector
detector = ExplainableFraudDetector(model, node_mapping)

# Detect and explain
result = detector.detect(
    node_idx=suspicious_user_idx,
    node_features=features,
    H=incidence_matrix,
    temporal_sequences=sequences,
    explain=True,
    generate_report=True
)

# Print the report
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['probability']:.1%}")
print("\nReasons:")
for reason in result['report']['reasons']:
    print(f"  • {reason}")
```

### Training with Adversarial Robustness

```python
from src.xai_explainer import AdversarialTrainer, AdversarialConfig

# Configure attacks
config = AdversarialConfig(
    epsilon=0.1,           # Attack strength (10%)
    attack_ratio=0.2,      # 20% of training is adversarial
    attack_types=[...]     # Which attacks to use
)

# Create trainer
trainer = AdversarialTrainer(model, config)

# Training loop
for epoch in range(100):
    # Normal training
    loss = train_step(data)
    
    # Adversarial training
    adv_loss = trainer.adversarial_training_step(
        node_features, H, temporal_sequences,
        node_indices, labels, optimizer
    )
    
    print(f"Epoch {epoch}: Loss={loss:.4f}, Adv_Loss={adv_loss:.4f}")
```

---

## 🧪 Testing Phase 3

```bash
# Run all Phase 3 tests
cd /home/amilmether/Code/CEA-Project/Phase-1
source .venv/bin/activate
pytest tests/test_xai_explainer.py -v

# Run specific tests
pytest tests/test_xai_explainer.py::TestHypergraphExplainer -v
pytest tests/test_xai_explainer.py::TestAdversarialTrainer -v
pytest tests/test_xai_explainer.py::TestFraudReasonGenerator -v
```

Expected output:
```
tests/test_xai_explainer.py::TestHypergraphExplainer::test_explainer_initialization PASSED
tests/test_xai_explainer.py::TestHypergraphExplainer::test_explain_node_returns_masks PASSED
...
========================= 26 passed in 5.42s =========================
```

---

## 📁 Files Added in Phase 3

```
Phase-1/
├── src/
│   └── xai_explainer.py       # Main Phase 3 code (~800 lines)
│       ├── HypergraphExplainer     # GNNExplainer for hypergraphs
│       ├── AdversarialTrainer      # Attack training
│       ├── AdversarialConfig       # Configuration
│       ├── AdversarialAttackType   # Attack types enum
│       ├── FraudReasonGenerator    # Report generation
│       └── ExplainableFraudDetector # Integrated pipeline
│
├── tests/
│   └── test_xai_explainer.py  # 26 unit tests
│
├── PHASE_3_DETAILS.md         # Technical documentation
└── PHASE_3_EXPLAINED.md       # This file (simple explanation)
```

---

## 🎯 Summary

| Feature | What It Does | Benefit |
|---------|--------------|---------|
| **XAI Explainer** | Shows which entities caused detection | Trust & debugging |
| **Adversarial Training** | Defends against fraud tricks | Robust detection |
| **Human Reports** | Plain English explanations | Easy for analysts |

---

## 🔗 Connection to Other Phases

```
Phase 1 (Data) ─────▶ Phase 2 (Model) ─────▶ Phase 3 (XAI) ─────▶ Phase 4 (Deploy)
   │                      │                      │                      │
   ▼                      ▼                      ▼                      ▼
Hypergraph           Fraud Detection        Explanations          REST API
Construction         + Predictions          + Robustness          + Database
```

Phase 3 takes the Phase 2 model and adds:
1. Explanation capabilities
2. Attack resistance
3. Human-readable reports

These feed into Phase 4 for deployment!
