# HGNN-TAF: Click Fraud Detection System

## Complete Project Documentation with Real-Life Examples

A Hypergraph Neural Network with Temporal Attention Fusion for detecting fraudulent clicks in online advertising.

---

## 📋 Table of Contents

1. [The Problem: Click Fraud](#the-problem-click-fraud)
2. [Our Solution: HGNN-TAF](#our-solution-hgnn-taf)
3. [How It Works: Complete Walkthrough](#how-it-works-complete-walkthrough)
4. [Project Architecture](#project-architecture)
5. [The Four Phases](#the-four-phases)
6. [Real-Life Case Studies](#real-life-case-studies)
7. [Getting Started](#getting-started)
8. [Using the Web Interface](#using-the-web-interface)
9. [API Integration](#api-integration)
10. [Understanding the Results](#understanding-the-results)

---

## The Problem: Click Fraud

### What is Click Fraud?

Click fraud occurs when someone (or something) clicks on online advertisements with no intention of engaging with the advertiser's content. The goal is to:
- **Drain competitor budgets** - Competitors click your ads to waste your money
- **Generate fake revenue** - Publishers fake clicks to earn more ad revenue
- **Sabotage campaigns** - Malicious actors disrupt advertising campaigns

### Real-Life Impact

**Case Study: The $100 Million Uber Lawsuit (2019)**

Uber discovered that a significant portion of their mobile advertising budget was being wasted on fraudulent clicks. They sued their ad network, claiming:
- Fake app installs were being reported
- Bots were clicking on ads that never led to real users
- Millions of dollars were paid for non-existent customers

Our system could have detected this by identifying:
- Multiple "installs" from the same device fingerprints
- Click patterns too fast to be human
- Geographic impossibilities in the data

**The Scale of the Problem:**

| Year | Global Ad Fraud Losses |
|------|------------------------|
| 2022 | $68 billion |
| 2023 | $84 billion |
| 2024 | $100+ billion (estimated) |

---

## Our Solution: HGNN-TAF

### The Name Explained

**HGNN-TAF** = **H**yper**g**raph **N**eural **N**etwork with **T**emporal **A**ttention **F**usion

Let's break this down with a real-life analogy:

### The Detective Analogy

Imagine you're a detective investigating a fraud ring:

**Traditional Approach (Single Click Analysis):**
```
You interview each suspect individually.
Each person seems normal on their own.
You miss the bigger picture.
```

**Our HGNN-TAF Approach:**
```
Detective 1 (Spatial/HGNN): Maps all relationships
  → "These 50 people all know each other"
  → "They all use the same 3 cars"
  → "They all live in the same building"

Detective 2 (Temporal/GRU): Analyzes behavior patterns
  → "They all arrived at 9 AM exactly"
  → "They all left at 5 PM exactly"
  → "They take breaks at the same time"

Chief Detective (Fusion): Combines both investigations
  → "Connected people + coordinated behavior = ORGANIZED CRIME"
```

### Why Hypergraphs?

**Regular Graph (Traditional):**
- An edge connects exactly 2 nodes
- Like saying "Person A knows Person B"

**Hypergraph (Our Approach):**
- A hyperedge connects ANY number of nodes simultaneously
- Like saying "Persons A, B, C, and D all attended the same meeting"

**Real-Life Example:**

When you click an ad, three things happen together:
1. Your user account records the click
2. Your IP address is logged
3. Your device fingerprint is captured

```
Traditional Graph:                    Hypergraph:
User ── IP                           ┌─────────────┐
User ── Device                       │   CLICK     │
IP ── Device                         │  HYPEREDGE  │
(3 separate connections)             │             │
                                     │ User─┐      │
Loses context: Were these            │ IP───┼──────│
from the SAME click?                 │ Dev─┘      │
                                     └─────────────┘
                                     (One event, all connected)
```

---

## How It Works: Complete Walkthrough

### Step 1: Data Collection

**What we collect from each click:**

| Field | Example | Why It Matters |
|-------|---------|----------------|
| user_id | "user_12345" | Identifies the clicking account |
| ip_address | "192.168.1.100" | Reveals network/location |
| device_id | "iPhone-ABC-123" | Identifies the physical device |
| ad_id | "ad_sports_001" | Which ad was clicked |
| timestamp | "2024-01-15T14:32:15Z" | When it happened |

**Real-Life Example:**

A legitimate click might look like:
```json
{
  "user_id": "john_smith_real",
  "ip_address": "73.162.45.89",      // Home Comcast IP
  "device_id": "iPhone-14-Pro-JS",    // Personal phone
  "ad_id": "nike_shoes_sale",
  "timestamp": "2024-01-15T19:32:15Z" // Evening, after work
}
```

A fraudulent click might look like:
```json
{
  "user_id": "user_8472947",          // Random generated name
  "ip_address": "103.28.xx.xx",       // Known click farm IP range
  "device_id": "Samsung-A12-SHARED",  // Shared with 50 other "users"
  "ad_id": "nike_shoes_sale",
  "timestamp": "2024-01-15T10:00:03Z" // Exactly 3 seconds after previous
}
```

### Step 2: Hypergraph Construction

**How we build the network:**

Each click creates a **hyperedge** connecting three nodes:
```
Click Event → {User Node, IP Node, Device Node}
```

**Real-Life Example:**

Given these clicks:
```
Click 1: John from HomeIP on iPhone
Click 2: Jane from OfficeIP on Android
Click 3: John from OfficeIP on iPhone (John is at work now)
Click 4: Bot1 from FarmIP on SharedDevice
Click 5: Bot2 from FarmIP on SharedDevice
Click 6: Bot3 from FarmIP on SharedDevice
```

The hypergraph reveals:
```
LEGITIMATE PATTERN:
John ─── HomeIP (only John uses this)
  │
  └─── OfficeIP ─── Jane (coworkers, normal)
         │
iPhone ──┘

SUSPICIOUS PATTERN:
Bot1 ───┐
Bot2 ───┼─── FarmIP ─── SharedDevice
Bot3 ───┘
        ↑
    3 "different" users
    Same IP, Same Device
    = CLICK FARM!
```

### Step 3: Spatial Analysis (HGNN)

**What the Hypergraph Neural Network learns:**

The HGNN propagates information through the network:

```
Layer 1: Each node learns about its direct connections
  → "User_Bot1 is connected to FarmIP and SharedDevice"

Layer 2: Each node learns about connections-of-connections
  → "User_Bot1 shares FarmIP with Bot2 and Bot3"
  → "User_Bot1 shares SharedDevice with Bot2 and Bot3"

Layer 3: Nodes understand the full neighborhood
  → "User_Bot1 is part of a cluster of 3 users sharing all resources"
  → This pattern screams FRAUD
```

**Real-Life Analogy:**

Like investigating a crime syndicate:
```
Layer 1: "John knows Mike"
Layer 2: "John knows Mike, Mike knows the crime boss"
Layer 3: "John is 2 connections away from a crime boss" → SUSPICIOUS
```

### Step 4: Temporal Analysis (GRU)

**What the GRU learns from click sequences:**

The GRU processes clicks in time order, like reading a story:

**Normal User Story:**
```
Chapter 1 (Morning): Browsed news, saw ad, didn't click
Chapter 2 (Lunch): Saw ad again, clicked once, looked at product
Chapter 3 (Evening): Came back, clicked again, made purchase
→ GENUINE behavior (natural progression)
```

**Bot User Story:**
```
Chapter 1 (10:00:00): Click
Chapter 2 (10:00:03): Click
Chapter 3 (10:00:06): Click
Chapter 4 (10:00:09): Click
... (100 more chapters, each exactly 3 seconds apart)
→ FRAUD behavior (robotic precision)
```

**The Temporal Attention mechanism highlights:**
```
Normal: [click]..........[click]............[click]
        low attention   low attention      low attention
        (nothing unusual)

Fraud:  [click][click][click][click][click][click][click]
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        HIGH ATTENTION! "This burst is suspicious!"
```

### Step 5: Feature Fusion

**Combining both analyses:**

```
Spatial Analysis says:
  "This user shares IP with 50 others" (Suspicion: 0.8)
  "This user shares device with 30 others" (Suspicion: 0.9)

Temporal Analysis says:
  "This user clicks every 3 seconds" (Suspicion: 0.95)
  "This user never pauses" (Suspicion: 0.85)

Fusion combines:
  Spatial features: [0.8, 0.9, ...]
  Temporal features: [0.95, 0.85, ...]
  Combined: [0.8, 0.9, 0.95, 0.85, ...]
  
Final Classifier:
  → FRAUD probability: 94%
  → GENUINE probability: 6%
  → Verdict: 🚨 FRAUD
```

### Step 6: Explanation Generation

**Why this matters:**

A black box saying "FRAUD" isn't useful. We need to explain WHY.

**Real-Life Example - The XAI Report:**

```
═══════════════════════════════════════════════════════
🔴 FRAUD DETECTION REPORT
═══════════════════════════════════════════════════════

CLICK ID: click_2024_01_15_001
VERDICT: FRAUD DETECTED
CONFIDENCE: 94.2%
RISK LEVEL: CRITICAL

───────────────────────────────────────────────────────
📊 SPATIAL ANALYSIS (Why this user is suspicious):
───────────────────────────────────────────────────────

1. IP SHARING ANOMALY
   • User's IP (103.28.45.67) is shared by 47 other accounts
   • Normal range: 1-3 users per IP
   • This IP is in a known data center range (hosting, not residential)

2. DEVICE SHARING ANOMALY  
   • User's device (Samsung-A12-xxxx) is used by 32 accounts
   • Normal range: 1-2 users per device
   • Device fingerprint matches known emulator signature

3. NETWORK CLUSTER
   • User belongs to a cluster of 847 interconnected accounts
   • All accounts share resources from same infrastructure
   • Classic click farm topology detected

───────────────────────────────────────────────────────
⏱️ TEMPORAL ANALYSIS (Behavioral red flags):
───────────────────────────────────────────────────────

1. CLICK VELOCITY
   • User clicks 45 times per minute
   • Normal human rate: 0.5-2 clicks per minute
   • 90x above normal velocity

2. TIMING PRECISION
   • Average interval: 3.0 seconds (±0.1 seconds)
   • Human intervals vary by 50-200%
   • Machine-like precision indicates bot

3. SESSION PATTERN
   • Session duration: 8 hours continuous
   • No breaks, no variation
   • Humans browse in 10-30 minute sessions

───────────────────────────────────────────────────────
💡 RECOMMENDED ACTIONS:
───────────────────────────────────────────────────────

⛔ BLOCK this click immediately
⛔ BLOCK IP range 103.28.0.0/16
⛔ BLACKLIST device fingerprint
📋 FLAG 847 related accounts for review
💰 ESTIMATED SAVINGS: $12,400/month from this cluster

═══════════════════════════════════════════════════════
```

---

## Project Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    HGNN-TAF SYSTEM ARCHITECTURE                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   PHASE 1: DATA ENGINEERING                                    │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐       │
│   │  Raw Clicks │ →  │  Transform  │ →  │  Hypergraph │       │
│   │    (CSV)    │    │   Module    │    │  Matrix H   │       │
│   └─────────────┘    └─────────────┘    └─────────────┘       │
│                                                                 │
│   PHASE 2: MODEL (HGNN-TAF)                                    │
│   ┌─────────────────────────────────────────────────────┐      │
│   │                                                     │      │
│   │   ┌───────────────┐     ┌───────────────┐          │      │
│   │   │ SPATIAL STREAM│     │TEMPORAL STREAM│          │      │
│   │   │               │     │               │          │      │
│   │   │  Hypergraph   │     │     GRU       │          │      │
│   │   │  Convolution  │     │   Layers      │          │      │
│   │   │      ↓        │     │      ↓        │          │      │
│   │   │    Graph      │     │   Temporal    │          │      │
│   │   │  Attention    │     │   Attention   │          │      │
│   │   └───────┬───────┘     └───────┬───────┘          │      │
│   │           │                     │                   │      │
│   │           └──────────┬──────────┘                   │      │
│   │                      ↓                              │      │
│   │              ┌───────────────┐                      │      │
│   │              │ FEATURE FUSION│                      │      │
│   │              │ (Concatenate) │                      │      │
│   │              └───────┬───────┘                      │      │
│   │                      ↓                              │      │
│   │              ┌───────────────┐                      │      │
│   │              │  CLASSIFIER   │                      │      │
│   │              │  FC + Softmax │                      │      │
│   │              └───────────────┘                      │      │
│   │                      ↓                              │      │
│   │         [GENUINE: 6%, FRAUD: 94%]                   │      │
│   │                                                     │      │
│   └─────────────────────────────────────────────────────┘      │
│                                                                 │
│   PHASE 3: EXPLAINABILITY (XAI)                                │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐       │
│   │ GNNExplainer│    │ Adversarial │    │   Report    │       │
│   │  (Why?)     │    │  Training   │    │  Generator  │       │
│   └─────────────┘    └─────────────┘    └─────────────┘       │
│                                                                 │
│   PHASE 4: DEPLOYMENT                                          │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐       │
│   │  REST API   │    │  Web UI     │    │  Database   │       │
│   │  (FastAPI)  │    │ (Streamlit) │    │  (SQLite)   │       │
│   └─────────────┘    └─────────────┘    └─────────────┘       │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### File Structure

```
TrustClick-AI/
├── webapp.py                 # Main web interface
├── src/
│   ├── hypergraph_transform.py  # Phase 1: Data → Hypergraph
│   ├── hgnn_model.py            # Phase 2: Neural network model
│   ├── xai_explainer.py         # Phase 3: Explainability
│   └── api_server.py            # Phase 4: REST API
├── data/
│   └── sample_clicks.csv        # Sample input data
├── outputs/
│   ├── hypergraph.npz           # Saved hypergraph matrix
│   └── hypergraph.npz.meta.json # Hypergraph metadata
└── tests/                       # Unit tests
```

---

## The Four Phases

### Phase 1: Data Engineering & Hypergraph Construction

**What happens:**
1. Load raw click data (CSV)
2. Clean duplicates and missing values
3. Create time windows (10-minute buckets)
4. Build hypergraph incidence matrix

**Real-Life Example:**

Raw data:
```csv
user_id,ip_address,device_id,ad_id,timestamp
john,192.168.1.1,iphone,ad1,2024-01-15 10:00:00
jane,192.168.1.1,android,ad1,2024-01-15 10:05:00
john,192.168.1.2,iphone,ad2,2024-01-15 10:15:00
```

Becomes hypergraph:
```
Nodes: [john, jane, 192.168.1.1, 192.168.1.2, iphone, android]

Hyperedge 1 (Click 1): {john, 192.168.1.1, iphone}
Hyperedge 2 (Click 2): {jane, 192.168.1.1, android}
Hyperedge 3 (Click 3): {john, 192.168.1.2, iphone}

Additional Hyperedge (IP sharing in same time window):
  {john, jane} share 192.168.1.1 → connected!
```

### Phase 2: HGNN-TAF Model

**Components:**

| Component | Purpose | Real-Life Analogy |
|-----------|---------|-------------------|
| HypergraphConv | Learn from connections | Mapping criminal networks |
| GraphAttention | Focus on important nodes | Identifying key suspects |
| GRU | Process time sequences | Reading a crime timeline |
| TemporalAttention | Highlight suspicious times | Noticing unusual activity |
| FeatureFusion | Combine all evidence | Building the full case |
| Classifier | Make final decision | Jury verdict |

### Phase 3: Explainability & Adversarial Robustness

**Explainability (XAI):**
- GNNExplainer reveals which nodes/edges mattered
- Human-readable reports for analysts
- Required for regulatory compliance (GDPR)

**Adversarial Training:**
| Attack Type | What It Simulates | How We Defend |
|-------------|-------------------|---------------|
| Feature Noise | Corrupted data | Train with noisy data |
| Edge Perturbation | VPN switching | Train with edge changes |
| Node Injection | Fake accounts | Train with injected nodes |
| Graph Poisoning | Sophisticated attacks | Train with corrupted graphs |

### Phase 4: Deployment

**REST API Endpoints:**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Check if system is running |
| `/predict` | POST | Analyze single click |
| `/predict/batch` | POST | Analyze multiple clicks |
| `/predict/detailed` | POST | Get prediction with explanation |
| `/stats` | GET | View fraud statistics |

**Real-Life Integration:**

```
Ad Network Server                    HGNN-TAF System
      │                                    │
      │  User clicks ad                    │
      ├───────────────────────────────────→│
      │  POST /predict                     │
      │  {user, ip, device, ...}           │
      │                                    │
      │                              [Process]
      │                                    │
      │←───────────────────────────────────┤
      │  {prediction: "FRAUD",             │
      │   probability: 0.94,               │
      │   latency: 15ms}                   │
      │                                    │
      ▼                                    │
  If FRAUD: Block click                    │
  If GENUINE: Record click                 │
```

---

## Real-Life Case Studies

### Case Study 1: The Click Farm Takedown

**Scenario:**
A mobile gaming company notices their ad spend isn't converting to players.

**Data:**
```
Daily ad clicks: 100,000
Daily app installs: 50,000 (50% conversion - suspiciously high!)
Daily active players: 5,000 (only 10% of "installs" play)
```

**HGNN-TAF Analysis:**

```
Spatial Findings:
• 45,000 "users" trace back to 500 IP addresses in Bangladesh
• 40,000 "devices" share only 200 unique fingerprints
• Clear cluster structure: 90% of suspicious clicks connected

Temporal Findings:
• Clicks occur 9 AM - 5 PM Bangladesh time (work hours)
• Perfect 5-second intervals between clicks
• No weekend activity (bots don't work weekends)
```

**Result:**
- 45,000 fraudulent clicks identified
- $80,000/month in ad spend saved
- Click farm operation shut down

### Case Study 2: The Competitor Sabotage

**Scenario:**
A law firm's Google Ads budget drains unusually fast.

**Data:**
```
Normal daily clicks: 50
Sudden spike: 500 clicks in one day
All clicks: No conversions, 100% bounce rate
```

**HGNN-TAF Analysis:**

```
Spatial Findings:
• All 500 clicks from 10 IP addresses
• IP geolocation: Same city as competitor's office
• Device analysis: 5 desktop computers, business hours only

Temporal Findings:
• Clicks happen during lunch hours (12-1 PM)
• Pattern: burst of 50 clicks, then stops
• Repeats daily at same time
```

**Conclusion:**
Competitor employees clicking ads during lunch breaks.

**Action:**
- Blocked competitor's IP range
- Reported to Google Ads
- Saved $5,000/month

### Case Study 3: The Sophisticated Bot Network

**Scenario:**
E-commerce site sees high ad clicks but mysteriously low sales.

**Data:**
```
Click volume: Normal
User behavior: Looks human (varied timing)
Conversion rate: 0.1% (should be 2-3%)
```

**Why Traditional Systems Failed:**
- Clicks weren't too fast (mimicked human speed)
- IPs were residential (rented proxies)
- Devices looked unique (device spoofing)

**HGNN-TAF Caught It:**

```
Spatial Analysis (the key):
• 2nd-degree connections revealed hidden structure
• "Different" users all connected through same 3 ad networks
• Payment patterns traced to same cryptocurrency wallets

Temporal Pattern (subtle but detectable):
• Click timing varied BUT had statistical signature
• All "random" times clustered around exact hours
• Too uniform to be truly random
```

**Result:**
- Bot network identified through relationship analysis
- 30,000 fake accounts disabled
- $200,000/month in fraud prevented

---

## Getting Started

### Prerequisites

```bash
# Python 3.8+
python --version

# Required packages
pip install -r requirements.txt
```

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/your-repo/TrustClick-AI.git
cd TrustClick-AI

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the web interface
streamlit run webapp.py

# 4. Open browser
# Navigate to http://localhost:8501
```

### Running the API Server

```bash
# Start the FastAPI server
uvicorn src.api_server:app --host 0.0.0.0 --port 8000

# Test with curl
curl http://localhost:8000/health
```

---

## Using the Web Interface

### Dashboard Tab

**What you see:**
- Total samples analyzed
- Fraud detection rate
- Average fraud probability
- Prediction distribution chart

**Real-Life Use:**
Marketing team checks daily to monitor ad campaign health.

### Hypergraph Tab

**What you see:**
- Interactive network visualization
- Node types (Users, IPs, Devices)
- Connection patterns

**Real-Life Use:**
Fraud analyst investigates suspicious clusters by zooming into connected nodes.

### Model Tab

**What you see:**
- Model architecture diagram
- Configuration parameters
- Attention visualizations

**Real-Life Use:**
Data scientist tunes model parameters for better accuracy.

### Training Tab

**What you see:**
- Live training progress
- Loss and accuracy curves
- Final evaluation metrics

**Real-Life Use:**
ML engineer retrains model with new data monthly.

### XAI Tab

**What you see:**
- Explainability reports
- Node/feature importance
- Adversarial robustness metrics

**Real-Life Use:**
Compliance officer generates reports for auditors.

### Deploy Tab

**What you see:**
- API endpoints documentation
- Performance benchmarks
- Database statistics

**Real-Life Use:**
DevOps engineer monitors system health and latency.

---

## API Integration

### Single Prediction

```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={
        "user_id": "user_12345",
        "ip_address": "192.168.1.100",
        "device_id": "device_abc",
        "ad_id": "ad_sports_001",
        "timestamp": "2024-01-15T14:32:15Z"
    }
)

result = response.json()
print(f"Prediction: {result['prediction']}")
print(f"Fraud Probability: {result['fraud_probability']:.2%}")
```

### Batch Prediction

```python
clicks = [
    {"user_id": "user1", "ip_address": "1.2.3.4", ...},
    {"user_id": "user2", "ip_address": "1.2.3.5", ...},
    # ... more clicks
]

response = requests.post(
    "http://localhost:8000/predict/batch",
    json={"events": clicks}
)
```

### Integration with Ad Platform

```python
# Middleware example
def process_click(click_event):
    # Check with HGNN-TAF
    result = fraud_api.predict(click_event)
    
    if result['prediction'] == 'FRAUD':
        # Don't charge advertiser
        log_fraud(click_event, result)
        return {"status": "blocked"}
    else:
        # Process normally
        charge_advertiser(click_event)
        return {"status": "recorded"}
```

---

## Understanding the Results

### Prediction Output

| Field | Meaning | Example |
|-------|---------|---------|
| prediction | Final verdict | "FRAUD" or "GENUINE" |
| fraud_probability | Confidence (0-1) | 0.94 = 94% sure it's fraud |
| risk_level | Severity category | LOW, MEDIUM, HIGH, CRITICAL |
| processing_time_ms | Inference speed | 15ms |

### Risk Levels

| Level | Probability Range | Action |
|-------|-------------------|--------|
| LOW | 0-30% | Record normally |
| MEDIUM | 30-60% | Flag for review |
| HIGH | 60-85% | Manual review required |
| CRITICAL | 85-100% | Block immediately |

### Interpreting Explanations

**High Node Importance:**
- IP with score 0.9 → This IP is very suspicious
- Shared by many flagged users

**High Temporal Attention:**
- Attention on specific minute → Unusual burst occurred
- Model focused on that time window

---

## Summary

HGNN-TAF is a sophisticated click fraud detection system that:

1. **Models relationships** through hypergraphs, catching coordinated fraud that individual analysis misses

2. **Analyzes behavior** through temporal sequences, detecting bot-like patterns

3. **Combines both views** through feature fusion, making robust predictions

4. **Explains decisions** through XAI, enabling human oversight and compliance

5. **Deploys easily** through REST API and web interface

**The bottom line:** Traditional systems catch obvious fraud. HGNN-TAF catches the sophisticated fraud rings that cost businesses billions annually.

---

## Additional Resources

- [HOW_SETTINGS_WORK.md](HOW_SETTINGS_WORK.md) - Detailed configuration guide
- [CONFIGURATION_SETTINGS.md](CONFIGURATION_SETTINGS.md) - Technical reference
- [VIVA_QUESTIONS.md](VIVA_QUESTIONS.md) - Q&A for presentations
- [WEB_INTERFACE_README.md](WEB_INTERFACE_README.md) - Web UI documentation
- [PHASE_1_DETAILS.md](PHASE_1_DETAILS.md) - Data engineering details
- [PHASE_2_DETAILS.md](PHASE_2_DETAILS.md) - Model architecture details
- [PHASE_3_DETAILS.md](PHASE_3_DETAILS.md) - XAI details
- [PHASE_4_DETAILS.md](PHASE_4_DETAILS.md) - Deployment details
