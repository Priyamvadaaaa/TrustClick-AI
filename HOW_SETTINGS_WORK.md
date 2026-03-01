# How Configuration Settings Work

A user-friendly guide explaining how each setting affects the HGNN-TAF Click Fraud Detection System.

---

## 🎛️ Data Settings (Sidebar)

These settings control the **synthetic demo data** generated for testing and demonstration.

### Number of Users (20-200)

**What it does:** Creates simulated user accounts in the demo.

**How it works:**
- Each user is a **node** in the hypergraph
- Users get connected to IPs and devices through their clicks
- More users = larger network = more complex relationships

**When to increase:**
- Testing scalability
- Simulating real-world scenarios with many accounts

**When to decrease:**
- Faster processing
- Clearer visualizations (fewer nodes to display)

---

### Number of IPs (5-50)

**What it does:** Creates simulated IP addresses in the network.

**How it works:**
- IPs are **shared resources** - multiple users can click from the same IP
- When users share an IP, they get connected in the hypergraph
- Fewer IPs = more sharing = denser fraud detection patterns

**Real-world meaning:**
- **Shared IPs** often indicate:
  - VPN/proxy usage (suspicious)
  - Office networks (legitimate)
  - Botnets (fraudulent)

**Fraud detection impact:**
```
Few IPs + Many Users = High sharing = More "suspicious" connections detected
Many IPs + Few Users = Low sharing = Fewer connections to analyze
```

---

### Number of Devices (10-50)

**What it does:** Creates simulated devices (phones, computers, tablets).

**How it works:**
- Devices are another **shared resource**
- Multiple users on one device = connected in hypergraph
- Device fingerprinting helps identify fraud rings

**Real-world meaning:**
- **Shared devices** often indicate:
  - Click farms (many accounts, few devices)
  - Family computers (legitimate)
  - Bot emulators (fraudulent)

---

### Number of Clicks (100-1000)

**What it does:** Total click events to generate.

**How it works:**
- Each click creates a **hyperedge** connecting: `User + IP + Device`
- More clicks = more hyperedges = richer graph structure
- The model learns patterns from these click relationships

**Performance impact:**
```
100 clicks  → Fast processing, limited patterns
500 clicks  → Balanced (recommended for demo)
1000 clicks → Slower, more detailed patterns
```

---

### Fraud Ratio (0.05-0.5)

**What it does:** Percentage of clicks that are fraudulent.

**How it works:**
- Sets ground truth labels for training/evaluation
- 0.1 = 10% fraud, 90% genuine (realistic)
- 0.5 = 50% fraud, 50% genuine (balanced)

**Real-world values:**
| Scenario | Typical Fraud Ratio |
|----------|---------------------|
| Clean network | 1-5% |
| Normal network | 5-15% |
| Under attack | 20-40% |
| Click farm | 50%+ |

**Training impact:**
- **Low ratio (0.05-0.1):** Model sees mostly genuine clicks, may miss fraud
- **High ratio (0.3-0.5):** Model sees more fraud, better at catching it

---

## 🧠 Model Settings (Sidebar)

These settings control the **neural network architecture**.

### Hidden Size (64, 128, 256)

**What it does:** Sets the "width" of the neural network layers.

**How it works:**
- Larger = more parameters = can learn more complex patterns
- Think of it as the model's "memory capacity"

**Visual analogy:**
```
Hidden Size 64:   ████████ (small brain)
Hidden Size 128:  ████████████████ (medium brain)
Hidden Size 256:  ████████████████████████████████ (large brain)
```

**When to use each:**
| Hidden Size | Best For |
|-------------|----------|
| 64 | Small datasets, fast inference |
| 128 | General use (recommended) |
| 256 | Large datasets, complex patterns |

---

### HGNN Layers (1, 2, 3)

**What it does:** Sets how many times information propagates through the hypergraph.

**How it works:**
- **1 layer:** Each node sees its direct neighbors
- **2 layers:** Each node sees neighbors-of-neighbors
- **3 layers:** Each node sees 3 hops away

**Visual example:**
```
1 Layer: User → sees connected IPs and Devices
2 Layers: User → sees IPs → sees OTHER users on same IP
3 Layers: User → sees IPs → sees users → sees THEIR devices
```

**Trade-off:**
- More layers = captures more relationships
- Too many layers = "over-smoothing" (all nodes look the same)

**Recommendation:** 2 layers works best for most fraud detection

---

### GRU Layers (1, 2, 3)

**What it does:** Sets the depth of temporal (time-based) processing.

**How it works:**
- GRU processes click sequences in order (like reading a sentence)
- More layers = understands more complex time patterns

**What each layer learns:**
```
Layer 1: Basic patterns (click → pause → click)
Layer 2: Complex patterns (burst → quiet period → burst)
Layer 3: Very complex patterns (daily rhythms, weekly cycles)
```

**Recommendation:** 2 layers for most use cases

---

### Attention Heads (2, 4, 8)

**What it does:** Number of "perspectives" the model uses to analyze relationships.

**How it works:**
- Each head looks at the data differently
- Like having multiple experts examine the same evidence
- Results are combined for final decision

**Analogy:**
```
2 heads:  👁️👁️ (looks at 2 patterns)
4 heads:  👁️👁️👁️👁️ (looks at 4 patterns)
8 heads:  👁️👁️👁️👁️👁️👁️👁️👁️ (looks at 8 patterns)
```

**What different heads might learn:**
- Head 1: IP sharing patterns
- Head 2: Device sharing patterns
- Head 3: Click timing patterns
- Head 4: Geographic patterns

---

## 📈 Training Settings

These appear when you click "Start Training" in the Training tab.

### Number of Epochs (5-50)

**What it does:** How many times the model sees all the training data.

**How it works:**
- 1 epoch = model sees every click once
- More epochs = more learning (up to a point)
- Too many epochs = overfitting (memorizes data, doesn't generalize)

**Visual learning curve:**
```
Epoch 1-5:   📈 Rapid improvement
Epoch 5-15:  📈 Steady improvement
Epoch 15-30: 📊 Diminishing returns
Epoch 30+:   📉 Possible overfitting
```

**Recommendation:** Start with 10-20 epochs

---

### Learning Rate (1e-4 to 1e-2)

**What it does:** How big of a step the model takes when learning.

**How it works:**
- **Small (1e-4):** Tiny steps, slow but stable learning
- **Medium (1e-3):** Balanced steps (recommended)
- **Large (1e-2):** Big steps, fast but may overshoot

**Visual analogy (finding the lowest point in a valley):**
```
1e-2 (large):  ⬇️⬆️⬇️⬆️ (jumping around, unstable)
1e-3 (medium): ⬇️↘️↓ (smooth descent)
1e-4 (small):  ↓↓↓↓↓↓↓ (very slow but precise)
```

---

## 🔬 XAI Settings (Explainability Tab)

### Adversarial Attack Settings

These control how the model is tested for robustness.

#### Epsilon (Perturbation Magnitude)

**What it does:** How strong the attacks are.

**How it works:**
- 0.1 = 10% perturbation to features
- Higher = stronger attacks = harder for model to resist

#### Attack Types

| Attack | What It Does | Real-World Equivalent |
|--------|--------------|----------------------|
| Feature Noise | Adds random noise to data | Corrupted/manipulated click data |
| Edge Perturbation | Changes hypergraph connections | VPN switching, device spoofing |
| Node Injection | Adds fake nodes | Creating fake accounts |
| Graph Poisoning | Adds fake connections | Bot networks |

---

## 🚀 How Settings Interact

### Example 1: Fast Demo

```
Users: 50, IPs: 10, Devices: 15, Clicks: 200
Hidden: 64, HGNN Layers: 1, GRU Layers: 1
→ Fast processing, basic visualization
```

### Example 2: Realistic Simulation

```
Users: 100, IPs: 20, Devices: 30, Clicks: 500
Hidden: 128, HGNN Layers: 2, GRU Layers: 2
→ Balanced performance and accuracy
```

### Example 3: Stress Test

```
Users: 200, IPs: 50, Devices: 50, Clicks: 1000
Hidden: 256, HGNN Layers: 3, GRU Layers: 2
→ Maximum complexity, slower but thorough
```

---

## 🎯 Quick Reference: What to Change

| Goal | Adjust These Settings |
|------|----------------------|
| **Faster processing** | ↓ Users, ↓ Clicks, ↓ Hidden Size, ↓ Layers |
| **Better accuracy** | ↑ Hidden Size, ↑ Attention Heads, ↑ Epochs |
| **Detect more fraud** | ↑ Fraud Ratio, ↑ HGNN Layers |
| **Smoother training** | ↓ Learning Rate, ↑ Dropout |
| **More relationships** | ↓ IPs (forces sharing), ↓ Devices |
| **Clearer visualization** | ↓ Users, ↓ Clicks (fewer nodes to display) |

---

## 🌍 Real-Life Example: Catching a Click Farm

Let's walk through how these settings would work in a real fraud detection scenario.

### The Scenario

**Company:** AdTech startup running mobile game ads  
**Problem:** Suspiciously high click-through rates from Southeast Asia  
**Budget loss:** $50,000/month in suspected fake clicks

### The Data (Real Numbers)

```
Daily clicks: ~100,000
Unique users: ~15,000
Unique IPs: ~2,000
Unique devices: ~8,000
Suspected fraud rate: ~25%
```

### Step 1: Data Analysis

The fraud team notices suspicious patterns:

| Metric | Normal | Suspicious |
|--------|--------|------------|
| Clicks per user | 2-5/day | 50-100/day |
| Users per IP | 1-3 | 20-50 |
| Users per device | 1-2 | 10-30 |
| Click timing | Random | Every 3 seconds |

**What this means in our settings:**
- Low IP count (2,000) vs high user count (15,000) = **high IP sharing**
- Low device count (8,000) vs high users = **device reuse**
- These patterns create dense hypergraph connections → easier to detect

### Step 2: Model Configuration

For this real-world scenario, we'd use:

```python
# Data characteristics
num_users = 15000      # All users in our data
num_ips = 2000         # Limited IPs (suspicious!)
num_devices = 8000     # Shared devices
fraud_ratio = 0.25     # 25% estimated fraud

# Model settings (tuned for this case)
hidden_size = 256      # Large - complex patterns
num_hgnn_layers = 3    # Deep - catch fraud rings
num_gru_layers = 2     # Temporal patterns matter
attention_heads = 8    # Many perspectives
```

### Step 3: What the Model Finds

**Hypergraph reveals the fraud ring:**

```
                    ┌─── User_A ───┐
                    │              │
Suspicious IP ──────┼─── User_B ───┼──── Shared Device
(20+ users!)        │              │     (10+ users!)
                    ├─── User_C ───┤
                    │              │
                    └─── User_D ───┘
                    
→ These 4 users are CONNECTED through shared infrastructure
→ Model assigns HIGH fraud probability to all of them
```

**Temporal pattern detected:**

```
Normal user:     [click]......[click]........[click]....
                    ↑ random spacing (human behavior)

Fraud user:      [click][click][click][click][click][click]
                    ↑ exactly 3 seconds apart (bot behavior)
                    
→ GRU + Temporal Attention catches this pattern
```

### Step 4: Results

After running the model:

| Prediction | Count | Actual Fraud | Accuracy |
|------------|-------|--------------|----------|
| Flagged as FRAUD | 28,000 | 25,000 | 89% |
| Flagged as GENUINE | 72,000 | 71,500 | 99% |

**Money saved:** Blocking fraudulent clicks saves ~$45,000/month

### Step 5: Explanation Output

The XAI module generates a report:

```
🔴 FRAUD CLUSTER DETECTED

Cluster ID: SEA-FARM-001
Users affected: 847 accounts
Confidence: 94.2%

KEY INDICATORS:
1. IP Sharing: 47 users on IP 103.28.xxx.xxx (normal: 2-3)
2. Device Reuse: 32 users on device "Samsung-A12-xxxx"
3. Click Velocity: 45 clicks/minute (normal: 0.5/minute)
4. Time Pattern: 3.0 ± 0.1 second intervals (bot signature)

RECOMMENDATION:
⛔ Block IP range 103.28.0.0/16
⛔ Blacklist device fingerprint
📋 Flag 847 accounts for review
💰 Estimated savings: $12,400/month from this cluster alone
```

---

## 🏢 Real-Life Scenario Configurations

### Scenario A: Small E-commerce Site

**Situation:** Local online store, 1,000 daily visitors, occasional fraud

```
Data Settings:
  Users: 50-100, IPs: 30, Devices: 40, Clicks: 200
  Fraud Ratio: 0.05 (5%)

Model Settings:
  Hidden: 64, HGNN Layers: 1, GRU Layers: 1
  
Why: Small scale, simple patterns, fast inference needed
```

### Scenario B: Medium Ad Network

**Situation:** Regional ad platform, 50,000 daily clicks, known fraud issues

```
Data Settings:
  Users: 100, IPs: 20, Devices: 30, Clicks: 500
  Fraud Ratio: 0.15 (15%)

Model Settings:
  Hidden: 128, HGNN Layers: 2, GRU Layers: 2
  
Why: Balanced complexity, good for catching organized fraud
```

### Scenario C: Large Gaming Platform

**Situation:** Global mobile game, 1M daily clicks, sophisticated bot attacks

```
Data Settings:
  Users: 200, IPs: 30, Devices: 40, Clicks: 1000
  Fraud Ratio: 0.30 (30%)

Model Settings:
  Hidden: 256, HGNN Layers: 3, GRU Layers: 2, Attention Heads: 8
  
Why: Complex fraud rings, need deep analysis, high stakes
```

### Scenario D: Financial Services (High Security)

**Situation:** Banking app, every click matters, zero tolerance for missed fraud

```
Data Settings:
  Users: 150, IPs: 40, Devices: 50, Clicks: 800
  Fraud Ratio: 0.10 (10%)

Model Settings:
  Hidden: 256, HGNN Layers: 3, GRU Layers: 3, Attention Heads: 8
  
Training:
  Epochs: 50, Learning Rate: 1e-4 (slow, careful training)
  
Why: Maximum accuracy required, false negatives very costly
```

---

## 💡 Tips

1. **Start with defaults** - They're optimized for demo purposes
2. **Change one thing at a time** - Makes it easier to see the effect
3. **Watch the metrics** - Dashboard shows real-time impact of settings
4. **Use "Generate New Data"** - Applies new data settings immediately
5. **Training resets the model** - Each training run starts fresh
