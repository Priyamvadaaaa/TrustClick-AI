# Viva Questions & Answers

A comprehensive guide to potential viva questions for the HGNN-TAF Click Fraud Detection project, with detailed answers and real-life examples.

---

## Table of Contents

1. [Project Overview Questions](#1-project-overview-questions)
2. [Technical Concept Questions](#2-technical-concept-questions)
3. [Architecture Questions](#3-architecture-questions)
4. [Implementation Questions](#4-implementation-questions)
5. [Machine Learning Questions](#5-machine-learning-questions)
6. [Explainability (XAI) Questions](#6-explainability-xai-questions)
7. [Deployment Questions](#7-deployment-questions)
8. [Comparison & Analysis Questions](#8-comparison--analysis-questions)
9. [Challenging Questions](#9-challenging-questions)

---

## 1. Project Overview Questions

### Q1: What is your project about?

**Answer:**
Our project is a Click Fraud Detection System using Hypergraph Neural Networks with Temporal Attention Fusion (HGNN-TAF). It detects fraudulent clicks on online advertisements by analyzing both the relationships between entities (users, IPs, devices) and their behavior patterns over time.

**Real-Life Example:**
Imagine Google Ads running advertisements for a shoe company. A competitor hires a click farm in Bangladesh where 50 workers click on the shoe ads repeatedly to drain the advertising budget. Our system would detect this by noticing:
- 50 different "users" all coming from the same 3 IP addresses
- All using similar devices
- Clicking every 5 seconds (unnatural pattern)
- All clicks happening during Bangladesh working hours

The system flags these as FRAUD, saving the shoe company thousands of dollars.

---

### Q2: Why is click fraud detection important?

**Answer:**
Click fraud causes billions of dollars in losses annually. Advertisers pay per click, so fake clicks directly steal money. It also corrupts analytics, making business decisions based on false data.

**Real-Life Example:**
In 2023, Uber sued a mobile advertising network for $100 million, claiming that fraudulent clicks were eating their marketing budget. They were paying for "app installs" that never happened - bots were faking the clicks. A system like ours could have detected:
- Thousands of "installs" from the same device fingerprints
- Clicks happening faster than humanly possible
- Geographic impossibilities (user in NYC clicking, then in Tokyo 1 minute later)

---

### Q3: What makes your approach different from traditional methods?

**Answer:**
Traditional methods look at individual clicks in isolation. Our approach models the entire network of relationships using hypergraphs and combines it with temporal analysis.

| Traditional Methods | Our HGNN-TAF Approach |
|---------------------|----------------------|
| Single click analysis | Network-wide analysis |
| Rule-based thresholds | Learned patterns |
| Misses coordinated fraud | Catches fraud rings |
| Static rules | Adapts to new fraud patterns |

**Real-Life Example:**
A traditional system might flag a user clicking 100 times/hour. But sophisticated fraudsters click 10 times/hour each with 50 different accounts. Traditional systems see 50 normal users. Our hypergraph sees: "These 50 users all share 2 IPs and 3 devices" → FRAUD RING DETECTED.

---

## 2. Technical Concept Questions

### Q4: What is a hypergraph? How is it different from a regular graph?

**Answer:**
- **Regular Graph:** An edge connects exactly 2 nodes
- **Hypergraph:** A hyperedge can connect ANY number of nodes simultaneously

**Real-Life Example:**
Think of a WhatsApp group:
- Regular graph: You can only model "Person A knows Person B" (2 people per connection)
- Hypergraph: You can model "Persons A, B, C, D, and E are all in the 'College Friends' group" (5 people in one hyperedge)

In our fraud detection:
- Each click creates a hyperedge: {User_123, IP_456, Device_789}
- This captures that all three participated in ONE click event together
- If another click has {User_999, IP_456, Device_789}, we know Users 123 and 999 share infrastructure → suspicious!

---

### Q5: What is the incidence matrix H?

**Answer:**
The incidence matrix H represents the hypergraph structure. It's a matrix where:
- Rows = nodes (users, IPs, devices)
- Columns = hyperedges (click events)
- H[i,j] = 1 if node i participates in hyperedge j, else 0

**Real-Life Example:**
Consider 3 clicks:
- Click 1: User_A from IP_1 on Device_X
- Click 2: User_B from IP_1 on Device_Y
- Click 3: User_A from IP_2 on Device_X

```
                  Click1  Click2  Click3
User_A      [      1       0       1    ]
User_B      [      0       1       0    ]
IP_1        [      1       1       0    ]
IP_2        [      0       0       1    ]
Device_X    [      1       0       1    ]
Device_Y    [      0       1       0    ]
```

Looking at IP_1's row: it participated in Click1 and Click2. This connects User_A and User_B through shared IP - a potential fraud indicator!

---

### Q6: What is a GRU and why did you use it instead of LSTM?

**Answer:**
GRU (Gated Recurrent Unit) is a type of recurrent neural network that processes sequential data. We chose GRU over LSTM because:
- GRU has fewer parameters (faster training)
- Similar performance for our sequence lengths
- Easier to train (fewer vanishing gradient issues)

**Real-Life Example:**
Imagine analyzing a user's click history like reading a sentence:

```
Click sequence: [morning click] → [afternoon click] → [evening click] → [night click]
```

The GRU reads this sequence and remembers:
- "This user clicks once every 6 hours" → NORMAL pattern

vs.

```
Click sequence: [click][click][click][click][click][click] (all within 1 minute)
```

GRU remembers: "6 clicks in 60 seconds" → SUSPICIOUS pattern

The GRU's "gates" decide what to remember (high velocity) and what to forget (irrelevant details).

---

### Q7: Explain the attention mechanism in your model.

**Answer:**
We use two types of attention:

1. **Graph Attention:** Weighs which nodes are most important
2. **Temporal Attention:** Weighs which time steps are most suspicious

Attention = "Pay more attention to important things, less to unimportant things"

**Real-Life Example:**

**Graph Attention in action:**
```
Normal IP (1 user):     Attention weight = 0.1 (low importance)
Suspicious IP (50 users): Attention weight = 0.9 (high importance!)
```
The model learns: "An IP with many users is more informative for fraud detection"

**Temporal Attention in action:**
```
9:00 AM: 1 click     → Attention = 0.05
9:01 AM: 1 click     → Attention = 0.05
9:02 AM: 47 clicks!  → Attention = 0.90 ← "This minute is suspicious!"
9:03 AM: 1 click     → Attention = 0.05
```
The model focuses on the burst at 9:02 AM.

---

### Q8: What is the hypergraph convolution operation?

**Answer:**
Hypergraph convolution propagates information through the hypergraph structure:
1. Node features are aggregated to hyperedges
2. Hyperedge features are aggregated back to nodes
3. Each node receives information from all nodes it's connected to via shared hyperedges

Formula: X' = D_v^(-1/2) @ H @ D_e^(-1) @ H^T @ D_v^(-1/2) @ X @ Θ

**Real-Life Example:**
Imagine a potluck dinner (hyperedge) with 5 friends:
1. Each friend brings information to the party (node → hyperedge)
2. At the party, everyone shares and learns from each other
3. Each friend goes home with combined knowledge (hyperedge → node)

In fraud detection:
1. User_A, IP_1, Device_X all contributed to Click_1
2. The click event "knows" about all three entities
3. After convolution, User_A now has information about IP_1 and Device_X
4. If IP_1 is suspicious, User_A becomes more suspicious too!

---

## 3. Architecture Questions

### Q9: Explain the dual-stream architecture.

**Answer:**
Our model has two parallel processing streams:

1. **Spatial Stream (HGNN):** Analyzes WHO is connected to WHOM
2. **Temporal Stream (GRU):** Analyzes HOW entities behave over time

These streams are then fused for final classification.

**Real-Life Example:**
Think of investigating a crime:

**Spatial Stream (Detective 1 - Relationships):**
- "Suspect A knows Suspect B"
- "Both use the same car"
- "Both frequent the same location"
- Conclusion: "They're connected - possibly a gang"

**Temporal Stream (Detective 2 - Behavior):**
- "Suspect A was at the bank at 2:00 PM"
- "Suspect A ran away at 2:05 PM"
- "Suspect A had a bag he didn't have before"
- Conclusion: "Suspicious timeline - possibly a robbery"

**Fusion (Chief Detective):**
- Combines both investigations
- "Connected suspects + suspicious timeline = GUILTY"

---

### Q10: Why do you combine spatial and temporal features?

**Answer:**
Neither feature alone is sufficient:
- Spatial only: Knows connections but not behavior
- Temporal only: Knows behavior but not who's connected

Combined: Complete picture of fraud patterns

**Real-Life Example:**

**Scenario 1 - Spatial only fails:**
- User_A and User_B share an IP
- Spatial says: "Suspicious connection!"
- Reality: They're coworkers in the same office → FALSE ALARM

**Scenario 2 - Temporal only fails:**
- User_C clicks 50 times in 1 hour
- Temporal says: "Suspicious velocity!"
- Reality: User was comparing products before buying → FALSE ALARM

**Combined approach succeeds:**
- User_D and 30 others share one IP (spatial: suspicious)
- All 30 click exactly every 5 seconds (temporal: suspicious)
- Combined: "30 connected users with bot-like behavior" → TRUE FRAUD

---

### Q11: What is feature fusion and how does it work?

**Answer:**
Feature fusion combines the spatial and temporal embeddings:
1. Spatial embedding (from HGNN): [128 features about relationships]
2. Temporal embedding (from GRU): [128 features about behavior]
3. Concatenate: [256 combined features]
4. Pass through FC layers for classification

**Real-Life Example:**
Like a job interview evaluation:

```
Technical Skills (Spatial): [coding: 8/10, system design: 7/10]
Soft Skills (Temporal): [communication: 9/10, teamwork: 8/10]

Concatenated: [8, 7, 9, 8]

Final Decision Layer: 
  → Weighted combination
  → Output: [HIRE: 85%, REJECT: 15%]
```

In our model:
```
Spatial Features: [user_connectivity: 0.9, ip_suspicion: 0.8, ...]
Temporal Features: [click_velocity: 0.95, pattern_regularity: 0.85, ...]

Concatenated → FC Layers → [FRAUD: 92%, GENUINE: 8%]
```

---

## 4. Implementation Questions

### Q12: What frameworks and libraries did you use?

**Answer:**
| Library | Purpose |
|---------|---------|
| PyTorch | Deep learning model implementation |
| NumPy/Pandas | Data manipulation |
| SciPy | Sparse matrix operations for hypergraph |
| Streamlit | Web interface |
| FastAPI | REST API server |
| Plotly | Interactive visualizations |
| NetworkX | Graph operations |

**Real-Life Example:**
Like building a car:
- PyTorch = Engine (powers everything)
- NumPy/Pandas = Fuel system (processes data)
- Streamlit = Dashboard (user interface)
- FastAPI = Ignition (starts the service)
- Plotly = Speedometer (shows metrics)

---

### Q13: How do you handle sparse data in the hypergraph?

**Answer:**
We use scipy.sparse matrices because:
- Real hypergraphs are very sparse (most nodes don't share hyperedges)
- Sparse matrices only store non-zero values
- Memory efficient: O(nnz) instead of O(n × m)

**Real-Life Example:**
Imagine a seating chart for 1000 people at 100 tables:
- Dense matrix: 1000 × 100 = 100,000 entries (mostly zeros)
- Sparse matrix: Only store "Person 5 at Table 3", "Person 8 at Table 3", etc.

If average table has 10 people: 
- Dense: 100,000 values stored
- Sparse: 1,000 values stored (100x less memory!)

In our system with 10,000 users and 50,000 clicks:
- Dense H: 500,000,000 entries
- Sparse H: ~150,000 entries (each click connects ~3 nodes)

---

### Q14: How does the API handle real-time predictions?

**Answer:**
The FastAPI server:
1. Receives click event as JSON
2. Converts to tensor format
3. Looks up node embeddings from cache
4. Runs inference through model
5. Returns prediction in <20ms

**Real-Life Example:**
Like a fast-food drive-through:

```
Customer arrives (API Request):
{
  "user_id": "john123",
  "ip_address": "192.168.1.1",
  "device_id": "iPhone-ABC",
  "timestamp": "2024-01-15T10:30:00Z"
}

Kitchen (Model):
1. Look up ingredients (node embeddings)
2. Cook (forward pass)
3. Plate (format response)

Customer receives (API Response):
{
  "prediction": "GENUINE",
  "fraud_probability": 0.12,
  "processing_time_ms": 15
}
```

---

## 5. Machine Learning Questions

### Q15: How do you handle class imbalance (fraud is rare)?

**Answer:**
Fraud is typically 5-15% of clicks. We handle this by:
1. **Weighted Loss:** Higher penalty for missing fraud
2. **Oversampling:** Generate more fraud examples during training
3. **Threshold Tuning:** Adjust classification threshold based on business needs

**Real-Life Example:**
Imagine a metal detector at an airport:
- 99.9% of people are innocent (class imbalance)
- Missing a weapon is catastrophic (high cost of false negative)

Solution: Make detector very sensitive
- May have more false alarms (bag with keys)
- But never misses actual weapons

Similarly, we tune our model:
```
Default threshold: 0.5 → If fraud_prob > 0.5, flag as fraud
Tuned threshold: 0.3 → If fraud_prob > 0.3, flag as fraud

Result: Catches more fraud, but more manual reviews needed
```

---

### Q16: What loss function do you use and why?

**Answer:**
We use Cross-Entropy Loss with optional class weights:

```
Loss = -Σ [w_c × y_c × log(p_c)]
```

Where:
- w_c = weight for class c (higher for fraud)
- y_c = true label
- p_c = predicted probability

**Real-Life Example:**
Grading a medical diagnosis AI:

| Mistake Type | Consequence | Weight |
|--------------|-------------|--------|
| Healthy person flagged as sick | Unnecessary tests | 1x penalty |
| Sick person flagged as healthy | Disease spreads | 10x penalty |

Similarly for fraud:
| Mistake Type | Consequence | Weight |
|--------------|-------------|--------|
| Genuine click flagged as fraud | Lose one ad impression | 1x |
| Fraud click marked as genuine | Advertiser loses money | 5x |

---

### Q17: How do you evaluate model performance?

**Answer:**
We use multiple metrics:

| Metric | Formula | What It Measures |
|--------|---------|------------------|
| Accuracy | (TP+TN)/(Total) | Overall correctness |
| Precision | TP/(TP+FP) | "Of flagged fraud, how many were real?" |
| Recall | TP/(TP+FN) | "Of all fraud, how many did we catch?" |
| F1 Score | 2×(P×R)/(P+R) | Balance of precision and recall |
| AUC-ROC | Area under ROC curve | Ranking quality |

**Real-Life Example:**
Imagine a spam filter for email:

```
Total emails: 1000
  - Actual spam: 100
  - Actual legitimate: 900

Filter results:
  - Flagged as spam: 120
    - Correctly flagged (TP): 90
    - Wrongly flagged (FP): 30 (legitimate emails in spam folder!)
  - Not flagged: 880
    - Correctly not flagged (TN): 870
    - Wrongly not flagged (FN): 10 (spam in inbox!)

Metrics:
  Accuracy = (90+870)/1000 = 96%
  Precision = 90/120 = 75% (25% of "spam" folder is legitimate)
  Recall = 90/100 = 90% (caught 90% of spam)
  F1 = 2×(0.75×0.90)/(0.75+0.90) = 82%
```

---

### Q18: How do you prevent overfitting?

**Answer:**
Multiple strategies:
1. **Dropout (0.2):** Randomly disable 20% of neurons during training
2. **Layer Normalization:** Stabilize training
3. **Early Stopping:** Stop when validation loss increases
4. **Regularization:** Weight decay in optimizer

**Real-Life Example:**
Like training for a math exam:
- **Overfitting:** Memorizing all practice problems exactly
  - Fails on new problems with different numbers
- **Good generalization:** Understanding the concepts
  - Can solve any problem of that type

Dropout is like:
- During study, randomly cover some notes
- Forces you to understand concepts, not just memorize positions

---

## 6. Explainability (XAI) Questions

### Q19: Why is explainability important in fraud detection?

**Answer:**
1. **Regulatory Compliance:** GDPR requires explanation of automated decisions
2. **Human Review:** Analysts need to verify high-value flagged transactions
3. **Trust:** Businesses need to trust the system before blocking clicks
4. **Debugging:** Understanding why model fails helps improve it

**Real-Life Example:**
A bank's fraud detection flags a $50,000 transaction:

**Without Explainability:**
- System says: "FRAUD"
- Analyst: "Why?"
- System: "..."
- Analyst: Approves anyway (doesn't trust black box)
- Result: If actually fraud → $50,000 lost

**With Explainability:**
- System says: "FRAUD"
- Reasons:
  1. Transaction from new device (never used before)
  2. Location: Lagos, Nigeria (user lives in Boston)
  3. Time: 3 AM local time (unusual for this user)
  4. Amount: 10x average transaction
- Analyst: Calls customer to verify
- Result: Confirmed fraud, money saved

---

### Q20: How does GNNExplainer work in your system?

**Answer:**
GNNExplainer finds which nodes and edges were most important for the prediction:
1. Creates a "mask" over the graph
2. Optimizes mask to find minimal subgraph that gives same prediction
3. High mask values = important nodes/edges

**Real-Life Example:**
Like highlighting the important parts of an essay:

Original graph (all connections):
```
User_A ── IP_1 ── User_B
   │        │        │
Device_X ──┴── Device_Y
```

After GNNExplainer:
```
User_A ═══ IP_1 ═══ User_B   (IMPORTANT - shared IP!)
   │        
Device_X                      (less important)
```

Explanation: "User_A flagged because they share IP_1 with known fraudster User_B"

---

### Q21: What adversarial attacks did you implement?

**Answer:**
Four types of attacks to test robustness:

| Attack | What It Does | Simulates |
|--------|--------------|-----------|
| Feature Noise | Adds random noise to features | Data corruption |
| Edge Perturbation | Adds/removes connections | VPN switching |
| Node Injection | Adds fake nodes | Sybil attacks |
| Graph Poisoning | Corrupts training data | Sophisticated attackers |

**Real-Life Example:**

**Edge Perturbation Attack:**
Fraudster uses VPN to get new IP every click:
```
Before: User_A → IP_1 → [50 fraudulent connections]
After VPN: User_A → IP_NEW → [appears clean]
```
Our model trains with perturbation, so it's robust to this trick.

**Node Injection Attack:**
Fraudster creates 100 fake "normal" accounts:
```
Fake_User_1: clicks 2x/day (normal)
Fake_User_2: clicks 1x/day (normal)
...
Real_Fraud_Account: clicks through these fakes
```
Our model learns to detect this pattern during adversarial training.

---

## 7. Deployment Questions

### Q22: How would you deploy this in production?

**Answer:**
Recommended architecture:
1. **Load Balancer:** Distribute requests across servers
2. **API Servers:** Multiple FastAPI instances
3. **Model Server:** Dedicated GPU server for inference
4. **Cache:** Redis for frequently accessed embeddings
5. **Database:** MongoDB for audit logs
6. **Monitoring:** Prometheus + Grafana for metrics

**Real-Life Example:**
Like a fast-food chain:
```
Customer Orders (Clicks) → Order Screens (Load Balancer)
                              ↓
                        Multiple Cashiers (API Servers)
                              ↓
                        Kitchen (Model Server with GPU)
                              ↓
                        Food Ready (Prediction Response)
                              ↓
                        Receipt Printed (Logged to Database)
```

---

### Q23: What is the inference latency of your system?

**Answer:**
- **Target:** <20ms per prediction
- **Achieved:** ~15ms average on CPU, ~5ms on GPU
- **Bottlenecks:** Model forward pass, database logging

**Real-Life Example:**
Like a traffic light system:
- Cars (clicks) arrive continuously
- System must decide ALLOW/BLOCK instantly
- 15ms latency = imperceptible to humans
- But at 100,000 clicks/second:
  - 15ms × 100,000 = 1,500 seconds of processing
  - Need parallelization to handle load

Solution: Multiple API servers running in parallel, each handling subset of requests.

---

### Q24: How do you handle model updates without downtime?

**Answer:**
Blue-Green Deployment:
1. Current model runs on "Blue" servers
2. Train new model, deploy to "Green" servers
3. Test Green thoroughly
4. Switch traffic from Blue to Green
5. Keep Blue as fallback

**Real-Life Example:**
Like updating a restaurant menu:
1. Old menu (Blue) still in use
2. Print new menus (Green) and train staff
3. Test with a few tables
4. Roll out to all tables
5. Keep old menus in storage just in case

---

## 8. Comparison & Analysis Questions

### Q25: How does your approach compare to random forest or XGBoost?

**Answer:**
| Aspect | Random Forest/XGBoost | HGNN-TAF |
|--------|----------------------|----------|
| Input | Tabular features | Graph structure + sequences |
| Relationships | Cannot model | Explicitly models via hypergraph |
| Temporal patterns | Requires feature engineering | Learns automatically |
| Scalability | Excellent | Good (needs optimization) |
| Interpretability | Feature importance | GNNExplainer |

**Real-Life Example:**
Finding fraud at a party:

**XGBoost approach:**
- Look at each person's features individually
- "This person has suspicious shoes"
- Misses: 10 people with same shoes = probably coordinated

**HGNN-TAF approach:**
- Look at relationships
- "These 10 people all came in the same car, wearing same shoes, arrived at same time"
- Catches the coordinated group

---

### Q26: What are the limitations of your approach?

**Answer:**
1. **Cold Start:** New users have no history
2. **Computational Cost:** GNN operations are expensive
3. **Dynamic Graphs:** Updating hypergraph in real-time is challenging
4. **Label Quality:** Relies on accurate fraud labels for training

**Real-Life Example:**

**Cold Start Problem:**
```
New user "John_New" makes first click ever
- No temporal history (GRU has nothing to analyze)
- No connections yet (Hypergraph has no edges)
- Model can only use basic features

Solution: Use rule-based system for first N clicks, then switch to HGNN-TAF
```

---

### Q27: Why hypergraph instead of regular graph neural network?

**Answer:**
Regular GNN limitation: Edges connect only 2 nodes
Hypergraph advantage: Hyperedges connect N nodes simultaneously

**Real-Life Example:**
Modeling a research paper's authors:

**Regular Graph:**
```
Paper with authors A, B, C requires:
A — B (edge 1)
B — C (edge 2)  
A — C (edge 3)
Total: 3 edges
```
Problem: Can't distinguish "A,B,C wrote together" from "A-B wrote one paper, B-C wrote another"

**Hypergraph:**
```
One hyperedge: {A, B, C} 
```
Clearly shows: "All three collaborated on the same work"

In fraud detection:
- Click event = {User, IP, Device} all participated together
- This is a single hyperedge, preserving the context

---

## 9. Challenging Questions

### Q28: How would you handle a sophisticated attacker who knows your system?

**Answer:**
Defense in depth:
1. **Adversarial Training:** Model is robust to known attacks
2. **Ensemble Methods:** Multiple models with different architectures
3. **Human-in-the-Loop:** High-value decisions get human review
4. **Continuous Learning:** Regularly retrain on new fraud patterns

**Real-Life Example:**
Bank vault security:
1. Steel door (one defense → can be cracked)
2. Steel door + alarm + guard + time lock + camera (multiple layers)

Similarly:
```
Layer 1: HGNN-TAF model (ML detection)
Layer 2: Rule-based system (velocity checks)
Layer 3: Behavioral biometrics (mouse movement analysis)
Layer 4: Human analyst (manual review)

Attacker must beat ALL layers to succeed
```

---

### Q29: What would you improve given more time?

**Answer:**
1. **Real-time Graph Updates:** Dynamic hypergraph that updates with each click
2. **Federated Learning:** Train across multiple ad networks without sharing data
3. **Reinforcement Learning:** Model that adapts to attacker's changing strategies
4. **Better Cold Start:** Generative model for new user embeddings

**Real-Life Example:**
Current system is like a photograph - captures one moment.
Improved system would be like a video - continuously updating.

```
Current: Train on January data → Use in February → Retrain in March
Improved: Continuously learn from each new click in real-time
```

---

### Q30: Can fraudsters evade your system? How?

**Answer:**
Yes, potential evasion strategies:
1. **Slow and Low:** Click slowly across many accounts (hard to distinguish from normal)
2. **Mimicry:** Copy genuine user behavior patterns
3. **Noise Injection:** Add random legitimate clicks to pollute data

**Real-Life Example:**
**Sophisticated Click Farm Strategy:**
```
Old method (easy to detect):
- 50 workers, 3 computers, clicking all day
- Very obvious pattern

New method (harder to detect):
- 500 workers
- Each has their own phone
- Click only 5 times per day
- Different times each day
- Mix in legitimate browsing
```

**Our Defense:**
- Even distributed fraud creates subtle statistical anomalies
- 500 users all installing same app within a week → suspicious
- Our model learns these second-order patterns through the hypergraph

---

### Q31: How do you ensure the model doesn't discriminate against legitimate users?

**Answer:**
1. **Fairness Metrics:** Monitor prediction rates across user segments
2. **Threshold Tuning:** Balance false positives across groups
3. **Human Review:** Flag borderline cases for manual review
4. **Appeal Process:** Users can dispute fraud flags

**Real-Life Example:**
Concern: Users on shared networks (libraries, universities) might be unfairly flagged.

```
University WiFi:
- 10,000 students on same IP range
- Looks like "IP sharing" → false positive risk

Solution:
1. Whitelist known institutional IP ranges
2. Weight IP sharing less for these ranges
3. Require multiple signals before flagging
   - Shared IP alone: Not fraud
   - Shared IP + Shared device + Bot-like timing: Fraud
```

---

### Q32: What happens if your training data is poisoned?

**Answer:**
Data poisoning = Attacker deliberately mislabels data to corrupt the model.

**Detection:**
1. Cross-validation: Poisoned samples often hurt validation accuracy
2. Anomaly detection: Poisoned labels often contradict feature patterns
3. Multiple labelers: Require consensus before accepting labels

**Real-Life Example:**
Attacker strategy:
- Create 1000 bot accounts
- Click genuinely for 3 months (get labeled as "genuine")
- Attacker now has 1000 "genuine" bot accounts in training data
- Model learns bot patterns = genuine → fails to detect real bots

Defense:
- Retrospective relabeling: Re-evaluate old labels periodically
- Look for "label flip" patterns: sudden behavior changes
- Anomaly detection: These bots still cluster together in hypergraph

---

### Q33: How would you explain a false positive to an angry advertiser?

**Answer:**
Provide transparent, actionable explanation:
1. Show exactly why the click was flagged
2. Acknowledge the error
3. Explain improvement measures
4. Offer compensation if applicable

**Real-Life Example:**
```
Advertiser: "You blocked 500 of my legitimate clicks!"

Response:
"Thank you for bringing this to our attention.

After investigation, we found these 500 clicks were flagged because:
1. They originated from a corporate VPN (IP sharing trigger)
2. Users clicked rapidly during a flash sale (velocity trigger)

These were legitimate sale-related behaviors that resembled fraud patterns.

Actions taken:
1. We've whitelisted your corporate IP ranges
2. We've added "flash sale" as a context signal
3. 500 clicks have been credited to your account

We apologize for the inconvenience and have improved our model to 
better handle promotional events."
```

---

## 💡 Quick Tips for Viva

1. **Start with the real-world problem** - Always explain WHY before HOW
2. **Use analogies** - Complex concepts become simple with good examples
3. **Acknowledge limitations** - Shows mature understanding
4. **Know the numbers** - Latency, accuracy, scale expectations
5. **Be ready for "what if"** - Examiners love edge cases
6. **Draw diagrams** - Visual explanations are powerful
7. **Stay calm** - If you don't know, say "I would investigate by..."

---

## 📚 Key Terms to Remember

| Term | One-Line Definition |
|------|---------------------|
| Hypergraph | Graph where one edge connects multiple nodes |
| Incidence Matrix | Matrix showing which nodes belong to which hyperedges |
| GRU | Neural network for sequential data (like RNN but simpler) |
| Attention | Mechanism to focus on important parts of data |
| Feature Fusion | Combining multiple feature types into one representation |
| GNNExplainer | Tool to explain why a GNN made a prediction |
| Adversarial Training | Training with attacks to improve robustness |
| F1 Score | Harmonic mean of precision and recall |
| Cold Start | Problem when new entities have no history |
| Data Poisoning | Attack that corrupts training data |
