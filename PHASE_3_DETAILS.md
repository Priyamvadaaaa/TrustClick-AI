# Phase 3: Trustworthy Explainability (XAI) & Adversarial Robustness

## Overview

Phase 3 of the HGNN-TAF Click Fraud Detection System focuses on making the fraud detection model **interpretable** and **robust**. This phase implements:

1. **XAI (Explainable AI)** - GNNExplainer integration for understanding model decisions
2. **Adversarial Robustness** - Training against various attack types
3. **Human-Readable Reports** - Converting technical explanations to actionable insights

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     PHASE 3: XAI & ADVERSARIAL ROBUSTNESS               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                    EXPLAINABILITY LAYER                          │   │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │   │
│  │  │ HypergraphExpl. │  │  Feature Mask   │  │   Edge Mask     │  │   │
│  │  │   (GNNExplainer │  │  Learning       │  │   Learning      │  │   │
│  │  │    Adapted)     │  │                 │  │                 │  │   │
│  │  └────────┬────────┘  └────────┬────────┘  └────────┬────────┘  │   │
│  │           │                    │                    │            │   │
│  │           └────────────────────┼────────────────────┘            │   │
│  │                                ▼                                 │   │
│  │  ┌─────────────────────────────────────────────────────────────┐│   │
│  │  │           EXPLANATION AGGREGATION & INTERPRETATION          ││   │
│  │  │  • Node importance scores  • Edge contribution weights      ││   │
│  │  │  • Feature attribution     • Temporal pattern influence     ││   │
│  │  └─────────────────────────────────────────────────────────────┘│   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                    ADVERSARIAL TRAINING LAYER                    │   │
│  │                                                                  │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │   │
│  │  │ Graph        │  │ Feature      │  │ Edge         │           │   │
│  │  │ Poisoning    │  │ Noise        │  │ Perturbation │           │   │
│  │  └──────────────┘  └──────────────┘  └──────────────┘           │   │
│  │                                                                  │   │
│  │  ┌──────────────┐  ┌──────────────────────────────────────────┐ │   │
│  │  │ Node         │  │ Combined Adversarial Training Loop       │ │   │
│  │  │ Injection    │  │ Loss = L_clean + λ * L_adversarial       │ │   │
│  │  └──────────────┘  └──────────────────────────────────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                    REPORT GENERATION LAYER                       │   │
│  │                                                                  │   │
│  │  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐     │   │
│  │  │ Risk Templates │  │ Reason Builder │  │ Recommendation │     │   │
│  │  │ (20+ patterns) │  │                │  │ Engine         │     │   │
│  │  └────────────────┘  └────────────────┘  └────────────────┘     │   │
│  │                              ▼                                   │   │
│  │  ┌─────────────────────────────────────────────────────────────┐│   │
│  │  │              HUMAN-READABLE FRAUD REPORT                    ││   │
│  │  │  📋 Summary | 🎯 Risk Level | 📝 Reasons | 💡 Recommendations││   │
│  │  └─────────────────────────────────────────────────────────────┘│   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Explainability (XAI)

### 1.1 HypergraphExplainer

The `HypergraphExplainer` adapts GNNExplainer for hypergraph structures, learning three types of masks:

#### Mask Types

| Mask Type | Purpose | Learning Method |
|-----------|---------|-----------------|
| **Node Mask** | Identifies which nodes contribute most to prediction | Gradient-based optimization |
| **Edge Mask** | Shows which hyperedges are important | Sigmoid-activated learnable parameters |
| **Feature Mask** | Reveals which node features are most influential | Feature importance scores |

#### Mathematical Foundation

The explainer optimizes masks to maximize:

$$\mathcal{L}_{explain} = \mathbb{E}_{G_S \sim G}[\log P_\Phi(Y | G_S, X_S)]$$

Where:
- $G_S$ is the subgraph selected by masks
- $X_S$ is the masked features
- $P_\Phi$ is the model prediction

With regularization to encourage sparse explanations:

$$\mathcal{L}_{total} = \mathcal{L}_{explain} + \alpha \|M_{node}\|_1 + \beta \|M_{edge}\|_1$$

### 1.2 Usage Example

```python
from src.xai_explainer import HypergraphExplainer
from src.hgnn_model import HGNNTAFModel

# Initialize
model = HGNNTAFModel(config)
explainer = HypergraphExplainer(model, epochs=100, lr=0.01)

# Explain a prediction
explanation = explainer.explain_node(
    node_idx=suspicious_user_idx,
    node_features=node_features,
    H=incidence_matrix,
    temporal_sequences=click_sequences,
    top_k_nodes=5
)

# Access explanation components
print(f"Top contributing nodes: {explanation['top_nodes']}")
print(f"Important hyperedges: {explanation['important_edges']}")
print(f"Key features: {explanation['feature_importance']}")
```

---

## 2. Adversarial Robustness

### 2.1 Attack Types

Phase 3 implements four adversarial attack types to train robust models:

```
┌───────────────────────────────────────────────────────────────────┐
│                     ADVERSARIAL ATTACK TYPES                       │
├───────────────────────────────────────────────────────────────────┤
│                                                                    │
│  1. NODE INJECTION                2. EDGE PERTURBATION            │
│  ┌─────────────────┐              ┌─────────────────┐             │
│  │  ○──○──○        │              │  ○──○──○        │             │
│  │   \    \   ⊕    │              │   \    \        │             │
│  │    ○──○ (inject)│              │    ○ ╳ ○ (flip) │             │
│  │                 │              │                 │             │
│  └─────────────────┘              └─────────────────┘             │
│  Adds malicious nodes             Flips edge connections          │
│                                                                    │
│  3. FEATURE NOISE                 4. GRAPH POISONING              │
│  ┌─────────────────┐              ┌─────────────────┐             │
│  │  [0.5, 0.3, ...]│              │  Targeted label │             │
│  │       ↓         │              │  modifications  │             │
│  │  [0.7, 0.1, ...]│              │  + structure    │             │
│  │   + ε·noise     │              │  corruption     │             │
│  └─────────────────┘              └─────────────────┘             │
│  Gaussian noise to features       Combined attack strategy        │
│                                                                    │
└───────────────────────────────────────────────────────────────────┘
```

### 2.2 AdversarialConfig

```python
from src.xai_explainer import AdversarialConfig, AdversarialAttackType

config = AdversarialConfig(
    epsilon=0.1,           # Attack strength
    attack_ratio=0.1,      # Fraction of data to perturb
    attack_types=[         # Attack types to use
        AdversarialAttackType.FEATURE_NOISE,
        AdversarialAttackType.EDGE_PERTURBATION,
        AdversarialAttackType.GRAPH_POISONING
    ],
    lambda_adv=0.5         # Weight for adversarial loss
)
```

### 2.3 Training Loop

The adversarial training combines clean and perturbed data:

```python
from src.xai_explainer import AdversarialTrainer

trainer = AdversarialTrainer(model, config)
optimizer = torch.optim.Adam(model.parameters())

for epoch in range(epochs):
    # Standard training step
    clean_loss = train_step(clean_data)
    
    # Adversarial training step
    adv_loss = trainer.adversarial_training_step(
        node_features, H, temporal_sequences,
        node_indices, labels, optimizer
    )
    
    # Combined loss is handled internally
    total_loss = clean_loss + config.lambda_adv * adv_loss
```

### 2.4 Robustness Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Clean Accuracy** | Accuracy on original data | > 95% |
| **Adversarial Accuracy** | Accuracy under attack | > 85% |
| **Attack Success Rate** | How often attacks fool model | < 15% |
| **Robustness Gap** | Clean - Adversarial accuracy | < 10% |

---

## 3. Human-Readable Reports

### 3.1 FraudReasonGenerator

Converts technical explanations into actionable reports for analysts:

```python
from src.xai_explainer import FraudReasonGenerator

generator = FraudReasonGenerator(node_mapping)
report = generator.generate_report(explanation, node_idx=0)

# Report structure:
{
    'summary': 'High-confidence fraud detection...',
    'risk_level': 'HIGH',
    'probability': 0.89,
    'prediction': 'FRAUD',
    'reasons': [
        'User shows suspicious velocity patterns',
        'Multiple clicks from same IP cluster',
        'Device fingerprint matches known bot'
    ],
    'risk_factors': [
        {'factor': 'IP Clustering', 'severity': 'HIGH', 'score': 0.92},
        {'factor': 'Click Velocity', 'severity': 'MEDIUM', 'score': 0.78}
    ],
    'recommendations': [
        'Block immediately - high confidence fraud',
        'Add IP range to watchlist',
        'Flag associated user accounts'
    ],
    'contributing_entities': {
        'users': ['user:12345', 'user:67890'],
        'ips': ['ip:192.168.1.100'],
        'devices': ['device:abc123']
    }
}
```

### 3.2 Report Templates

The generator uses 20+ risk templates covering:

| Category | Templates |
|----------|-----------|
| **Velocity** | Rapid clicking, burst patterns |
| **Clustering** | IP clustering, device sharing |
| **Temporal** | Off-hours activity, timezone mismatches |
| **Behavioral** | Bot patterns, coordinate fraud |
| **Network** | VPN usage, proxy detection |

### 3.3 Text Format Output

```
═══════════════════════════════════════════════════════════════
                    FRAUD DETECTION REPORT
═══════════════════════════════════════════════════════════════

🔴 VERDICT: FRAUD DETECTED
   Risk Level: HIGH
   Confidence: 89.2%

📝 REASONS FOR DETECTION:
   1. User shows suspicious velocity patterns
   2. Multiple clicks from same IP cluster  
   3. Device fingerprint matches known bot

🎯 KEY RISK FACTORS:
   • IP Clustering [HIGH] ████████░░ 92%
   • Click Velocity [MEDIUM] ███████░░░ 78%
   • Device Anomaly [LOW] ████░░░░░░ 45%

💡 RECOMMENDED ACTIONS:
   1. Block immediately - high confidence fraud
   2. Add IP range to watchlist
   3. Flag associated user accounts

═══════════════════════════════════════════════════════════════
```

---

## 4. Integrated Pipeline

### 4.1 ExplainableFraudDetector

The main class that combines all Phase 3 components:

```python
from src.xai_explainer import ExplainableFraudDetector

detector = ExplainableFraudDetector(
    model=model,
    node_mapping=node_mapping,
    device='cuda'
)

# Single detection with explanation
result = detector.detect(
    node_idx=suspicious_idx,
    node_features=features,
    H=incidence_matrix,
    temporal_sequences=sequences,
    explain=True,
    generate_report=True
)

# Access all results
print(f"Prediction: {result['prediction']}")
print(f"Probability: {result['probability']:.2%}")
print(f"Risk Level: {result['report']['risk_level']}")
for reason in result['report']['reasons']:
    print(f"  - {reason}")
```

### 4.2 Batch Processing

```python
# Batch detection for multiple users
results = detector.detect_batch(
    node_indices=[0, 1, 2, 3, 4],
    node_features=features,
    H=incidence_matrix,
    temporal_sequences=sequences
)

fraud_count = sum(1 for r in results if r['prediction'] == 'FRAUD')
print(f"Detected {fraud_count}/{len(results)} fraudulent clicks")
```

---

## 5. Implementation Details

### 5.1 File Structure

```
src/
├── xai_explainer.py          # Phase 3 main module
│   ├── HypergraphExplainer   # GNNExplainer adaptation
│   ├── AdversarialTrainer    # Robustness training
│   ├── AdversarialConfig     # Attack configuration
│   ├── AdversarialAttackType # Attack type enum
│   ├── FraudReasonGenerator  # Report generation
│   └── ExplainableFraudDetector  # Integrated pipeline
```

### 5.2 Key Classes

| Class | Lines | Purpose |
|-------|-------|---------|
| `HypergraphExplainer` | ~150 | GNNExplainer for hypergraphs |
| `AdversarialTrainer` | ~200 | Adversarial attack generation |
| `FraudReasonGenerator` | ~250 | Human-readable reports |
| `ExplainableFraudDetector` | ~150 | Integration layer |

### 5.3 Dependencies

```python
# Required
torch >= 1.9.0
numpy >= 1.21.0

# Optional
scipy >= 1.7.0  # For sparse operations
```

---

## 6. Testing

### 6.1 Test Categories

```bash
# Run all Phase 3 tests
pytest tests/test_xai_explainer.py -v

# Run specific test categories
pytest tests/test_xai_explainer.py::TestHypergraphExplainer -v
pytest tests/test_xai_explainer.py::TestAdversarialTrainer -v
pytest tests/test_xai_explainer.py::TestFraudReasonGenerator -v
pytest tests/test_xai_explainer.py::TestExplainableFraudDetector -v
```

### 6.2 Test Coverage

| Component | Tests | Coverage |
|-----------|-------|----------|
| HypergraphExplainer | 8 | Node/edge/feature masks |
| AdversarialTrainer | 7 | All attack types |
| FraudReasonGenerator | 6 | Report formats |
| ExplainableFraudDetector | 5 | Integration tests |
| **Total** | **26** | **~95%** |

---

## 7. Performance Considerations

### 7.1 Explanation Time

| Data Size | Explanation Time | Memory |
|-----------|-----------------|--------|
| 100 nodes | ~50ms | 100MB |
| 1,000 nodes | ~200ms | 500MB |
| 10,000 nodes | ~1.5s | 2GB |
| 100,000 nodes | ~15s | 10GB |

### 7.2 Optimization Tips

1. **Reduce explanation epochs** for faster (less precise) explanations
2. **Use `top_k_nodes`** to limit explanation scope
3. **Cache explanations** for frequently queried nodes
4. **Batch explanations** for multiple nodes

---

## 8. Integration with Phase 2

Phase 3 builds directly on Phase 2's HGNNTAFModel:

```python
# Load Phase 2 model
from src.hgnn_model import HGNNTAFModel, load_model

model = load_model('checkpoints/best_model.pt')

# Wrap with Phase 3 explainability
from src.xai_explainer import ExplainableFraudDetector

detector = ExplainableFraudDetector(model, node_mapping)

# Now have full explanation capabilities
result = detector.detect(node_idx, features, H, sequences, explain=True)
```

---

## 9. Task Completion Status

| Task ID | Description | Status |
|---------|-------------|--------|
| XAI_01 | GNNExplainer Integration | ✅ Complete |
| ROB_02 | Adversarial Training | ✅ Complete |
| XAI_03 | Human-Readable Reporting | ✅ Complete |

---

## 10. Next Steps (Phase 4)

Phase 3 connects to Phase 4 (Deployment) via:

1. **API Integration** - ExplainableFraudDetector exposed via REST API
2. **Report Storage** - Reports saved to database
3. **Real-time Explanations** - On-demand explanation generation
4. **Monitoring** - Adversarial attack detection in production

---

## References

1. Ying, R. et al. (2019). "GNNExplainer: Generating Explanations for Graph Neural Networks"
2. Goodfellow, I. et al. (2014). "Explaining and Harnessing Adversarial Examples"
3. Feng, Y. et al. (2019). "Hypergraph Neural Networks"
