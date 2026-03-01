"""
Test suite for Phase 3: XAI Explainability & Adversarial Robustness

Tests the xai_explainer.py module components:
- HypergraphExplainer
- AdversarialTrainer
- FraudReasonGenerator
- ExplainableFraudDetector
"""
import pytest
import torch
import torch.nn as nn
import numpy as np

# Import Phase 2 model
import sys
sys.path.insert(0, 'src')
from hgnn_model import HGNNTAFModel, create_demo_data

# Import Phase 3 components
from xai_explainer import (
    HypergraphExplainer,
    AdversarialTrainer,
    AdversarialConfig,
    AdversarialAttackType,
    FraudReasonGenerator,
    ExplainableFraudDetector
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def model_config():
    """Model configuration."""
    return {
        'node_feature_size': 64,
        'temporal_feature_size': 32,
        'hidden_size': 128,
        'num_hgnn_layers': 2,
        'num_gru_layers': 2,
        'attention_heads': 4,
        'dropout': 0.2,
        'num_classes': 2
    }


@pytest.fixture
def model(model_config):
    """Create HGNN-TAF model."""
    return HGNNTAFModel(model_config)


@pytest.fixture
def demo_data():
    """Create demo data."""
    return create_demo_data(num_users=50, num_ips=10, num_devices=15)


@pytest.fixture
def node_mapping():
    """Create node mapping."""
    return {f"user:{i}": i for i in range(50)}


# =============================================================================
# HypergraphExplainer Tests
# =============================================================================

class TestHypergraphExplainer:
    """Tests for the GNNExplainer-based hypergraph explainer."""
    
    def test_explainer_initialization(self, model):
        """Test explainer initializes correctly."""
        explainer = HypergraphExplainer(model)
        
        assert explainer.model is model
        assert explainer.epochs == 100
        assert explainer.lr == 0.01
    
    def test_explainer_custom_params(self, model):
        """Test explainer with custom parameters."""
        explainer = HypergraphExplainer(model, epochs=200, lr=0.001)
        
        assert explainer.epochs == 200
        assert explainer.lr == 0.001
    
    def test_explain_node_returns_masks(self, model, demo_data):
        """Test that explain_node returns proper masks."""
        explainer = HypergraphExplainer(model, epochs=5)
        
        explanation = explainer.explain_node(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences']
        )
        
        assert 'node_mask' in explanation
        assert 'edge_mask' in explanation
        assert 'feature_mask' in explanation
        assert 'prediction' in explanation
        assert 'probability' in explanation
    
    def test_node_mask_shape(self, model, demo_data):
        """Test node mask has correct shape."""
        explainer = HypergraphExplainer(model, epochs=5)
        
        explanation = explainer.explain_node(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences']
        )
        
        num_nodes = demo_data['node_features'].shape[0]
        assert explanation['node_mask'].shape[0] == num_nodes
    
    def test_edge_mask_shape(self, model, demo_data):
        """Test edge mask has correct shape."""
        explainer = HypergraphExplainer(model, epochs=5)
        
        explanation = explainer.explain_node(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences']
        )
        
        num_edges = demo_data['H'].shape[1]
        assert explanation['edge_mask'].shape[0] == num_edges
    
    def test_masks_are_probabilities(self, model, demo_data):
        """Test that masks are valid probabilities (0-1)."""
        explainer = HypergraphExplainer(model, epochs=5)
        
        explanation = explainer.explain_node(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences']
        )
        
        assert explanation['node_mask'].min() >= 0.0
        assert explanation['node_mask'].max() <= 1.0
        assert explanation['edge_mask'].min() >= 0.0
        assert explanation['edge_mask'].max() <= 1.0
    
    def test_prediction_is_valid(self, model, demo_data):
        """Test prediction is valid class."""
        explainer = HypergraphExplainer(model, epochs=5)
        
        explanation = explainer.explain_node(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences']
        )
        
        assert explanation['prediction'] in [0, 1]
        assert 0 <= explanation['probability'] <= 1
    
    def test_top_k_nodes(self, model, demo_data):
        """Test top_k filtering for nodes."""
        explainer = HypergraphExplainer(model, epochs=5)
        
        explanation = explainer.explain_node(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences'],
            top_k_nodes=5
        )
        
        # Check that only top_k nodes have non-zero mask
        non_zero = (explanation['node_mask'] > 0).sum()
        assert non_zero <= 5


# =============================================================================
# AdversarialTrainer Tests
# =============================================================================

class TestAdversarialTrainer:
    """Tests for adversarial training."""
    
    def test_trainer_initialization(self, model):
        """Test trainer initializes correctly."""
        config = AdversarialConfig()
        trainer = AdversarialTrainer(model, config)
        
        assert trainer.model is model
        assert trainer.config is config
    
    def test_default_config(self):
        """Test default adversarial config."""
        config = AdversarialConfig()
        
        assert config.epsilon == 0.1
        assert config.attack_ratio == 0.1
        assert len(config.attack_types) > 0
    
    def test_custom_config(self):
        """Test custom adversarial config."""
        config = AdversarialConfig(
            epsilon=0.2,
            attack_ratio=0.2,
            attack_types=[AdversarialAttackType.FEATURE_NOISE]
        )
        
        assert config.epsilon == 0.2
        assert config.attack_ratio == 0.2
        assert len(config.attack_types) == 1
    
    def test_feature_noise_attack(self, model, demo_data):
        """Test feature noise adversarial attack."""
        config = AdversarialConfig(attack_types=[AdversarialAttackType.FEATURE_NOISE])
        trainer = AdversarialTrainer(model, config)
        
        adv_batch = trainer.generate_adversarial_batch(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['labels']
        )
        
        assert 'node_features' in adv_batch
        assert 'attack_type' in adv_batch
        
        # Features should be different (noise added)
        original = demo_data['node_features']
        adversarial = adv_batch['node_features']
        assert not torch.allclose(original, adversarial)
    
    def test_edge_perturbation_attack(self, model, demo_data):
        """Test edge perturbation attack."""
        config = AdversarialConfig(attack_types=[AdversarialAttackType.EDGE_PERTURBATION])
        trainer = AdversarialTrainer(model, config)
        
        adv_batch = trainer.generate_adversarial_batch(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['labels']
        )
        
        assert 'H' in adv_batch
        # Incidence matrix should have some changes
    
    def test_graph_poisoning_attack(self, model, demo_data):
        """Test graph poisoning attack."""
        config = AdversarialConfig(attack_types=[AdversarialAttackType.GRAPH_POISONING])
        trainer = AdversarialTrainer(model, config)
        
        adv_batch = trainer.generate_adversarial_batch(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['labels']
        )
        
        assert 'H' in adv_batch
    
    def test_node_injection_attack(self, model, demo_data):
        """Test node injection attack."""
        config = AdversarialConfig(attack_types=[AdversarialAttackType.NODE_INJECTION])
        trainer = AdversarialTrainer(model, config)
        
        adv_batch = trainer.generate_adversarial_batch(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['labels']
        )
        
        # Node injection should add nodes
        original_nodes = demo_data['node_features'].shape[0]
        adversarial_nodes = adv_batch['node_features'].shape[0]
        
        assert adversarial_nodes >= original_nodes
    
    def test_adversarial_training_step(self, model, demo_data):
        """Test single adversarial training step."""
        config = AdversarialConfig()
        trainer = AdversarialTrainer(model, config)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        loss = trainer.adversarial_training_step(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['node_indices'],
            demo_data['labels'],
            optimizer
        )
        
        assert isinstance(loss, float)
        assert loss >= 0


# =============================================================================
# FraudReasonGenerator Tests
# =============================================================================

class TestFraudReasonGenerator:
    """Tests for human-readable fraud report generation."""
    
    def test_generator_initialization(self, node_mapping):
        """Test generator initializes correctly."""
        generator = FraudReasonGenerator(node_mapping)
        
        assert generator.node_mapping is node_mapping
        assert len(generator.risk_templates) > 0
    
    def test_generate_report_basic(self, node_mapping):
        """Test basic report generation."""
        generator = FraudReasonGenerator(node_mapping)
        
        explanation = {
            'prediction': 1,
            'probability': 0.85,
            'node_mask': np.array([0.9, 0.1, 0.3, 0.8, 0.2]),
            'edge_mask': np.array([0.7, 0.4, 0.9]),
            'feature_mask': np.array([0.5, 0.6, 0.3, 0.9])
        }
        
        report = generator.generate_report(explanation, node_idx=0)
        
        assert 'summary' in report
        assert 'risk_level' in report
        assert 'probability' in report
        assert 'reasons' in report
        assert 'recommendations' in report
    
    def test_high_risk_report(self, node_mapping):
        """Test report for high probability fraud."""
        generator = FraudReasonGenerator(node_mapping)
        
        explanation = {
            'prediction': 1,
            'probability': 0.95,
            'node_mask': np.array([0.9, 0.8, 0.7]),
            'edge_mask': np.array([0.9, 0.8]),
            'feature_mask': np.array([0.9, 0.8, 0.7, 0.9])
        }
        
        report = generator.generate_report(explanation, node_idx=0)
        
        assert report['risk_level'] in ['CRITICAL', 'HIGH']
        assert len(report['recommendations']) > 0
    
    def test_low_risk_report(self, node_mapping):
        """Test report for low probability (genuine)."""
        generator = FraudReasonGenerator(node_mapping)
        
        explanation = {
            'prediction': 0,
            'probability': 0.15,
            'node_mask': np.array([0.1, 0.2, 0.1]),
            'edge_mask': np.array([0.1, 0.2]),
            'feature_mask': np.array([0.1, 0.2, 0.3, 0.1])
        }
        
        report = generator.generate_report(explanation, node_idx=0)
        
        assert report['risk_level'] in ['MINIMAL', 'LOW']
    
    def test_report_has_reasons(self, node_mapping):
        """Test that report includes fraud reasons."""
        generator = FraudReasonGenerator(node_mapping)
        
        explanation = {
            'prediction': 1,
            'probability': 0.75,
            'node_mask': np.array([0.9, 0.1, 0.8]),
            'edge_mask': np.array([0.8, 0.3]),
            'feature_mask': np.array([0.7, 0.8, 0.2, 0.9])
        }
        
        report = generator.generate_report(explanation, node_idx=0)
        
        assert isinstance(report['reasons'], list)
        assert len(report['reasons']) > 0
    
    def test_report_format_text(self, node_mapping):
        """Test text format output."""
        generator = FraudReasonGenerator(node_mapping)
        
        explanation = {
            'prediction': 1,
            'probability': 0.8,
            'node_mask': np.array([0.9, 0.5, 0.3]),
            'edge_mask': np.array([0.7, 0.4]),
            'feature_mask': np.array([0.6, 0.7, 0.3, 0.8])
        }
        
        report = generator.generate_report(explanation, node_idx=0, output_format='text')
        
        assert isinstance(report, str)
        assert 'FRAUD' in report or 'Risk' in report


# =============================================================================
# ExplainableFraudDetector Tests
# =============================================================================

class TestExplainableFraudDetector:
    """Tests for the integrated explainable fraud detector."""
    
    def test_detector_initialization(self, model, node_mapping):
        """Test detector initializes correctly."""
        detector = ExplainableFraudDetector(model, node_mapping)
        
        assert detector.model is model
        assert detector.explainer is not None
        assert detector.report_generator is not None
    
    def test_detect_returns_prediction(self, model, node_mapping, demo_data):
        """Test detection returns prediction."""
        detector = ExplainableFraudDetector(model, node_mapping)
        
        result = detector.detect(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences']
        )
        
        assert 'prediction' in result
        assert result['prediction'] in ['GENUINE', 'FRAUD']
    
    def test_detect_returns_probability(self, model, node_mapping, demo_data):
        """Test detection returns probability."""
        detector = ExplainableFraudDetector(model, node_mapping)
        
        result = detector.detect(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences']
        )
        
        assert 'probability' in result
        assert 0 <= result['probability'] <= 1
    
    def test_detect_returns_explanation(self, model, node_mapping, demo_data):
        """Test detection returns explanation."""
        detector = ExplainableFraudDetector(model, node_mapping)
        
        result = detector.detect(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences'],
            explain=True
        )
        
        assert 'explanation' in result
    
    def test_detect_returns_report(self, model, node_mapping, demo_data):
        """Test detection returns human-readable report."""
        detector = ExplainableFraudDetector(model, node_mapping)
        
        result = detector.detect(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences'],
            explain=True,
            generate_report=True
        )
        
        assert 'report' in result
        assert 'risk_level' in result['report']
    
    def test_batch_detection(self, model, node_mapping, demo_data):
        """Test batch detection."""
        detector = ExplainableFraudDetector(model, node_mapping)
        
        node_indices = [0, 1, 2]
        results = detector.detect_batch(
            node_indices=node_indices,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences']
        )
        
        assert len(results) == len(node_indices)
        for result in results:
            assert 'prediction' in result


# =============================================================================
# Integration Tests
# =============================================================================

class TestPhase3Integration:
    """Integration tests for Phase 3 components."""
    
    def test_full_pipeline(self, model, node_mapping, demo_data):
        """Test the complete explanation pipeline."""
        # Initialize detector
        detector = ExplainableFraudDetector(model, node_mapping)
        
        # Run detection with full explanation
        result = detector.detect(
            node_idx=0,
            node_features=demo_data['node_features'],
            H=demo_data['H'],
            temporal_sequences=demo_data['temporal_sequences'],
            explain=True,
            generate_report=True
        )
        
        # Verify all components present
        assert 'prediction' in result
        assert 'probability' in result
        assert 'explanation' in result
        assert 'report' in result
        
        # Verify report quality
        report = result['report']
        assert 'risk_level' in report
        assert 'reasons' in report
        assert 'recommendations' in report
    
    def test_adversarial_robustness(self, model, demo_data):
        """Test model under adversarial attack."""
        config = AdversarialConfig(epsilon=0.05)
        trainer = AdversarialTrainer(model, config)
        
        # Get predictions on clean data
        model.eval()
        with torch.no_grad():
            clean_output = model(
                demo_data['node_features'],
                demo_data['H'],
                demo_data['temporal_sequences'],
                demo_data['node_indices']
            )
            clean_preds = clean_output['predictions']
        
        # Generate adversarial data
        adv_batch = trainer.generate_adversarial_batch(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['labels']
        )
        
        # Get predictions on adversarial data
        with torch.no_grad():
            adv_output = model(
                adv_batch['node_features'],
                adv_batch['H'],
                demo_data['temporal_sequences'],
                demo_data['node_indices']
            )
            adv_preds = adv_output['predictions']
        
        # Check that model still produces valid predictions
        assert adv_preds.shape == clean_preds.shape
        assert (adv_preds >= 0).all() and (adv_preds <= 1).all()
    
    def test_explanation_consistency(self, model, node_mapping, demo_data):
        """Test that explanations are consistent for same input."""
        detector = ExplainableFraudDetector(model, node_mapping)
        
        # Run multiple detections
        results = []
        for _ in range(3):
            result = detector.detect(
                node_idx=0,
                node_features=demo_data['node_features'],
                H=demo_data['H'],
                temporal_sequences=demo_data['temporal_sequences'],
                explain=True
            )
            results.append(result)
        
        # All predictions should match
        predictions = [r['prediction'] for r in results]
        assert all(p == predictions[0] for p in predictions)


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
