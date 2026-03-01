"""
Test suite for Phase 4: Deployment, Evaluation & Real-time Integration

Tests the api_server.py module components:
- PerformanceBenchmark
- AuditDatabase
- FraudDetectionAPI
"""
import pytest
import torch
import torch.nn as nn
import numpy as np
from datetime import datetime

# Import Phase 2 model
import sys
sys.path.insert(0, 'src')
from hgnn_model import HGNNTAFModel, create_demo_data

# Import Phase 4 components
from api_server import (
    PerformanceBenchmark,
    BenchmarkResult,
    AuditDatabase,
    DatabaseType,
    FraudDetectionAPI,
    FASTAPI_AVAILABLE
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


@pytest.fixture
def in_memory_db():
    """Create in-memory database."""
    return AuditDatabase(DatabaseType.SQLITE, ":memory:")


# =============================================================================
# PerformanceBenchmark Tests
# =============================================================================

class TestPerformanceBenchmark:
    """Tests for performance benchmarking."""
    
    def test_benchmark_initialization(self, model):
        """Test benchmark initializes correctly."""
        benchmark = PerformanceBenchmark(model)
        
        assert benchmark.model is model
        assert benchmark.device == 'cpu'
    
    def test_benchmark_with_device(self, model):
        """Test benchmark with custom device."""
        benchmark = PerformanceBenchmark(model, device='cpu')
        
        assert benchmark.device == 'cpu'
    
    def test_evaluate_returns_result(self, model, demo_data):
        """Test evaluation returns BenchmarkResult."""
        benchmark = PerformanceBenchmark(model)
        
        result = benchmark.evaluate(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['node_indices'],
            demo_data['labels'],
            num_runs=2
        )
        
        assert isinstance(result, BenchmarkResult)
    
    def test_result_has_metrics(self, model, demo_data):
        """Test result contains all required metrics."""
        benchmark = PerformanceBenchmark(model)
        
        result = benchmark.evaluate(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['node_indices'],
            demo_data['labels'],
            num_runs=2
        )
        
        # Classification metrics
        assert hasattr(result, 'accuracy')
        assert hasattr(result, 'precision')
        assert hasattr(result, 'recall')
        assert hasattr(result, 'f1_score')
        assert hasattr(result, 'auc_roc')
        assert hasattr(result, 'auc_pr')
        
        # Confusion matrix
        assert hasattr(result, 'true_positives')
        assert hasattr(result, 'true_negatives')
        assert hasattr(result, 'false_positives')
        assert hasattr(result, 'false_negatives')
        
        # Timing
        assert hasattr(result, 'avg_inference_time_ms')
        assert hasattr(result, 'p95_inference_time_ms')
        assert hasattr(result, 'p99_inference_time_ms')
    
    def test_metrics_in_valid_range(self, model, demo_data):
        """Test metrics are in valid range."""
        benchmark = PerformanceBenchmark(model)
        
        result = benchmark.evaluate(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['node_indices'],
            demo_data['labels'],
            num_runs=2
        )
        
        # All metrics should be 0-1
        assert 0 <= result.accuracy <= 1
        assert 0 <= result.precision <= 1
        assert 0 <= result.recall <= 1
        assert 0 <= result.f1_score <= 1
        assert 0 <= result.auc_roc <= 1
        assert 0 <= result.auc_pr <= 1
        
        # Timing should be positive
        assert result.avg_inference_time_ms >= 0
        assert result.p95_inference_time_ms >= 0
        assert result.p99_inference_time_ms >= 0
    
    def test_confusion_matrix_sums(self, model, demo_data):
        """Test confusion matrix values sum to total samples."""
        benchmark = PerformanceBenchmark(model)
        
        result = benchmark.evaluate(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['node_indices'],
            demo_data['labels'],
            num_runs=2
        )
        
        total = result.true_positives + result.true_negatives + \
                result.false_positives + result.false_negatives
        
        assert total == result.total_samples
    
    def test_generate_report(self, model, demo_data):
        """Test report generation."""
        benchmark = PerformanceBenchmark(model)
        
        result = benchmark.evaluate(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['node_indices'],
            demo_data['labels'],
            num_runs=2
        )
        
        report = benchmark.generate_report(result)
        
        assert isinstance(report, str)
        assert 'CLASSIFICATION METRICS' in report
        assert 'CONFUSION MATRIX' in report
        assert 'PERFORMANCE METRICS' in report


# =============================================================================
# AuditDatabase Tests
# =============================================================================

class TestAuditDatabase:
    """Tests for database integration."""
    
    def test_sqlite_initialization(self, in_memory_db):
        """Test SQLite database initializes correctly."""
        assert in_memory_db.db_type == DatabaseType.SQLITE
        assert in_memory_db._connection is not None
    
    def test_memory_fallback(self):
        """Test memory fallback when DB not available."""
        db = AuditDatabase(DatabaseType.MEMORY)
        
        assert db.db_type == DatabaseType.MEMORY
        assert db._memory_store == []
    
    def test_log_click(self, in_memory_db):
        """Test logging a click event."""
        click_data = {
            'user_id': 'test_user',
            'ip_address': '192.168.1.1',
            'device_id': 'device_123',
            'ad_id': 'ad_456',
            'timestamp': datetime.utcnow().isoformat()
        }
        
        click_id = in_memory_db.log_click(click_data)
        
        assert click_id is not None
        assert len(click_id) == 16  # SHA256 truncated to 16 chars
    
    def test_log_prediction(self, in_memory_db):
        """Test logging a prediction."""
        click_data = {
            'user_id': 'test_user',
            'ip_address': '192.168.1.1',
            'device_id': 'device_123',
            'ad_id': 'ad_456',
            'timestamp': datetime.utcnow().isoformat()
        }
        click_id = in_memory_db.log_click(click_data)
        
        prediction_data = {
            'prediction': 'FRAUD',
            'fraud_probability': 0.85,
            'confidence': 0.9,
            'risk_level': 'HIGH'
        }
        
        # Should not raise
        in_memory_db.log_prediction(click_id, prediction_data)
    
    def test_update_fraud_pattern(self, in_memory_db):
        """Test updating fraud pattern statistics."""
        # Log multiple fraud events
        in_memory_db.update_fraud_pattern('user_123', 'user', True)
        in_memory_db.update_fraud_pattern('user_123', 'user', False)
        in_memory_db.update_fraud_pattern('user_123', 'user', True)
        
        risk = in_memory_db.get_entity_risk('user_123', 'user')
        
        # 2 frauds out of 3 = 0.67
        assert 0.6 < risk < 0.7
    
    def test_get_entity_risk_unknown(self, in_memory_db):
        """Test getting risk for unknown entity."""
        risk = in_memory_db.get_entity_risk('unknown_id', 'user')
        
        assert risk == 0.0
    
    def test_get_fraud_statistics(self, in_memory_db):
        """Test getting overall fraud statistics."""
        # Log some predictions
        for i in range(10):
            click_data = {
                'user_id': f'user_{i}',
                'ip_address': f'192.168.1.{i}',
                'device_id': f'device_{i}',
                'ad_id': f'ad_{i}',
                'timestamp': datetime.utcnow().isoformat()
            }
            click_id = in_memory_db.log_click(click_data)
            
            in_memory_db.log_prediction(click_id, {
                'prediction': 'FRAUD' if i % 2 == 0 else 'GENUINE',
                'fraud_probability': 0.8 if i % 2 == 0 else 0.2,
                'confidence': 0.85,
                'risk_level': 'HIGH' if i % 2 == 0 else 'LOW'
            })
        
        stats = in_memory_db.get_fraud_statistics()
        
        assert stats['total_predictions'] == 10
        assert stats['fraud_count'] == 5
        assert stats['genuine_count'] == 5
        assert abs(stats['fraud_rate'] - 0.5) < 0.01
    
    def test_get_recent_predictions(self, in_memory_db):
        """Test getting recent predictions."""
        # Log some predictions
        for i in range(5):
            click_data = {
                'user_id': f'user_{i}',
                'ip_address': '192.168.1.1',
                'device_id': 'device_1',
                'ad_id': f'ad_{i}',
                'timestamp': datetime.utcnow().isoformat()
            }
            click_id = in_memory_db.log_click(click_data)
            in_memory_db.log_prediction(click_id, {
                'prediction': 'FRAUD',
                'fraud_probability': 0.8,
                'confidence': 0.85,
                'risk_level': 'HIGH'
            })
        
        recent = in_memory_db.get_recent_predictions(limit=3)
        
        assert len(recent) == 3


# =============================================================================
# FraudDetectionAPI Tests
# =============================================================================

class TestFraudDetectionAPI:
    """Tests for the FastAPI-based REST API."""
    
    def test_api_initialization(self, model, node_mapping, in_memory_db):
        """Test API initializes correctly."""
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        
        assert api.model is model
        assert api.node_mapping is node_mapping
        assert api.db is in_memory_db
        assert api.version == "1.0.0"
    
    def test_api_creates_app(self, model, node_mapping, in_memory_db):
        """Test API creates FastAPI app."""
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        
        if FASTAPI_AVAILABLE:
            assert api.app is not None
        else:
            assert api.app is None
    
    def test_risk_level_critical(self, model, node_mapping, in_memory_db):
        """Test critical risk level detection."""
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        
        level = api._get_risk_level(0.95)
        assert level == 'CRITICAL'
    
    def test_risk_level_high(self, model, node_mapping, in_memory_db):
        """Test high risk level detection."""
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        
        level = api._get_risk_level(0.75)
        assert level == 'HIGH'
    
    def test_risk_level_medium(self, model, node_mapping, in_memory_db):
        """Test medium risk level detection."""
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        
        level = api._get_risk_level(0.55)
        assert level == 'MEDIUM'
    
    def test_risk_level_low(self, model, node_mapping, in_memory_db):
        """Test low risk level detection."""
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        
        level = api._get_risk_level(0.35)
        assert level == 'LOW'
    
    def test_risk_level_minimal(self, model, node_mapping, in_memory_db):
        """Test minimal risk level detection."""
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        
        level = api._get_risk_level(0.15)
        assert level == 'MINIMAL'
    
    def test_run_prediction(self, model, node_mapping, in_memory_db):
        """Test internal prediction method."""
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        
        click_data = {
            'user_id': 'test_user',
            'ip_address': '192.168.1.1',
            'device_id': 'device_123',
            'ad_id': 'ad_456'
        }
        
        prediction, prob, risk_level = api._run_prediction(click_data)
        
        assert prediction in [0, 1]
        assert 0 <= prob <= 1
        assert risk_level in ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'MINIMAL']
    
    def test_run_prediction_with_explanation(self, model, node_mapping, in_memory_db):
        """Test prediction with explanation."""
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        
        click_data = {
            'user_id': 'test_user',
            'ip_address': '192.168.1.1',
            'device_id': 'device_123',
            'ad_id': 'ad_456'
        }
        
        result = api._run_prediction_with_explanation(click_data)
        
        assert 'prediction' in result
        assert 'fraud_probability' in result
        assert 'reasons' in result
        assert 'risk_factors' in result
        assert 'recommendations' in result


# =============================================================================
# Integration Tests
# =============================================================================

class TestPhase4Integration:
    """Integration tests for Phase 4 components."""
    
    def test_full_pipeline(self, model, node_mapping, demo_data):
        """Test complete Phase 4 pipeline."""
        # Initialize database
        db = AuditDatabase(DatabaseType.SQLITE, ":memory:")
        
        # Initialize API
        api = FraudDetectionAPI(model, node_mapping, db)
        
        # Log and process clicks
        for i in range(5):
            click_data = {
                'user_id': f'user_{i}',
                'ip_address': f'192.168.1.{i}',
                'device_id': f'device_{i}',
                'ad_id': f'ad_{i}',
                'timestamp': datetime.utcnow().isoformat()
            }
            
            click_id = db.log_click(click_data)
            prediction, prob, risk_level = api._run_prediction(click_data)
            
            db.log_prediction(click_id, {
                'prediction': 'FRAUD' if prediction == 1 else 'GENUINE',
                'fraud_probability': prob,
                'confidence': prob if prediction == 1 else 1 - prob,
                'risk_level': risk_level
            })
        
        # Verify statistics
        stats = db.get_fraud_statistics()
        assert stats['total_predictions'] == 5
    
    def test_benchmark_and_logging(self, model, node_mapping, demo_data):
        """Test benchmark with database logging."""
        # Run benchmark
        benchmark = PerformanceBenchmark(model)
        result = benchmark.evaluate(
            demo_data['node_features'],
            demo_data['H'],
            demo_data['temporal_sequences'],
            demo_data['node_indices'],
            demo_data['labels'],
            num_runs=2
        )
        
        # Log results to database
        db = AuditDatabase(DatabaseType.SQLITE, ":memory:")
        
        # Create cursor for custom table
        cursor = db._connection.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS benchmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                accuracy REAL,
                precision REAL,
                recall REAL,
                f1_score REAL,
                avg_inference_ms REAL,
                timestamp TEXT
            )
        ''')
        
        cursor.execute('''
            INSERT INTO benchmarks (accuracy, precision, recall, f1_score, avg_inference_ms, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            result.accuracy,
            result.precision,
            result.recall,
            result.f1_score,
            result.avg_inference_time_ms,
            datetime.utcnow().isoformat()
        ))
        db._connection.commit()
        
        # Verify saved
        cursor.execute('SELECT COUNT(*) FROM benchmarks')
        count = cursor.fetchone()[0]
        assert count == 1


# =============================================================================
# FastAPI Endpoint Tests (if FastAPI available)
# =============================================================================

@pytest.mark.skipif(not FASTAPI_AVAILABLE, reason="FastAPI not installed")
class TestFastAPIEndpoints:
    """Tests for FastAPI endpoints using TestClient."""
    
    def test_health_endpoint(self, model, node_mapping, in_memory_db):
        """Test health check endpoint."""
        from fastapi.testclient import TestClient
        
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        client = TestClient(api.app)
        
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'healthy'
        assert data['model_loaded'] is True
    
    def test_predict_endpoint(self, model, node_mapping, in_memory_db):
        """Test prediction endpoint."""
        from fastapi.testclient import TestClient
        
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        client = TestClient(api.app)
        
        click_data = {
            'user_id': 'test_user',
            'ip_address': '192.168.1.1',
            'device_id': 'device_123',
            'ad_id': 'ad_456',
            'timestamp': datetime.utcnow().isoformat()
        }
        
        response = client.post("/predict", json=click_data)
        
        assert response.status_code == 200
        data = response.json()
        assert 'click_id' in data
        assert 'prediction' in data
        assert data['prediction'] in ['GENUINE', 'FRAUD']
    
    def test_stats_endpoint(self, model, node_mapping, in_memory_db):
        """Test statistics endpoint."""
        from fastapi.testclient import TestClient
        
        api = FraudDetectionAPI(model, node_mapping, in_memory_db)
        client = TestClient(api.app)
        
        response = client.get("/stats")
        
        assert response.status_code == 200
        data = response.json()
        assert 'total_predictions' in data
        assert 'fraud_rate' in data


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
