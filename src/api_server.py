"""
HGNN-TAF Phase 4: Deployment, Evaluation & Real-time Integration

This module implements:
- FastAPI REST endpoint for real-time inference
- Performance benchmarking utilities
- Database integration for audit logs
"""
from __future__ import annotations

import os
import json
import time
import hashlib
from datetime import datetime
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
from enum import Enum
import asyncio

import numpy as np
import torch
import torch.nn as nn

# FastAPI imports (with fallback)
try:
    from fastapi import FastAPI, HTTPException, BackgroundTasks
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    print("Warning: FastAPI not installed. Install with: pip install fastapi uvicorn")

# Database imports (with fallback)
try:
    import sqlite3
    SQLITE_AVAILABLE = True
except ImportError:
    SQLITE_AVAILABLE = False

try:
    from pymongo import MongoClient
    MONGODB_AVAILABLE = True
except ImportError:
    MONGODB_AVAILABLE = False


# =============================================================================
# Data Models for API
# =============================================================================

if FASTAPI_AVAILABLE:
    class ClickEvent(BaseModel):
        """Single click event for fraud detection."""
        user_id: str = Field(..., description="Unique user identifier")
        ip_address: str = Field(..., description="IP address of the click")
        device_id: str = Field(..., description="Device identifier")
        ad_id: str = Field(..., description="Advertisement ID")
        timestamp: str = Field(..., description="ISO format timestamp")
        session_id: Optional[str] = Field(None, description="Optional session ID")
        user_agent: Optional[str] = Field(None, description="Browser user agent")
        referrer: Optional[str] = Field(None, description="Referrer URL")
        
    class BatchClickEvents(BaseModel):
        """Batch of click events."""
        events: List[ClickEvent]
        
    class PredictionResponse(BaseModel):
        """Fraud prediction response."""
        click_id: str
        prediction: str  # "GENUINE" or "FRAUD"
        fraud_probability: float
        confidence: float
        risk_level: str
        processing_time_ms: float
        timestamp: str
        
    class DetailedPredictionResponse(PredictionResponse):
        """Detailed prediction with explanation."""
        reasons: List[str]
        risk_factors: List[Dict[str, Any]]
        recommendations: List[str]
        
    class HealthResponse(BaseModel):
        """API health check response."""
        status: str
        model_loaded: bool
        database_connected: bool
        uptime_seconds: float
        version: str


# =============================================================================
# Performance Benchmarking
# =============================================================================

@dataclass
class BenchmarkResult:
    """Results from performance benchmarking."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc_roc: float
    auc_pr: float
    
    # Confusion matrix
    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int
    
    # Timing
    avg_inference_time_ms: float
    p95_inference_time_ms: float
    p99_inference_time_ms: float
    total_samples: int
    
    # Additional metrics
    fraud_detection_rate: float
    false_alarm_rate: float


class PerformanceBenchmark:
    """Comprehensive performance evaluation for fraud detection."""
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        
    @torch.no_grad()
    def evaluate(self, node_features: torch.Tensor, H: torch.Tensor,
                 temporal_sequences: torch.Tensor, node_indices: torch.Tensor,
                 labels: torch.Tensor, num_runs: int = 3) -> BenchmarkResult:
        """
        Run comprehensive evaluation.
        
        Args:
            node_features: Node feature tensor
            H: Incidence matrix
            temporal_sequences: Temporal sequence data
            node_indices: Indices of nodes to classify
            labels: Ground truth labels
            num_runs: Number of timing runs for averaging
            
        Returns:
            BenchmarkResult with all metrics
        """
        self.model.eval()
        
        node_features = node_features.to(self.device)
        H = H.to(self.device)
        temporal_sequences = temporal_sequences.to(self.device)
        node_indices = node_indices.to(self.device)
        labels = labels.to(self.device)
        
        # Collect timing data
        inference_times = []
        
        for _ in range(num_runs):
            start_time = time.perf_counter()
            output = self.model(node_features, H, temporal_sequences, node_indices)
            end_time = time.perf_counter()
            inference_times.append((end_time - start_time) * 1000)  # ms
        
        predictions = output['predictions']
        probabilities = output['probabilities']
        
        # Compute confusion matrix
        tp = ((predictions == 1) & (labels == 1)).sum().item()
        tn = ((predictions == 0) & (labels == 0)).sum().item()
        fp = ((predictions == 1) & (labels == 0)).sum().item()
        fn = ((predictions == 0) & (labels == 1)).sum().item()
        
        total = tp + tn + fp + fn
        
        # Core metrics
        accuracy = (tp + tn) / max(total, 1)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1_score = 2 * precision * recall / max(precision + recall, 1e-8)
        
        # Fraud-specific metrics
        fraud_detection_rate = recall  # Same as recall for fraud class
        false_alarm_rate = fp / max(fp + tn, 1)
        
        # AUC-ROC and AUC-PR (simplified calculation)
        fraud_probs = probabilities[:, 1].cpu().numpy()
        labels_np = labels.cpu().numpy()
        
        auc_roc = self._compute_auc_roc(labels_np, fraud_probs)
        auc_pr = self._compute_auc_pr(labels_np, fraud_probs)
        
        # Timing metrics
        inference_times_np = np.array(inference_times)
        avg_time = np.mean(inference_times_np)
        p95_time = np.percentile(inference_times_np, 95)
        p99_time = np.percentile(inference_times_np, 99)
        
        return BenchmarkResult(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            auc_roc=auc_roc,
            auc_pr=auc_pr,
            true_positives=tp,
            true_negatives=tn,
            false_positives=fp,
            false_negatives=fn,
            avg_inference_time_ms=avg_time,
            p95_inference_time_ms=p95_time,
            p99_inference_time_ms=p99_time,
            total_samples=total,
            fraud_detection_rate=fraud_detection_rate,
            false_alarm_rate=false_alarm_rate
        )
    
    def _compute_auc_roc(self, labels: np.ndarray, scores: np.ndarray) -> float:
        """Compute AUC-ROC score."""
        try:
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(labels, scores)
        except:
            # Simple approximation if sklearn not available
            sorted_indices = np.argsort(scores)[::-1]
            sorted_labels = labels[sorted_indices]
            
            tpr_list = []
            fpr_list = []
            
            pos = np.sum(labels)
            neg = len(labels) - pos
            
            tp = 0
            fp = 0
            
            for label in sorted_labels:
                if label == 1:
                    tp += 1
                else:
                    fp += 1
                tpr_list.append(tp / max(pos, 1))
                fpr_list.append(fp / max(neg, 1))
            
            # Trapezoidal integration
            auc = 0
            for i in range(1, len(fpr_list)):
                auc += (fpr_list[i] - fpr_list[i-1]) * (tpr_list[i] + tpr_list[i-1]) / 2
            
            return auc
    
    def _compute_auc_pr(self, labels: np.ndarray, scores: np.ndarray) -> float:
        """Compute AUC-PR score."""
        try:
            from sklearn.metrics import average_precision_score
            return average_precision_score(labels, scores)
        except:
            # Simple approximation
            sorted_indices = np.argsort(scores)[::-1]
            sorted_labels = labels[sorted_indices]
            
            precisions = []
            recalls = []
            
            pos = np.sum(labels)
            tp = 0
            
            for i, label in enumerate(sorted_labels):
                if label == 1:
                    tp += 1
                precision = tp / (i + 1)
                recall = tp / max(pos, 1)
                precisions.append(precision)
                recalls.append(recall)
            
            # Average precision
            ap = 0
            prev_recall = 0
            for prec, rec in zip(precisions, recalls):
                ap += prec * (rec - prev_recall)
                prev_recall = rec
            
            return ap
    
    def generate_report(self, result: BenchmarkResult) -> str:
        """Generate human-readable benchmark report."""
        report = []
        report.append("=" * 60)
        report.append("HGNN-TAF Performance Benchmark Report")
        report.append("=" * 60)
        report.append("")
        
        report.append("📊 CLASSIFICATION METRICS")
        report.append("-" * 40)
        report.append(f"  Accuracy:     {result.accuracy:.4f} ({result.accuracy*100:.2f}%)")
        report.append(f"  Precision:    {result.precision:.4f}")
        report.append(f"  Recall:       {result.recall:.4f}")
        report.append(f"  F1 Score:     {result.f1_score:.4f}")
        report.append(f"  AUC-ROC:      {result.auc_roc:.4f}")
        report.append(f"  AUC-PR:       {result.auc_pr:.4f}")
        report.append("")
        
        report.append("🔍 CONFUSION MATRIX")
        report.append("-" * 40)
        report.append(f"                Predicted")
        report.append(f"              Genuine  Fraud")
        report.append(f"  Actual  Genuine  {result.true_negatives:5d}  {result.false_positives:5d}")
        report.append(f"          Fraud    {result.false_negatives:5d}  {result.true_positives:5d}")
        report.append("")
        
        report.append("🎯 FRAUD DETECTION METRICS")
        report.append("-" * 40)
        report.append(f"  Detection Rate:   {result.fraud_detection_rate:.4f} ({result.fraud_detection_rate*100:.2f}%)")
        report.append(f"  False Alarm Rate: {result.false_alarm_rate:.4f} ({result.false_alarm_rate*100:.2f}%)")
        report.append("")
        
        report.append("⚡ PERFORMANCE METRICS")
        report.append("-" * 40)
        report.append(f"  Total Samples:     {result.total_samples}")
        report.append(f"  Avg Inference:     {result.avg_inference_time_ms:.2f} ms")
        report.append(f"  P95 Inference:     {result.p95_inference_time_ms:.2f} ms")
        report.append(f"  P99 Inference:     {result.p99_inference_time_ms:.2f} ms")
        report.append(f"  Throughput:        {1000/result.avg_inference_time_ms:.0f} predictions/sec")
        report.append("")
        report.append("=" * 60)
        
        return "\n".join(report)


# =============================================================================
# Database Integration
# =============================================================================

class DatabaseType(Enum):
    SQLITE = "sqlite"
    MONGODB = "mongodb"
    MEMORY = "memory"


class AuditDatabase:
    """Database for storing click logs and fraud detection results."""
    
    def __init__(self, db_type: DatabaseType = DatabaseType.SQLITE,
                 connection_string: str = "fraud_audit.db"):
        self.db_type = db_type
        self.connection_string = connection_string
        self._connection = None
        self._memory_store: List[Dict] = []
        
        self._initialize()
    
    def _initialize(self):
        """Initialize database connection and schema."""
        if self.db_type == DatabaseType.SQLITE and SQLITE_AVAILABLE:
            self._connection = sqlite3.connect(self.connection_string, check_same_thread=False)
            self._create_sqlite_schema()
        elif self.db_type == DatabaseType.MONGODB and MONGODB_AVAILABLE:
            client = MongoClient(self.connection_string)
            self._connection = client.fraud_detection
        else:
            # Fall back to in-memory storage
            self.db_type = DatabaseType.MEMORY
            print("Using in-memory storage (no database available)")
    
    def _create_sqlite_schema(self):
        """Create SQLite tables."""
        cursor = self._connection.cursor()
        
        # Click events table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS click_events (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                ip_address TEXT NOT NULL,
                device_id TEXT NOT NULL,
                ad_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                session_id TEXT,
                user_agent TEXT,
                referrer TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                click_id TEXT NOT NULL,
                prediction TEXT NOT NULL,
                fraud_probability REAL NOT NULL,
                confidence REAL NOT NULL,
                risk_level TEXT NOT NULL,
                processing_time_ms REAL,
                reasons TEXT,
                risk_factors TEXT,
                recommendations TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (click_id) REFERENCES click_events(id)
            )
        ''')
        
        # Fraud patterns table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS fraud_patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pattern_type TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                fraud_count INTEGER DEFAULT 0,
                total_count INTEGER DEFAULT 0,
                risk_score REAL DEFAULT 0,
                first_seen TEXT,
                last_seen TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_click_user ON click_events(user_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_click_ip ON click_events(ip_address)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_click_device ON click_events(device_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_pred_click ON predictions(click_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_pattern_entity ON fraud_patterns(entity_id)')
        
        self._connection.commit()
    
    def log_click(self, click_data: Dict[str, Any]) -> str:
        """Log a click event to the database."""
        click_id = self._generate_click_id(click_data)
        click_data['id'] = click_id
        
        if self.db_type == DatabaseType.SQLITE:
            cursor = self._connection.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO click_events 
                (id, user_id, ip_address, device_id, ad_id, timestamp, session_id, user_agent, referrer)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                click_id,
                click_data.get('user_id'),
                click_data.get('ip_address'),
                click_data.get('device_id'),
                click_data.get('ad_id'),
                click_data.get('timestamp'),
                click_data.get('session_id'),
                click_data.get('user_agent'),
                click_data.get('referrer')
            ))
            self._connection.commit()
        elif self.db_type == DatabaseType.MONGODB:
            self._connection.click_events.insert_one(click_data)
        else:
            self._memory_store.append({'type': 'click', 'data': click_data})
        
        return click_id
    
    def log_prediction(self, click_id: str, prediction_data: Dict[str, Any]):
        """Log a fraud prediction to the database."""
        if self.db_type == DatabaseType.SQLITE:
            cursor = self._connection.cursor()
            cursor.execute('''
                INSERT INTO predictions 
                (click_id, prediction, fraud_probability, confidence, risk_level, 
                 processing_time_ms, reasons, risk_factors, recommendations)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                click_id,
                prediction_data.get('prediction'),
                prediction_data.get('fraud_probability'),
                prediction_data.get('confidence'),
                prediction_data.get('risk_level'),
                prediction_data.get('processing_time_ms'),
                json.dumps(prediction_data.get('reasons', [])),
                json.dumps(prediction_data.get('risk_factors', [])),
                json.dumps(prediction_data.get('recommendations', []))
            ))
            self._connection.commit()
        elif self.db_type == DatabaseType.MONGODB:
            prediction_data['click_id'] = click_id
            self._connection.predictions.insert_one(prediction_data)
        else:
            self._memory_store.append({'type': 'prediction', 'click_id': click_id, 'data': prediction_data})
    
    def update_fraud_pattern(self, entity_id: str, entity_type: str, is_fraud: bool):
        """Update fraud pattern statistics for an entity."""
        if self.db_type == DatabaseType.SQLITE:
            cursor = self._connection.cursor()
            
            # Check if pattern exists
            cursor.execute(
                'SELECT id, fraud_count, total_count FROM fraud_patterns WHERE entity_id = ? AND entity_type = ?',
                (entity_id, entity_type)
            )
            row = cursor.fetchone()
            
            now = datetime.utcnow().isoformat()
            
            if row:
                fraud_count = row[1] + (1 if is_fraud else 0)
                total_count = row[2] + 1
                risk_score = fraud_count / total_count
                
                cursor.execute('''
                    UPDATE fraud_patterns 
                    SET fraud_count = ?, total_count = ?, risk_score = ?, last_seen = ?
                    WHERE id = ?
                ''', (fraud_count, total_count, risk_score, now, row[0]))
            else:
                cursor.execute('''
                    INSERT INTO fraud_patterns 
                    (pattern_type, entity_id, entity_type, fraud_count, total_count, risk_score, first_seen, last_seen)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    'entity_risk',
                    entity_id,
                    entity_type,
                    1 if is_fraud else 0,
                    1,
                    1.0 if is_fraud else 0.0,
                    now,
                    now
                ))
            
            self._connection.commit()
    
    def get_entity_risk(self, entity_id: str, entity_type: str) -> float:
        """Get historical risk score for an entity."""
        if self.db_type == DatabaseType.SQLITE:
            cursor = self._connection.cursor()
            cursor.execute(
                'SELECT risk_score FROM fraud_patterns WHERE entity_id = ? AND entity_type = ?',
                (entity_id, entity_type)
            )
            row = cursor.fetchone()
            return row[0] if row else 0.0
        return 0.0
    
    def get_recent_predictions(self, limit: int = 100) -> List[Dict]:
        """Get recent predictions for monitoring."""
        if self.db_type == DatabaseType.SQLITE:
            cursor = self._connection.cursor()
            cursor.execute('''
                SELECT p.*, c.user_id, c.ip_address, c.device_id
                FROM predictions p
                JOIN click_events c ON p.click_id = c.id
                ORDER BY p.created_at DESC
                LIMIT ?
            ''', (limit,))
            
            columns = [desc[0] for desc in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        return self._memory_store[-limit:]
    
    def get_fraud_statistics(self) -> Dict[str, Any]:
        """Get overall fraud statistics."""
        if self.db_type == DatabaseType.SQLITE:
            cursor = self._connection.cursor()
            
            # Total predictions
            cursor.execute('SELECT COUNT(*) FROM predictions')
            total = cursor.fetchone()[0]
            
            # Fraud predictions
            cursor.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 'FRAUD'")
            fraud = cursor.fetchone()[0]
            
            # High risk entities
            cursor.execute('SELECT COUNT(*) FROM fraud_patterns WHERE risk_score > 0.7')
            high_risk = cursor.fetchone()[0]
            
            # Average confidence
            cursor.execute('SELECT AVG(confidence) FROM predictions')
            avg_confidence = cursor.fetchone()[0] or 0
            
            return {
                'total_predictions': total,
                'fraud_count': fraud,
                'genuine_count': total - fraud,
                'fraud_rate': fraud / max(total, 1),
                'high_risk_entities': high_risk,
                'average_confidence': avg_confidence
            }
        
        return {
            'total_predictions': len([x for x in self._memory_store if x['type'] == 'prediction']),
            'fraud_count': 0,
            'genuine_count': 0,
            'fraud_rate': 0,
            'high_risk_entities': 0,
            'average_confidence': 0
        }
    
    def _generate_click_id(self, click_data: Dict) -> str:
        """Generate unique click ID."""
        data = f"{click_data.get('user_id')}-{click_data.get('timestamp')}-{click_data.get('ad_id')}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]
    
    def close(self):
        """Close database connection."""
        if self._connection and self.db_type == DatabaseType.SQLITE:
            self._connection.close()


# =============================================================================
# FastAPI Application
# =============================================================================

class FraudDetectionAPI:
    """FastAPI-based REST API for real-time fraud detection."""
    
    def __init__(self, model: nn.Module, node_mapping: Dict[str, int],
                 db: Optional[AuditDatabase] = None,
                 device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.node_mapping = node_mapping
        self.db = db or AuditDatabase(DatabaseType.MEMORY)
        self.start_time = time.time()
        self.version = "1.0.0"
        
        # Import explainer
        try:
            from src.xai_explainer import ExplainableFraudDetector
            self.explainer = ExplainableFraudDetector(model, node_mapping, device=device)
        except ImportError:
            self.explainer = None
        
        if FASTAPI_AVAILABLE:
            self.app = self._create_app()
        else:
            self.app = None
    
    def _create_app(self) -> FastAPI:
        """Create FastAPI application."""
        app = FastAPI(
            title="HGNN-TAF Fraud Detection API",
            description="Real-time click fraud detection using Hypergraph Neural Networks",
            version=self.version,
            docs_url="/docs",
            redoc_url="/redoc"
        )
        
        # CORS middleware
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # Health check endpoint
        @app.get("/health", response_model=HealthResponse)
        async def health_check():
            return HealthResponse(
                status="healthy",
                model_loaded=self.model is not None,
                database_connected=self.db is not None,
                uptime_seconds=time.time() - self.start_time,
                version=self.version
            )
        
        # Single prediction endpoint
        @app.post("/predict", response_model=PredictionResponse)
        async def predict(click: ClickEvent, background_tasks: BackgroundTasks):
            start_time = time.perf_counter()
            
            # Log click
            click_dict = click.dict()
            click_id = self.db.log_click(click_dict)
            
            # Run prediction
            prediction, prob, risk_level = self._run_prediction(click_dict)
            
            processing_time = (time.perf_counter() - start_time) * 1000
            
            response = PredictionResponse(
                click_id=click_id,
                prediction="FRAUD" if prediction == 1 else "GENUINE",
                fraud_probability=float(prob),
                confidence=float(prob if prediction == 1 else 1 - prob),
                risk_level=risk_level,
                processing_time_ms=processing_time,
                timestamp=datetime.utcnow().isoformat()
            )
            
            # Log prediction in background
            background_tasks.add_task(
                self._log_prediction_background,
                click_id, response.dict()
            )
            
            return response
        
        # Detailed prediction with explanation
        @app.post("/predict/detailed", response_model=DetailedPredictionResponse)
        async def predict_detailed(click: ClickEvent, background_tasks: BackgroundTasks):
            start_time = time.perf_counter()
            
            click_dict = click.dict()
            click_id = self.db.log_click(click_dict)
            
            # Run prediction with explanation
            result = self._run_prediction_with_explanation(click_dict)
            
            processing_time = (time.perf_counter() - start_time) * 1000
            
            response = DetailedPredictionResponse(
                click_id=click_id,
                prediction=result['prediction'],
                fraud_probability=result['fraud_probability'],
                confidence=result['confidence'],
                risk_level=result['risk_level'],
                processing_time_ms=processing_time,
                timestamp=datetime.utcnow().isoformat(),
                reasons=result['reasons'],
                risk_factors=result['risk_factors'],
                recommendations=result['recommendations']
            )
            
            background_tasks.add_task(
                self._log_prediction_background,
                click_id, response.dict()
            )
            
            return response
        
        # Batch prediction endpoint
        @app.post("/predict/batch")
        async def predict_batch(batch: BatchClickEvents):
            results = []
            for click in batch.events:
                start_time = time.perf_counter()
                
                click_dict = click.dict()
                click_id = self.db.log_click(click_dict)
                
                prediction, prob, risk_level = self._run_prediction(click_dict)
                
                processing_time = (time.perf_counter() - start_time) * 1000
                
                results.append({
                    'click_id': click_id,
                    'prediction': "FRAUD" if prediction == 1 else "GENUINE",
                    'fraud_probability': float(prob),
                    'risk_level': risk_level,
                    'processing_time_ms': processing_time
                })
            
            return {'predictions': results, 'total': len(results)}
        
        # Statistics endpoint
        @app.get("/stats")
        async def get_statistics():
            return self.db.get_fraud_statistics()
        
        # Recent predictions endpoint
        @app.get("/predictions/recent")
        async def get_recent_predictions(limit: int = 100):
            return self.db.get_recent_predictions(limit)
        
        # Entity risk endpoint
        @app.get("/risk/{entity_type}/{entity_id}")
        async def get_entity_risk(entity_type: str, entity_id: str):
            risk = self.db.get_entity_risk(entity_id, entity_type)
            return {
                'entity_type': entity_type,
                'entity_id': entity_id,
                'risk_score': risk,
                'risk_level': self._get_risk_level(risk)
            }
        
        return app
    
    def _run_prediction(self, click_data: Dict) -> tuple:
        """Run fraud prediction on a click."""
        self.model.eval()
        
        # Create simple features for demo
        # In production, this would use proper feature extraction
        node_features = torch.randn(100, 64)
        H = (torch.rand(100, 50) > 0.8).float()
        temporal_seq = torch.randn(1, 20, 32)
        node_idx = torch.tensor([0])
        
        with torch.no_grad():
            output = self.model(node_features, H, temporal_seq, node_idx)
            prediction = output['predictions'][0].item()
            prob = output['probabilities'][0, 1].item()
        
        risk_level = self._get_risk_level(prob)
        
        return prediction, prob, risk_level
    
    def _run_prediction_with_explanation(self, click_data: Dict) -> Dict:
        """Run prediction with full explanation."""
        prediction, prob, risk_level = self._run_prediction(click_data)
        
        # Generate explanation if available
        reasons = []
        risk_factors = []
        recommendations = []
        
        if prob > 0.7:
            reasons.append("High fraud probability detected based on behavioral patterns.")
            risk_factors.append({'factor': 'High Probability', 'severity': 'HIGH'})
            recommendations.append("Block this click and investigate the source.")
        elif prob > 0.5:
            reasons.append("Moderate fraud indicators detected.")
            risk_factors.append({'factor': 'Moderate Risk', 'severity': 'MEDIUM'})
            recommendations.append("Hold for manual review.")
        else:
            reasons.append("Click appears legitimate based on analyzed patterns.")
            recommendations.append("Process normally.")
        
        return {
            'prediction': "FRAUD" if prediction == 1 else "GENUINE",
            'fraud_probability': prob,
            'confidence': prob if prediction == 1 else 1 - prob,
            'risk_level': risk_level,
            'reasons': reasons,
            'risk_factors': risk_factors,
            'recommendations': recommendations
        }
    
    def _get_risk_level(self, prob: float) -> str:
        """Determine risk level from probability."""
        if prob >= 0.9:
            return 'CRITICAL'
        elif prob >= 0.7:
            return 'HIGH'
        elif prob >= 0.5:
            return 'MEDIUM'
        elif prob >= 0.3:
            return 'LOW'
        else:
            return 'MINIMAL'
    
    def _log_prediction_background(self, click_id: str, prediction_data: Dict):
        """Log prediction to database in background."""
        self.db.log_prediction(click_id, prediction_data)
        
        # Update entity risk scores
        # In production, extract from actual click data
        pass
    
    def run(self, host: str = "0.0.0.0", port: int = 8000):
        """Run the API server."""
        if not FASTAPI_AVAILABLE:
            print("FastAPI not available. Install with: pip install fastapi uvicorn")
            return
        
        import uvicorn
        uvicorn.run(self.app, host=host, port=port)


# =============================================================================
# Demo Function
# =============================================================================

def demo_phase4():
    """Demonstrate Phase 4 deployment capabilities."""
    print("=" * 60)
    print("HGNN-TAF Phase 4: Deployment & Evaluation Demo")
    print("=" * 60)
    
    # Import model from Phase 2
    try:
        from src.hgnn_model import HGNNTAFModel, create_demo_data
    except ImportError:
        from hgnn_model import HGNNTAFModel, create_demo_data
    
    # Create demo data and model
    print("\n1. Setting up model and data...")
    data = create_demo_data(num_users=100, num_ips=20, num_devices=30)
    
    config = {
        'node_feature_size': 64,
        'temporal_feature_size': 32,
        'hidden_size': 128,
        'num_hgnn_layers': 2,
        'num_gru_layers': 2,
        'attention_heads': 4,
        'dropout': 0.2,
        'num_classes': 2
    }
    model = HGNNTAFModel(config)
    
    # Performance Benchmarking
    print("\n2. Running Performance Benchmark...")
    benchmark = PerformanceBenchmark(model)
    result = benchmark.evaluate(
        data['node_features'],
        data['H'],
        data['temporal_sequences'],
        data['node_indices'],
        data['labels'],
        num_runs=5
    )
    
    print(benchmark.generate_report(result))
    
    # Database Integration
    print("\n3. Testing Database Integration...")
    db = AuditDatabase(DatabaseType.SQLITE, ":memory:")
    
    # Log sample clicks
    for i in range(5):
        click_data = {
            'user_id': f'user_{i}',
            'ip_address': f'192.168.1.{i}',
            'device_id': f'device_{i}',
            'ad_id': f'ad_{i}',
            'timestamp': datetime.utcnow().isoformat()
        }
        click_id = db.log_click(click_data)
        
        # Log prediction
        db.log_prediction(click_id, {
            'prediction': 'FRAUD' if i % 2 == 0 else 'GENUINE',
            'fraud_probability': 0.8 if i % 2 == 0 else 0.2,
            'confidence': 0.85,
            'risk_level': 'HIGH' if i % 2 == 0 else 'LOW'
        })
    
    stats = db.get_fraud_statistics()
    print(f"   - Total predictions: {stats['total_predictions']}")
    print(f"   - Fraud count: {stats['fraud_count']}")
    print(f"   - Fraud rate: {stats['fraud_rate']:.2%}")
    
    # API Demo (without starting server)
    print("\n4. API Configuration...")
    if FASTAPI_AVAILABLE:
        node_mapping = {f"node:{i}": i for i in range(data['num_nodes'])}
        api = FraudDetectionAPI(model, node_mapping, db)
        print("   - FastAPI application created")
        print("   - Endpoints: /health, /predict, /predict/detailed, /predict/batch, /stats")
        print("   - To start server: api.run(host='0.0.0.0', port=8000)")
    else:
        print("   - FastAPI not installed. Run: pip install fastapi uvicorn")
    
    print("\n" + "=" * 60)
    print("Phase 4 Demo Complete!")
    print("=" * 60)
    
    return result, db


if __name__ == "__main__":
    demo_phase4()
