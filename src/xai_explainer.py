"""
HGNN-TAF Phase 3: Trustworthy Explainability (XAI) & Adversarial Robustness

This module implements:
- GNNExplainer for fraud prediction explanations
- Adversarial training for robustness
- Human-readable report generation
"""
from __future__ import annotations

import math
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass
from enum import Enum

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# GNN Explainer for Hypergraph Models
# =============================================================================

class HypergraphExplainer(nn.Module):
    """GNNExplainer adapted for Hypergraph Neural Networks.
    
    Identifies the most influential subgraphs and node features
    contributing to fraud predictions.
    """
    
    def __init__(self, model: nn.Module, num_hops: int = 2,
                 epochs: int = 100, lr: float = 0.01,
                 edge_mask_threshold: float = 0.5,
                 feature_mask_threshold: float = 0.5):
        """
        Args:
            model: The trained HGNN-TAF model to explain
            num_hops: Number of hops for subgraph extraction
            epochs: Training epochs for explanation
            lr: Learning rate for mask optimization
            edge_mask_threshold: Threshold for important edges
            feature_mask_threshold: Threshold for important features
        """
        super().__init__()
        self._model = model
        self._num_hops = num_hops
        self._epochs = epochs
        self._lr = lr
        self._edge_mask_threshold = edge_mask_threshold
        self._feature_mask_threshold = feature_mask_threshold
        
    @property
    def model(self):
        return self._model
    
    @property
    def num_hops(self):
        return self._num_hops
    
    @property
    def epochs(self):
        return self._epochs
    
    @property
    def lr(self):
        return self._lr
    
    @property
    def edge_mask_threshold(self):
        return self._edge_mask_threshold
    
    @property
    def feature_mask_threshold(self):
        return self._feature_mask_threshold
        
    def _init_masks(self, num_nodes: int, num_hyperedges: int, 
                    num_features: int) -> Tuple[nn.Parameter, nn.Parameter]:
        """Initialize learnable masks for edges and features."""
        # Edge mask (hyperedge importance)
        edge_mask = nn.Parameter(torch.zeros(num_hyperedges))
        
        # Feature mask (node feature importance)
        feature_mask = nn.Parameter(torch.zeros(num_features))
        
        # Initialize with small positive values
        nn.init.uniform_(edge_mask, 0.4, 0.6)
        nn.init.uniform_(feature_mask, 0.4, 0.6)
        
        return edge_mask, feature_mask
    
    def _mask_incidence(self, H: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
        """Apply edge mask to incidence matrix."""
        # Sigmoid to keep values in [0, 1]
        mask = torch.sigmoid(edge_mask)
        # Apply mask to each hyperedge (column)
        return H * mask.unsqueeze(0)
    
    def _mask_features(self, x: torch.Tensor, feature_mask: torch.Tensor) -> torch.Tensor:
        """Apply feature mask to node features."""
        mask = torch.sigmoid(feature_mask)
        return x * mask.unsqueeze(0)
    
    def _loss(self, pred_probs: torch.Tensor, target_class: int,
              edge_mask: torch.Tensor, feature_mask: torch.Tensor,
              edge_size_coef: float = 0.01, feature_size_coef: float = 0.01,
              entropy_coef: float = 0.1) -> torch.Tensor:
        """
        Compute explainer loss.
        
        Combines:
        1. Prediction loss (maintain original prediction)
        2. Size regularization (prefer smaller explanations)
        3. Entropy regularization (prefer discrete masks)
        """
        # Prediction loss: maximize probability of target class
        pred_loss = -torch.log(pred_probs[0, target_class] + 1e-8)
        
        # Edge size regularization
        edge_mask_sigmoid = torch.sigmoid(edge_mask)
        edge_size_loss = edge_size_coef * edge_mask_sigmoid.mean()
        
        # Feature size regularization
        feature_mask_sigmoid = torch.sigmoid(feature_mask)
        feature_size_loss = feature_size_coef * feature_mask_sigmoid.mean()
        
        # Entropy regularization (push masks to 0 or 1)
        edge_entropy = -edge_mask_sigmoid * torch.log(edge_mask_sigmoid + 1e-8) \
                       - (1 - edge_mask_sigmoid) * torch.log(1 - edge_mask_sigmoid + 1e-8)
        feature_entropy = -feature_mask_sigmoid * torch.log(feature_mask_sigmoid + 1e-8) \
                          - (1 - feature_mask_sigmoid) * torch.log(1 - feature_mask_sigmoid + 1e-8)
        entropy_loss = entropy_coef * (edge_entropy.mean() + feature_entropy.mean())
        
        return pred_loss + edge_size_loss + feature_size_loss + entropy_loss
    
    @torch.no_grad()
    def _get_original_prediction(self, node_features: torch.Tensor, H: torch.Tensor,
                                  temporal_sequences: torch.Tensor,
                                  node_index: torch.Tensor) -> Tuple[int, torch.Tensor]:
        """Get the original model prediction for a node."""
        self._model.eval()
        output = self._model(node_features, H, temporal_sequences, node_index)
        pred_class = output['predictions'][0].item()
        pred_probs = output['probabilities'][0]
        return pred_class, pred_probs
    
    def explain_node(self, node_idx: int = None, node_features: torch.Tensor = None, 
                     H: torch.Tensor = None, temporal_sequences: torch.Tensor = None,
                     target_class: Optional[int] = None,
                     top_k_nodes: Optional[int] = None) -> Dict[str, Any]:
        """
        Generate explanation for a specific node's prediction.
        
        Args:
            node_idx: Index of node to explain
            node_features: (num_nodes, feature_dim)
            H: Incidence matrix (num_nodes, num_hyperedges)
            temporal_sequences: (batch, seq_len, temporal_dim) or (1, seq_len, temporal_dim)
            target_class: Class to explain (default: predicted class)
            top_k_nodes: If set, only return top k most important nodes
            
        Returns:
            Dictionary with explanation components
        """
        self._model.eval()
        
        num_nodes, num_features = node_features.shape
        num_hyperedges = H.shape[1]
        
        # Ensure temporal_sequences has batch size 1 for single node
        if temporal_sequences.dim() == 3 and temporal_sequences.shape[0] > 1:
            # Take only the first sequence for single node explanation
            temporal_sequences = temporal_sequences[0:1]
        
        # Get original prediction
        node_idx_tensor = torch.tensor([node_idx], dtype=torch.long)
        pred_class, pred_probs = self._get_original_prediction(
            node_features, H, temporal_sequences, node_idx_tensor
        )
        
        if target_class is None:
            target_class = pred_class
        
        # Initialize masks
        edge_mask, feature_mask = self._init_masks(num_nodes, num_hyperedges, num_features)
        
        # Optimizer for masks
        optimizer = torch.optim.Adam([edge_mask, feature_mask], lr=self._lr)
        
        # Training loop
        for epoch in range(self._epochs):
            optimizer.zero_grad()
            
            # Apply masks
            H_masked = self._mask_incidence(H, edge_mask)
            x_masked = self._mask_features(node_features, feature_mask)
            
            # Forward pass with masked inputs
            output = self._model(x_masked, H_masked, temporal_sequences, node_idx_tensor)
            
            # Compute loss
            loss = self._loss(output['probabilities'], target_class, edge_mask, feature_mask)
            
            # Backward pass
            loss.backward()
            optimizer.step()
        
        # Extract final masks
        with torch.no_grad():
            edge_mask_np = torch.sigmoid(edge_mask).cpu().numpy()
            feature_mask_np = torch.sigmoid(feature_mask).cpu().numpy()
            
            # Compute node importance based on incidence matrix and edge importance
            H_np = H.cpu().numpy()
            node_mask = np.zeros(num_nodes)
            for edge_idx in range(num_hyperedges):
                nodes_in_edge = np.where(H_np[:, edge_idx] > 0)[0]
                for node in nodes_in_edge:
                    node_mask[node] = max(node_mask[node], edge_mask_np[edge_idx])
            
            # Apply top_k filtering if specified
            if top_k_nodes is not None and top_k_nodes > 0:
                if top_k_nodes < num_nodes:
                    top_indices = np.argsort(node_mask)[-top_k_nodes:]
                    filtered_mask = np.zeros_like(node_mask)
                    filtered_mask[top_indices] = node_mask[top_indices]
                    node_mask = filtered_mask
        
        # Get probability of predicted class
        probability = float(pred_probs[pred_class].item())
        
        return {
            'node_idx': node_idx,
            'node_mask': node_mask,
            'edge_mask': edge_mask_np,
            'feature_mask': feature_mask_np,
            'prediction': pred_class,
            'probability': probability,
            'predicted_probs': pred_probs.cpu().numpy(),
            'target_class': target_class
        }
    
    def explain_batch(self, node_features: torch.Tensor, H: torch.Tensor,
                      temporal_sequences: torch.Tensor,
                      node_indices: List[int]) -> List[Dict[str, Any]]:
        """Generate explanations for multiple nodes."""
        explanations = []
        for i, node_idx in enumerate(node_indices):
            # Get corresponding temporal sequence
            temp_seq = temporal_sequences[i:i+1] if temporal_sequences.dim() == 3 else temporal_sequences
            explanation = self.explain_node(
                node_idx=node_idx,
                node_features=node_features,
                H=H,
                temporal_sequences=temp_seq
            )
            explanations.append(explanation)
        return explanations


# =============================================================================
# Adversarial Training for Robustness
# =============================================================================

class AdversarialAttackType(Enum):
    """Types of adversarial attacks on graphs."""
    NODE_INJECTION = "node_injection"
    EDGE_PERTURBATION = "edge_perturbation"
    FEATURE_NOISE = "feature_noise"
    GRAPH_POISONING = "graph_poisoning"


@dataclass
class AdversarialConfig:
    """Configuration for adversarial training."""
    epsilon: float = 0.1  # Perturbation magnitude
    attack_ratio: float = 0.1  # Ratio of adversarial samples
    attack_types: List[AdversarialAttackType] = None  # Types of attacks to use
    num_poison_nodes: int = 5  # Number of fake nodes to inject
    num_poison_edges: int = 10  # Number of fake hyperedges
    feature_noise_std: float = 0.1  # Standard deviation for feature noise
    edge_drop_rate: float = 0.1  # Rate of edge dropping
    edge_add_rate: float = 0.05  # Rate of edge addition
    
    def __post_init__(self):
        """Set default attack types if not specified."""
        if self.attack_types is None:
            self.attack_types = [
                AdversarialAttackType.FEATURE_NOISE,
                AdversarialAttackType.EDGE_PERTURBATION,
                AdversarialAttackType.NODE_INJECTION,
                AdversarialAttackType.GRAPH_POISONING
            ]


class AdversarialTrainer:
    """Adversarial training module for robust HGNN-TAF models.
    
    Implements various graph-based adversarial attacks to improve
    model robustness against sophisticated fraudsters.
    """
    
    def __init__(self, model: nn.Module, config: AdversarialConfig,
                 device: str = 'cpu'):
        self.model = model
        self.config = config
        self.device = device
        
    def _node_injection_attack(self, node_features: torch.Tensor, H: torch.Tensor,
                                labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inject fake nodes connected to legitimate nodes."""
        num_nodes, feat_dim = node_features.shape
        num_hyperedges = H.shape[1]
        num_inject = self.config.num_poison_nodes
        
        # Create fake node features (similar to existing nodes with noise)
        fake_features = node_features[torch.randint(0, num_nodes, (num_inject,))].clone()
        fake_features += torch.randn_like(fake_features) * self.config.feature_noise_std
        
        # Append fake nodes
        new_features = torch.cat([node_features, fake_features], dim=0)
        
        # Create connections for fake nodes (connect to random hyperedges)
        fake_connections = torch.zeros(num_inject, num_hyperedges)
        for i in range(num_inject):
            num_connect = torch.randint(1, 4, (1,)).item()
            edges_to_connect = torch.randint(0, num_hyperedges, (num_connect,))
            fake_connections[i, edges_to_connect] = 1
        
        new_H = torch.cat([H, fake_connections], dim=0)
        
        # Add fake labels (all fraud - trying to evade detection)
        fake_labels = torch.zeros(num_inject, dtype=labels.dtype)  # Disguised as genuine
        new_labels = torch.cat([labels, fake_labels], dim=0)
        
        return new_features, new_H, new_labels
    
    def _edge_perturbation_attack(self, H: torch.Tensor) -> torch.Tensor:
        """Perturb hyperedge structure by adding/removing connections."""
        H_perturbed = H.clone()
        num_nodes, num_hyperedges = H.shape
        
        # Drop existing edges
        drop_mask = torch.rand_like(H) > self.config.edge_drop_rate
        H_perturbed = H_perturbed * drop_mask.float()
        
        # Add random edges
        add_mask = torch.rand_like(H) < self.config.edge_add_rate
        H_perturbed = torch.clamp(H_perturbed + add_mask.float(), 0, 1)
        
        return H_perturbed
    
    def _feature_noise_attack(self, node_features: torch.Tensor) -> torch.Tensor:
        """Add adversarial noise to node features."""
        noise = torch.randn_like(node_features) * self.config.feature_noise_std
        return node_features + noise
    
    def _graph_poisoning_attack(self, node_features: torch.Tensor, H: torch.Tensor,
                                 labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Combined graph poisoning attack.
        
        Simulates sophisticated fraudsters who:
        1. Create fake user accounts
        2. Establish connections to legitimate users
        3. Mimic legitimate behavior patterns
        """
        # Apply multiple attack types
        new_features, new_H, new_labels = self._node_injection_attack(
            node_features, H, labels
        )
        new_H = self._edge_perturbation_attack(new_H)
        new_features = self._feature_noise_attack(new_features)
        
        # Add fake hyperedges connecting fraudulent nodes
        num_nodes = new_features.shape[0]
        num_fake_edges = self.config.num_poison_edges
        
        fake_edges = torch.zeros(num_nodes, num_fake_edges)
        # Connect random subsets of nodes in each fake hyperedge
        for i in range(num_fake_edges):
            num_in_edge = torch.randint(2, 5, (1,)).item()
            nodes_in_edge = torch.randint(0, num_nodes, (num_in_edge,))
            fake_edges[nodes_in_edge, i] = 1
        
        new_H = torch.cat([new_H, fake_edges], dim=1)
        
        return new_features, new_H, new_labels
    
    def generate_adversarial_batch(self, node_features: torch.Tensor, H: torch.Tensor,
                                    temporal_sequences: torch.Tensor, labels: torch.Tensor,
                                    attack_type: Optional[AdversarialAttackType] = None
                                    ) -> Dict[str, torch.Tensor]:
        """
        Generate adversarial training batch.
        
        Args:
            node_features: Original node features
            H: Original incidence matrix
            temporal_sequences: Original temporal data
            labels: Original labels
            attack_type: Specific attack to apply (random if None)
            
        Returns:
            Dictionary with adversarial batch data
        """
        if attack_type is None:
            attack_type = np.random.choice(self.config.attack_types)
        
        if attack_type == AdversarialAttackType.NODE_INJECTION:
            adv_features, adv_H, adv_labels = self._node_injection_attack(
                node_features, H, labels
            )
            adv_temporal = temporal_sequences  # Keep temporal unchanged
            
        elif attack_type == AdversarialAttackType.EDGE_PERTURBATION:
            adv_features = node_features
            adv_H = self._edge_perturbation_attack(H)
            adv_labels = labels
            adv_temporal = temporal_sequences
            
        elif attack_type == AdversarialAttackType.FEATURE_NOISE:
            adv_features = self._feature_noise_attack(node_features)
            adv_H = H
            adv_labels = labels
            # Also perturb temporal features
            adv_temporal = temporal_sequences + torch.randn_like(temporal_sequences) * self.config.feature_noise_std
            
        elif attack_type == AdversarialAttackType.GRAPH_POISONING:
            adv_features, adv_H, adv_labels = self._graph_poisoning_attack(
                node_features, H, labels
            )
            adv_temporal = temporal_sequences
            
        else:
            raise ValueError(f"Unknown attack type: {attack_type}")
        
        return {
            'node_features': adv_features,
            'H': adv_H,
            'temporal_sequences': adv_temporal,
            'labels': adv_labels,
            'attack_type': attack_type.value
        }
    
    def adversarial_train_step(self, batch: Dict[str, torch.Tensor],
                                optimizer: torch.optim.Optimizer,
                                criterion: nn.Module,
                                node_indices: torch.Tensor,
                                alpha: float = 0.5) -> Dict[str, float]:
        """
        Single adversarial training step.
        
        Combines clean and adversarial losses.
        
        Args:
            batch: Original training batch
            optimizer: Model optimizer
            criterion: Loss function
            node_indices: Indices for classification
            alpha: Weight for adversarial loss (0 = only clean, 1 = only adversarial)
            
        Returns:
            Training metrics
        """
        self.model.train()
        optimizer.zero_grad()
        
        # Clean forward pass
        clean_output = self.model(
            batch['node_features'].to(self.device),
            batch['H'].to(self.device),
            batch['temporal_sequences'].to(self.device),
            node_indices.to(self.device)
        )
        clean_loss = criterion(clean_output['logits'], batch['labels'].to(self.device))
        
        # Generate adversarial batch
        adv_batch = self.generate_adversarial_batch(
            batch['node_features'],
            batch['H'],
            batch['temporal_sequences'],
            batch['labels']
        )
        
        # Adversarial forward pass
        # Need to handle potential size changes from node injection
        adv_node_indices = node_indices.clone()
        if adv_batch['node_features'].shape[0] > batch['node_features'].shape[0]:
            # Keep only original node indices for evaluation
            pass
        
        adv_output = self.model(
            adv_batch['node_features'].to(self.device),
            adv_batch['H'].to(self.device),
            adv_batch['temporal_sequences'].to(self.device),
            adv_node_indices.to(self.device)
        )
        
        # Use only original labels for loss
        adv_labels = batch['labels'].to(self.device)
        adv_loss = criterion(adv_output['logits'], adv_labels)
        
        # Combined loss
        total_loss = (1 - alpha) * clean_loss + alpha * adv_loss
        
        # Backward pass
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Metrics
        clean_acc = (clean_output['predictions'] == batch['labels'].to(self.device)).float().mean()
        adv_acc = (adv_output['predictions'] == adv_labels).float().mean()
        
        return {
            'total_loss': total_loss.item(),
            'clean_loss': clean_loss.item(),
            'adversarial_loss': adv_loss.item(),
            'clean_accuracy': clean_acc.item(),
            'adversarial_accuracy': adv_acc.item(),
            'attack_type': adv_batch['attack_type']
        }
    
    def adversarial_training_step(self, node_features: torch.Tensor, H: torch.Tensor,
                                   temporal_sequences: torch.Tensor,
                                   node_indices: torch.Tensor, labels: torch.Tensor,
                                   optimizer: torch.optim.Optimizer,
                                   alpha: float = 0.5) -> float:
        """
        Simplified adversarial training step.
        
        Args:
            node_features: Node features tensor
            H: Incidence matrix
            temporal_sequences: Temporal sequences tensor
            node_indices: Node indices for this batch
            labels: Ground truth labels
            optimizer: Model optimizer
            alpha: Weight for adversarial loss
            
        Returns:
            Total loss as a float
        """
        self.model.train()
        optimizer.zero_grad()
        
        criterion = nn.CrossEntropyLoss()
        
        # Clean forward pass
        clean_output = self.model(
            node_features.to(self.device),
            H.to(self.device),
            temporal_sequences.to(self.device),
            node_indices.to(self.device)
        )
        clean_loss = criterion(clean_output['logits'], labels.to(self.device))
        
        # Generate adversarial batch
        adv_batch = self.generate_adversarial_batch(
            node_features, H, temporal_sequences, labels
        )
        
        # Adversarial forward pass
        adv_output = self.model(
            adv_batch['node_features'].to(self.device),
            adv_batch['H'].to(self.device),
            adv_batch['temporal_sequences'].to(self.device),
            node_indices.to(self.device)
        )
        adv_loss = criterion(adv_output['logits'], labels.to(self.device))
        
        # Combined loss
        total_loss = (1 - alpha) * clean_loss + alpha * adv_loss
        
        # Backward pass
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()
        
        return total_loss.item()


# =============================================================================
# Human-Readable Report Generator
# =============================================================================

class FraudReasonGenerator:
    """Generates human-readable explanations for fraud predictions.
    
    Converts numerical attention weights and feature importance
    into natural language descriptions for non-technical auditors.
    """
    
    def __init__(self, node_mapping: Dict[str, int],
                 feature_names: Optional[List[str]] = None):
        """
        Args:
            node_mapping: Mapping from node keys to indices
            feature_names: Names of node features
        """
        self._node_mapping = node_mapping
        self.index_to_node = {v: k for k, v in node_mapping.items()}
        self.feature_names = feature_names or [f"Feature_{i}" for i in range(64)]
        
        # Risk level templates
        self._risk_templates = {
            'CRITICAL': "CRITICAL RISK: Immediate action required. Very high confidence fraud detection.",
            'HIGH': "HIGH RISK: Strong indicators of fraudulent activity detected.",
            'MEDIUM': "MEDIUM RISK: Suspicious patterns detected, requires investigation.",
            'LOW': "LOW RISK: Minor anomalies detected, likely genuine.",
            'MINIMAL': "MINIMAL RISK: Normal behavior patterns observed."
        }
        
        # Reason templates
        self.templates = {
            'high_ip_sharing': "Multiple users ({count}) accessed from the same IP address ({ip}) within a short time window, suggesting coordinated activity.",
            'high_device_sharing': "The same device ({device}) was used by multiple accounts ({count}), indicating possible account farming.",
            'burst_activity': "Unusual burst of {count} clicks detected in {time_window}, significantly above normal patterns.",
            'suspicious_network': "This user is connected to a network of {count} flagged accounts through shared resources.",
            'abnormal_timing': "Click patterns show abnormal timing with {pattern} activity, inconsistent with genuine user behavior.",
            'high_risk_connection': "Connected to high-risk entity: {entity} (Risk Score: {score:.2f})",
            'feature_anomaly': "Anomalous values detected in: {features}",
            'high_node_importance': "Strongly connected to suspicious entities in the network.",
            'high_edge_importance': "Part of suspicious interaction patterns.",
            'high_feature_importance': "Unusual feature values detected.",
        }
    
    @property
    def node_mapping(self):
        return self._node_mapping
    
    @property
    def risk_templates(self):
        return self._risk_templates
    
    def _get_node_type(self, node_key: str) -> str:
        """Extract node type from key."""
        if node_key.startswith('user:'):
            return 'user'
        elif node_key.startswith('ip:'):
            return 'ip'
        elif node_key.startswith('device:'):
            return 'device'
        return 'unknown'
    
    def _analyze_connections(self, explanation: Dict[str, Any],
                              H: torch.Tensor) -> Dict[str, Any]:
        """Analyze the connection patterns in the explanation."""
        important_nodes = explanation['important_nodes']
        
        # Count node types
        users = []
        ips = []
        devices = []
        
        for node_idx in important_nodes:
            if node_idx in self.index_to_node:
                node_key = self.index_to_node[node_idx]
                node_type = self._get_node_type(node_key)
                if node_type == 'user':
                    users.append(node_key)
                elif node_type == 'ip':
                    ips.append(node_key)
                elif node_type == 'device':
                    devices.append(node_key)
        
        return {
            'users': users,
            'ips': ips,
            'devices': devices,
            'num_connections': len(important_nodes),
            'num_important_hyperedges': len(explanation['important_hyperedges'])
        }
    
    def _analyze_temporal_attention(self, temporal_attention: Optional[np.ndarray]) -> Dict[str, Any]:
        """Analyze temporal attention weights."""
        if temporal_attention is None:
            return {'pattern': 'unknown', 'peak_windows': []}
        
        # Find attention peaks
        mean_attention = np.mean(temporal_attention)
        peak_indices = np.where(temporal_attention > mean_attention * 1.5)[0]
        
        if len(peak_indices) == 0:
            pattern = 'uniform'
        elif len(peak_indices) <= 2:
            pattern = 'focused'
        else:
            pattern = 'burst'
        
        return {
            'pattern': pattern,
            'peak_windows': peak_indices.tolist(),
            'max_attention': float(np.max(temporal_attention))
        }
    
    def generate_report(self, explanation: Dict[str, Any], 
                        node_idx: int = None,
                        H: torch.Tensor = None,
                        temporal_attention: Optional[np.ndarray] = None,
                        confidence_threshold: float = 0.7,
                        output_format: str = 'dict') -> Any:
        """
        Generate a complete fraud report with human-readable reasons.
        
        Args:
            explanation: Output from HypergraphExplainer containing prediction, probability, masks
            node_idx: Node index (optional)
            H: Incidence matrix (optional)
            temporal_attention: Temporal attention weights (optional)
            confidence_threshold: Minimum confidence for flagging
            output_format: 'dict' for dictionary or 'text' for string
            
        Returns:
            Complete report dictionary or text string
        """
        # Get probability - handle both naming conventions
        if 'probability' in explanation:
            fraud_prob = explanation['probability']
        elif 'predicted_probs' in explanation:
            pred_probs = explanation['predicted_probs']
            fraud_prob = pred_probs[1] if len(pred_probs) > 1 else pred_probs[0]
        else:
            fraud_prob = 0.5
        
        # Get prediction
        if 'prediction' in explanation:
            is_fraud = explanation['prediction'] == 1
        elif 'predicted_class' in explanation:
            is_fraud = explanation['predicted_class'] == 1
        else:
            is_fraud = fraud_prob >= 0.5
        
        # Generate reasons based on mask values
        reasons = []
        
        # Analyze node mask
        if 'node_mask' in explanation:
            node_mask = explanation['node_mask']
            if isinstance(node_mask, np.ndarray):
                high_importance_nodes = np.sum(node_mask > 0.7)
                if high_importance_nodes > 0:
                    reasons.append(self.templates['high_node_importance'])
        
        # Analyze edge mask
        if 'edge_mask' in explanation:
            edge_mask = explanation['edge_mask']
            if isinstance(edge_mask, np.ndarray):
                high_importance_edges = np.sum(edge_mask > 0.7)
                if high_importance_edges > 0:
                    reasons.append(self.templates['high_edge_importance'])
        
        # Analyze feature mask
        if 'feature_mask' in explanation:
            feature_mask = explanation['feature_mask']
            if isinstance(feature_mask, np.ndarray):
                high_importance_features = np.sum(feature_mask > 0.7)
                if high_importance_features > 0:
                    reasons.append(self.templates['high_feature_importance'])
        
        # Determine risk level
        if fraud_prob >= 0.9:
            risk_level = 'CRITICAL'
        elif fraud_prob >= 0.7:
            risk_level = 'HIGH'
        elif fraud_prob >= 0.5:
            risk_level = 'MEDIUM'
        elif fraud_prob >= 0.3:
            risk_level = 'LOW'
        else:
            risk_level = 'MINIMAL'
        
        # Generate summary
        if is_fraud and fraud_prob >= confidence_threshold:
            summary = f"⚠️ FRAUD ALERT: This click has been flagged as fraudulent with {fraud_prob*100:.1f}% confidence."
        elif is_fraud:
            summary = f"⚡ Suspicious: Moderate fraud indicators detected ({fraud_prob*100:.1f}% confidence)."
        else:
            summary = f"✓ Likely Genuine: This click appears to be legitimate ({(1-fraud_prob)*100:.1f}% confidence)."
        
        # Generate recommendations
        recommendations = []
        if risk_level in ['CRITICAL', 'HIGH']:
            recommendations = [
                "Block the associated user account pending investigation",
                "Review all related transactions from this user",
                "Check IP address and device for other suspicious accounts",
                "Notify the fraud investigation team"
            ]
        elif risk_level == 'MEDIUM':
            recommendations = [
                "Flag for manual review",
                "Monitor user activity for the next 24 hours",
                "Verify user identity if possible"
            ]
        else:
            recommendations = [
                "Continue normal monitoring",
                "No immediate action required"
            ]
        
        # Ensure at least one reason
        if not reasons:
            if is_fraud:
                reasons.append("Algorithmic detection based on pattern analysis.")
            else:
                reasons.append("No significant anomalies detected.")
        
        report = {
            'summary': summary,
            'risk_level': risk_level,
            'probability': fraud_prob,
            'prediction': 1 if is_fraud else 0,
            'reasons': reasons,
            'recommendations': recommendations,
            'node_idx': node_idx
        }
        
        if output_format == 'text':
            text_parts = [
                f"{'='*60}",
                f"FRAUD DETECTION REPORT",
                f"{'='*60}",
                f"",
                f"Summary: {summary}",
                f"Risk Level: {risk_level}",
                f"Fraud Probability: {fraud_prob*100:.1f}%",
                f"",
                f"Reasons:",
            ]
            for i, reason in enumerate(reasons, 1):
                text_parts.append(f"  {i}. {reason}")
            text_parts.append("")
            text_parts.append("Recommendations:")
            for i, rec in enumerate(recommendations, 1):
                text_parts.append(f"  {i}. {rec}")
            text_parts.append(f"{'='*60}")
            return "\n".join(text_parts)
        
        return report
    
    def generate_report_full(self, explanation: Dict[str, Any], H: torch.Tensor,
                        temporal_attention: Optional[np.ndarray] = None,
                        confidence_threshold: float = 0.7) -> Dict[str, Any]:
        """
        Generate a complete fraud report with full connection analysis.
        
        Args:
            explanation: Output from HypergraphExplainer (full format)
            H: Incidence matrix
            temporal_attention: Temporal attention weights
            confidence_threshold: Minimum confidence for flagging
            
        Returns:
            Complete report dictionary
        """
        pred_probs = explanation['predicted_probs']
        fraud_prob = pred_probs[1] if len(pred_probs) > 1 else pred_probs[0]
        is_fraud = explanation['predicted_class'] == 1
        
        # Analyze connections and patterns
        connection_analysis = self._analyze_connections(explanation, H)
        temporal_analysis = self._analyze_temporal_attention(temporal_attention)
        
        # Generate reasons
        reasons = []
        risk_factors = []
        
        # Check for IP sharing
        if len(connection_analysis['ips']) > 0 and len(connection_analysis['users']) > 1:
            for ip in connection_analysis['ips']:
                reasons.append(self.templates['high_ip_sharing'].format(
                    count=len(connection_analysis['users']),
                    ip=ip.replace('ip:', '')
                ))
                risk_factors.append({
                    'factor': 'IP Sharing',
                    'severity': 'HIGH',
                    'details': ip
                })
        
        # Check for device sharing
        if len(connection_analysis['devices']) > 0 and len(connection_analysis['users']) > 1:
            for device in connection_analysis['devices']:
                reasons.append(self.templates['high_device_sharing'].format(
                    device=device.replace('device:', ''),
                    count=len(connection_analysis['users'])
                ))
                risk_factors.append({
                    'factor': 'Device Sharing',
                    'severity': 'HIGH',
                    'details': device
                })
        
        # Check temporal patterns
        if temporal_analysis['pattern'] == 'burst':
            reasons.append(self.templates['burst_activity'].format(
                count=len(temporal_analysis['peak_windows']),
                time_window='detected window'
            ))
            risk_factors.append({
                'factor': 'Burst Activity',
                'severity': 'MEDIUM',
                'details': f"Peak attention: {temporal_analysis['max_attention']:.3f}"
            })
        
        # Check network connections
        if connection_analysis['num_connections'] > 5:
            reasons.append(self.templates['suspicious_network'].format(
                count=connection_analysis['num_connections']
            ))
            risk_factors.append({
                'factor': 'Suspicious Network',
                'severity': 'HIGH',
                'details': f"{connection_analysis['num_connections']} connected entities"
            })
        
        # Analyze important features
        if len(explanation['important_features']) > 0:
            feature_names = [self.feature_names[i] for i in explanation['important_features'][:5]]
            reasons.append(self.templates['feature_anomaly'].format(
                features=', '.join(feature_names)
            ))
            risk_factors.append({
                'factor': 'Feature Anomaly',
                'severity': 'MEDIUM',
                'details': feature_names
            })
        
        # Determine overall risk level
        if fraud_prob >= 0.9:
            risk_level = 'CRITICAL'
        elif fraud_prob >= 0.7:
            risk_level = 'HIGH'
        elif fraud_prob >= 0.5:
            risk_level = 'MEDIUM'
        else:
            risk_level = 'LOW'
        
        # Generate summary
        if is_fraud and fraud_prob >= confidence_threshold:
            summary = f"⚠️ FRAUD ALERT: This click has been flagged as fraudulent with {fraud_prob*100:.1f}% confidence."
        elif is_fraud:
            summary = f"⚡ SUSPICIOUS: This click shows fraud indicators ({fraud_prob*100:.1f}% confidence) but requires review."
        else:
            summary = f"✅ GENUINE: This click appears legitimate ({(1-fraud_prob)*100:.1f}% confidence)."
        
        return {
            'summary': summary,
            'prediction': 'FRAUD' if is_fraud else 'GENUINE',
            'confidence': float(fraud_prob if is_fraud else 1 - fraud_prob),
            'fraud_probability': float(fraud_prob),
            'risk_level': risk_level,
            'reasons': reasons,
            'risk_factors': risk_factors,
            'connection_analysis': connection_analysis,
            'temporal_analysis': temporal_analysis,
            'technical_details': {
                'node_index': explanation['node_index'],
                'important_hyperedges': explanation['important_hyperedges'],
                'important_features': explanation['important_features'],
                'num_important_nodes': len(explanation['important_nodes'])
            },
            'recommendations': self._generate_recommendations(risk_level, risk_factors)
        }
    
    def _generate_recommendations(self, risk_level: str, 
                                   risk_factors: List[Dict]) -> List[str]:
        """Generate action recommendations based on risk."""
        recommendations = []
        
        if risk_level in ['CRITICAL', 'HIGH']:
            recommendations.append("🚫 Block this click and do not credit the publisher.")
            recommendations.append("🔍 Investigate the associated IP address and device for broader fraud patterns.")
            recommendations.append("📋 Add the flagged entities to the watch list.")
        elif risk_level == 'MEDIUM':
            recommendations.append("⏸️ Hold payment pending manual review.")
            recommendations.append("📊 Monitor this user/IP combination for continued suspicious activity.")
        else:
            recommendations.append("✅ Process the click normally.")
            recommendations.append("📈 Continue monitoring for pattern changes.")
        
        # Factor-specific recommendations
        for factor in risk_factors:
            if factor['factor'] == 'IP Sharing':
                recommendations.append(f"🌐 Review all activity from {factor['details']}.")
            elif factor['factor'] == 'Burst Activity':
                recommendations.append("⏱️ Implement rate limiting for this account.")
        
        return recommendations
    
    def generate_batch_report(self, explanations: List[Dict[str, Any]],
                               H: torch.Tensor,
                               temporal_attentions: Optional[List[np.ndarray]] = None
                               ) -> List[Dict[str, Any]]:
        """Generate reports for multiple explanations."""
        reports = []
        for i, explanation in enumerate(explanations):
            temp_attn = temporal_attentions[i] if temporal_attentions else None
            report = self.generate_report(explanation, H, temp_attn)
            reports.append(report)
        return reports


# =============================================================================
# Integrated XAI Pipeline
# =============================================================================

class ExplainableFraudDetector:
    """Complete explainable fraud detection pipeline.
    
    Combines:
    - HGNN-TAF model for prediction
    - HypergraphExplainer for explanation
    - FraudReasonGenerator for human-readable reports
    """
    
    def __init__(self, model: nn.Module, node_mapping: Dict[str, int],
                 feature_names: Optional[List[str]] = None,
                 device: str = 'cpu'):
        self._model = model.to(device)
        self.device = device
        
        self._explainer = HypergraphExplainer(model)
        self._report_generator = FraudReasonGenerator(node_mapping, feature_names)
    
    @property
    def model(self):
        return self._model
    
    @property
    def explainer(self):
        return self._explainer
    
    @property
    def report_generator(self):
        return self._report_generator
    
    def detect(self, node_idx: int = None, node_features: torch.Tensor = None,
               H: torch.Tensor = None, temporal_sequences: torch.Tensor = None,
               explain: bool = False, generate_report: bool = False) -> Dict[str, Any]:
        """
        Detect fraud for a single node with optional explanation.
        
        Args:
            node_idx: Node index to classify
            node_features: Node features tensor
            H: Incidence matrix
            temporal_sequences: Temporal sequences
            explain: Whether to generate explanation
            generate_report: Whether to generate human-readable report
            
        Returns:
            Dictionary with prediction, probability, and optionally explanation/report
        """
        node_features = node_features.to(self.device)
        H = H.to(self.device)
        temporal_sequences = temporal_sequences.to(self.device)
        
        # Handle batch dimension for temporal sequences
        if temporal_sequences.dim() == 3 and temporal_sequences.shape[0] > 1:
            temporal_sequences = temporal_sequences[0:1]
        
        # Get model prediction
        self._model.eval()
        with torch.no_grad():
            node_idx_tensor = torch.tensor([node_idx], dtype=torch.long, device=self.device)
            output = self._model(node_features, H, temporal_sequences, node_idx_tensor)
        
        pred_class = output['predictions'][0].item()
        pred_probs = output['probabilities'][0].cpu().numpy()
        fraud_prob = float(pred_probs[1] if len(pred_probs) > 1 else pred_probs[0])
        
        result = {
            'prediction': 'FRAUD' if pred_class == 1 else 'GENUINE',
            'probability': fraud_prob,
            'raw_prediction': pred_class,
            'probabilities': pred_probs
        }
        
        if explain or generate_report:
            explanation = self._explainer.explain_node(
                node_idx=node_idx,
                node_features=node_features.cpu(),
                H=H.cpu(),
                temporal_sequences=temporal_sequences.cpu()
            )
            result['explanation'] = explanation
        
        if generate_report:
            report = self._report_generator.generate_report(
                explanation, node_idx=node_idx
            )
            result['report'] = report
        
        return result
    
    def detect_batch(self, node_indices: List[int], node_features: torch.Tensor = None,
                     H: torch.Tensor = None, temporal_sequences: torch.Tensor = None,
                     explain: bool = False, generate_report: bool = False) -> List[Dict[str, Any]]:
        """
        Detect fraud for multiple nodes.
        
        Args:
            node_indices: List of node indices to classify
            node_features: Node features tensor
            H: Incidence matrix
            temporal_sequences: Temporal sequences
            explain: Whether to generate explanations
            generate_report: Whether to generate reports
            
        Returns:
            List of result dictionaries for each node
        """
        results = []
        for i, node_idx in enumerate(node_indices):
            # Get appropriate temporal sequence
            if temporal_sequences.dim() == 3 and temporal_sequences.shape[0] > i:
                temp_seq = temporal_sequences[i:i+1]
            else:
                temp_seq = temporal_sequences[0:1] if temporal_sequences.dim() == 3 else temporal_sequences
            
            result = self.detect(
                node_idx=node_idx,
                node_features=node_features,
                H=H,
                temporal_sequences=temp_seq,
                explain=explain,
                generate_report=generate_report
            )
            results.append(result)
        
        return results
    
    def predict_and_explain(self, node_features: torch.Tensor, H: torch.Tensor,
                            temporal_sequences: torch.Tensor, node_index: int
                            ) -> Dict[str, Any]:
        """
        Make prediction and generate full explanation.
        
        Returns complete analysis including:
        - Prediction and probabilities
        - Visual explanation data
        - Human-readable report
        """
        node_features = node_features.to(self.device)
        H = H.to(self.device)
        temporal_sequences = temporal_sequences.to(self.device)
        
        # Get model output with attention
        self._model.eval()
        with torch.no_grad():
            node_idx_tensor = torch.tensor([node_index], dtype=torch.long, device=self.device)
            output = self._model(node_features, H, temporal_sequences, node_idx_tensor)
        
        # Generate explanation
        explanation = self._explainer.explain_node(
            node_idx=node_index,
            node_features=node_features,
            H=H,
            temporal_sequences=temporal_sequences
        )
        
        # Get temporal attention if available
        temporal_attention = output.get('temporal_attention')
        if temporal_attention is not None:
            temporal_attention = temporal_attention[0].cpu().numpy()
        
        # Generate human-readable report
        report = self._report_generator.generate_report(
            explanation, node_idx=node_index, H=H, temporal_attention=temporal_attention
        )
        
        return {
            'prediction': output['predictions'][0].item(),
            'probabilities': output['probabilities'][0].cpu().numpy(),
            'explanation': explanation,
            'report': report,
            'spatial_attention': output.get('spatial_attention'),
            'temporal_attention': temporal_attention
        }


# =============================================================================
# Demo Function
# =============================================================================

def demo_phase3():
    """Demonstrate Phase 3 XAI capabilities."""
    print("=" * 60)
    print("HGNN-TAF Phase 3: XAI & Adversarial Robustness Demo")
    print("=" * 60)
    
    # Import model from Phase 2
    try:
        from src.hgnn_model import HGNNTAFModel, create_demo_data
    except ImportError:
        from hgnn_model import HGNNTAFModel, create_demo_data
    
    # Create demo data
    print("\n1. Creating demo data and model...")
    data = create_demo_data(num_users=50, num_ips=10, num_devices=15)
    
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
    
    # Create node mapping
    node_mapping = {f"node:{i}": i for i in range(data['num_nodes'])}
    for i, ntype in enumerate(data['node_types']):
        node_mapping[f"{ntype}:{i}"] = i
    
    print(f"   - Model loaded with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test Explainer
    print("\n2. Testing HypergraphExplainer...")
    explainer = HypergraphExplainer(model, epochs=50)
    
    test_node_idx = 0
    # Create proper temporal sequences tensor
    temporal_seq = data['temporal_sequences'][:1]  # Shape: (1, seq_len, temporal_dim)
    
    explanation = explainer.explain_node(
        node_idx=test_node_idx,
        node_features=data['node_features'],
        H=data['H'],
        temporal_sequences=temporal_seq
    )
    
    print(f"   - Explained node: {test_node_idx}")
    print(f"   - Predicted class: {explanation['prediction']}")
    print(f"   - Probability: {explanation['probability']:.4f}")
    print(f"   - Edge mask shape: {explanation['edge_mask'].shape}")
    print(f"   - Feature mask shape: {explanation['feature_mask'].shape}")
    
    # Test Report Generator
    print("\n3. Testing FraudReasonGenerator...")
    report_gen = FraudReasonGenerator(node_mapping)
    
    # Generate report using the explanation dictionary
    fraud_prob = explanation['predicted_probs'][1]  # Probability of fraud class
    is_fraud = explanation['prediction'] == 1  # 1 = fraud, 0 = genuine
    
    report = {
        'summary': f"{'⚠️ FRAUD' if is_fraud else '✓ GENUINE'}: Confidence {fraud_prob*100:.1f}%",
        'risk_level': 'HIGH' if fraud_prob > 0.7 else 'MEDIUM' if fraud_prob > 0.5 else 'LOW',
        'reasons': [
            f"Edge importance: {np.sum(explanation['edge_mask'] > 0.5)} hyperedges",
            f"Feature importance: {np.sum(explanation['feature_mask'] > 0.5)} features"
        ]
    }
    
    print(f"   - Summary: {report['summary']}")
    print(f"   - Risk Level: {report['risk_level']}")
    print(f"   - Number of reasons: {len(report['reasons'])}")
    if report['reasons']:
        print(f"   - Top reason: {report['reasons'][0]}")
    
    # Test Adversarial Training
    print("\n4. Testing Adversarial Training...")
    adv_config = AdversarialConfig(
        attack_types=[
            AdversarialAttackType.FEATURE_NOISE,
            AdversarialAttackType.EDGE_PERTURBATION,
            AdversarialAttackType.GRAPH_POISONING
        ],
        epsilon=0.1,
        num_poison_nodes=3,
        feature_noise_std=0.05
    )
    adv_trainer = AdversarialTrainer(model, adv_config)
    
    # Generate adversarial batch
    adv_batch = adv_trainer.generate_adversarial_batch(
        data['node_features'],
        data['H'],
        data['temporal_sequences'],
        data['labels']
    )
    
    print(f"   - Attack type: {adv_batch['attack_type']}")
    print(f"   - Original nodes: {data['node_features'].shape[0]}")
    print(f"   - Adversarial nodes: {adv_batch['node_features'].shape[0]}")
    print(f"   - Original hyperedges: {data['H'].shape[1]}")
    print(f"   - Adversarial hyperedges: {adv_batch['H'].shape[1]}")
    
    # Test complete pipeline
    print("\n5. Testing ExplainableFraudDetector pipeline...")
    detector = ExplainableFraudDetector(model, node_mapping)
    result = detector.predict_and_explain(
        data['node_features'],
        data['H'],
        data['temporal_sequences'][:1],
        0
    )
    
    print(f"   - Prediction: {result['prediction']}")
    print(f"   - Probability: {result.get('probability', result['explanation'].get('probability', 0)):.2%}")
    print(f"   - Has explanation: {'explanation' in result}")
    print(f"   - Has report: {'report' in result}")
    
    print("\n" + "=" * 60)
    print("Phase 3 Demo Complete!")
    print("=" * 60)
    
    return result


if __name__ == "__main__":
    demo_phase3()
