"""
HGNN-TAF Phase 2: Hybrid Learning Engine & Feature Fusion

This module implements the core deep learning architecture combining:
- Temporal Stream: GRU-based sequential behavior analysis
- Spatial Stream: Hypergraph Neural Network for relationship learning
- Dual Attention: Graph attention + Temporal attention
- Feature Fusion: Concatenation + FC classifier for fraud detection
"""
from __future__ import annotations

import math
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse


# =============================================================================
# Hypergraph Convolution Layer (Spatial Stream)
# =============================================================================

class HypergraphConv(nn.Module):
    """Hypergraph Convolution Layer using incidence matrix H.
    
    Implements the hypergraph convolution operation:
    X' = D_v^(-1/2) @ H @ W @ D_e^(-1) @ H^T @ D_v^(-1/2) @ X @ Theta
    
    Where:
    - H: Incidence matrix (num_nodes x num_hyperedges)
    - D_v: Diagonal node degree matrix
    - D_e: Diagonal hyperedge degree matrix  
    - W: Hyperedge weight matrix (optional)
    - Theta: Learnable parameters
    """
    
    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Learnable weight matrix
        self.weight = nn.Parameter(torch.Tensor(in_channels, out_channels))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
            
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features (num_nodes, in_channels)
            H: Incidence matrix (num_nodes, num_hyperedges) - dense or sparse
            
        Returns:
            Updated node features (num_nodes, out_channels)
        """
        num_nodes = x.size(0)
        
        # Compute degree matrices
        # D_v[i,i] = sum of H[i,:] (node degree)
        # D_e[j,j] = sum of H[:,j] (hyperedge degree)
        
        if H.is_sparse:
            H_dense = H.to_dense()
        else:
            H_dense = H
            
        D_v = torch.sum(H_dense, dim=1)  # (num_nodes,)
        D_e = torch.sum(H_dense, dim=0)  # (num_hyperedges,)
        
        # Avoid division by zero
        D_v = torch.clamp(D_v, min=1e-6)
        D_e = torch.clamp(D_e, min=1e-6)
        
        # D_v^(-1/2) and D_e^(-1)
        D_v_inv_sqrt = torch.pow(D_v, -0.5)
        D_e_inv = torch.pow(D_e, -1.0)
        
        # Hypergraph convolution: D_v^(-1/2) @ H @ D_e^(-1) @ H^T @ D_v^(-1/2) @ X
        # Step 1: X_scaled = D_v^(-1/2) * X
        x_scaled = D_v_inv_sqrt.unsqueeze(1) * x
        
        # Step 2: Aggregate to hyperedges: H^T @ X_scaled
        hyperedge_features = torch.mm(H_dense.t(), x_scaled)
        
        # Step 3: Scale by hyperedge degree: D_e^(-1) @ hyperedge_features
        hyperedge_features = D_e_inv.unsqueeze(1) * hyperedge_features
        
        # Step 4: Distribute back to nodes: H @ hyperedge_features
        node_features = torch.mm(H_dense, hyperedge_features)
        
        # Step 5: Scale by node degree: D_v^(-1/2) @ node_features
        node_features = D_v_inv_sqrt.unsqueeze(1) * node_features
        
        # Step 6: Apply learnable transformation
        out = torch.mm(node_features, self.weight)
        
        if self.bias is not None:
            out = out + self.bias
            
        return out


# =============================================================================
# Graph Attention Layer for Node Importance
# =============================================================================

class GraphAttention(nn.Module):
    """Graph Attention mechanism to weigh node importance in hypergraph.
    
    Learns attention weights between nodes connected via hyperedges.
    """
    
    def __init__(self, in_channels: int, out_channels: int, heads: int = 4, 
                 dropout: float = 0.1, concat: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        
        # Linear transformation for each head
        self.W = nn.Linear(in_channels, heads * out_channels, bias=False)
        
        # Attention parameters
        self.a_src = nn.Parameter(torch.Tensor(heads, out_channels))
        self.a_dst = nn.Parameter(torch.Tensor(heads, out_channels))
        
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout_layer = nn.Dropout(dropout)
        
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        
    def forward(self, x: torch.Tensor, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Node features (num_nodes, in_channels)
            H: Incidence matrix (num_nodes, num_hyperedges)
            
        Returns:
            out: Attended node features
            attention_weights: Attention scores for interpretability
        """
        num_nodes = x.size(0)
        
        # Transform features: (num_nodes, heads * out_channels)
        h = self.W(x).view(num_nodes, self.heads, self.out_channels)
        
        # Compute attention scores
        # a_src * h for source, a_dst * h for destination
        e_src = (h * self.a_src).sum(dim=-1)  # (num_nodes, heads)
        e_dst = (h * self.a_dst).sum(dim=-1)  # (num_nodes, heads)
        
        if H.is_sparse:
            H_dense = H.to_dense()
        else:
            H_dense = H
            
        # Create adjacency from hypergraph: A = H @ H^T - diag
        A = torch.mm(H_dense, H_dense.t())
        A = A - torch.diag(torch.diag(A))  # Remove self-loops
        A = (A > 0).float()  # Binary adjacency
        
        # Compute pairwise attention
        attention = e_src.unsqueeze(1) + e_dst.unsqueeze(0)  # (num_nodes, num_nodes, heads)
        attention = self.leaky_relu(attention)
        
        # Mask non-connected nodes
        mask = (A == 0).unsqueeze(-1).expand_as(attention)
        attention = attention.masked_fill(mask, float('-inf'))
        
        # Softmax over neighbors
        attention = F.softmax(attention, dim=1)
        attention = attention.masked_fill(mask, 0.0)
        attention = self.dropout_layer(attention)
        
        # Apply attention: aggregate neighbor features
        # h: (num_nodes, heads, out_channels)
        # attention: (num_nodes, num_nodes, heads)
        out = torch.einsum('ijh,jhc->ihc', attention, h)
        
        if self.concat:
            out = out.reshape(num_nodes, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)
            
        # Store attention for interpretability
        attention_weights = attention.mean(dim=-1)  # Average over heads
        
        return out, attention_weights


# =============================================================================
# Temporal Attention Layer
# =============================================================================

class TemporalAttention(nn.Module):
    """Temporal Attention to highlight suspicious time windows.
    
    Learns to weight different time steps in the click sequence.
    """
    
    def __init__(self, hidden_size: int, attention_size: int = 64):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, attention_size),
            nn.Tanh(),
            nn.Linear(attention_size, 1, bias=False)
        )
        
    def forward(self, lstm_outputs: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lstm_outputs: (batch_size, seq_len, hidden_size)
            mask: Optional (batch_size, seq_len) - 1 for valid, 0 for padding
            
        Returns:
            context: Weighted sum of outputs (batch_size, hidden_size)
            attention_weights: (batch_size, seq_len)
        """
        # Compute attention scores
        scores = self.attention(lstm_outputs).squeeze(-1)  # (batch_size, seq_len)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
        attention_weights = F.softmax(scores, dim=1)
        
        # Weighted sum
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_outputs).squeeze(1)
        
        return context, attention_weights


# =============================================================================
# Temporal Stream (GRU-based)
# =============================================================================

class TemporalStream(nn.Module):
    """Temporal Stream using GRU for sequential click behavior analysis.
    
    Processes time-ordered click sequences to capture temporal patterns.
    """
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2,
                 dropout: float = 0.2, bidirectional: bool = True,
                 use_attention: bool = True):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        
        # GRU layer
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Output dimension after GRU
        self.output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # Temporal attention
        if use_attention:
            self.temporal_attention = TemporalAttention(self.output_size)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(self.output_size)
        
    def forward(self, x: torch.Tensor, 
                lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Click sequence features (batch_size, seq_len, input_size)
            lengths: Actual sequence lengths for packed sequences
            
        Returns:
            temporal_embedding: (batch_size, output_size)
            attention_weights: (batch_size, seq_len) or None
        """
        batch_size, seq_len, _ = x.size()
        
        # Pack sequences if lengths provided (for variable length)
        if lengths is not None:
            x_packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            output_packed, hidden = self.gru(x_packed)
            outputs, _ = nn.utils.rnn.pad_packed_sequence(
                output_packed, batch_first=True, total_length=seq_len
            )
            
            # Create mask for attention
            mask = torch.arange(seq_len, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        else:
            outputs, hidden = self.gru(x)
            mask = None
            
        # Apply temporal attention or use last hidden state
        if self.use_attention:
            temporal_embedding, attention_weights = self.temporal_attention(outputs, mask)
        else:
            # Use last hidden state (concatenate forward and backward if bidirectional)
            if self.bidirectional:
                temporal_embedding = torch.cat([hidden[-2], hidden[-1]], dim=1)
            else:
                temporal_embedding = hidden[-1]
            attention_weights = None
            
        # Layer normalization
        temporal_embedding = self.layer_norm(temporal_embedding)
        
        return temporal_embedding, attention_weights


# =============================================================================
# Spatial Stream (HGNN-based)
# =============================================================================

class SpatialStream(nn.Module):
    """Spatial Stream using Hypergraph Neural Network.
    
    Learns high-order relationships from the hypergraph structure.
    """
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int,
                 num_layers: int = 2, dropout: float = 0.2,
                 use_attention: bool = True, attention_heads: int = 4):
        super().__init__()
        
        self.num_layers = num_layers
        self.use_attention = use_attention
        
        # Build HGNN layers
        self.hgnn_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        # First layer
        self.hgnn_layers.append(HypergraphConv(input_size, hidden_size))
        self.norms.append(nn.LayerNorm(hidden_size))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.hgnn_layers.append(HypergraphConv(hidden_size, hidden_size))
            self.norms.append(nn.LayerNorm(hidden_size))
            
        # Last layer
        if num_layers > 1:
            self.hgnn_layers.append(HypergraphConv(hidden_size, output_size))
            self.norms.append(nn.LayerNorm(output_size))
        
        # Graph attention for node importance
        if use_attention:
            att_input = output_size if num_layers > 1 else hidden_size
            self.graph_attention = GraphAttention(
                att_input, output_size // attention_heads,
                heads=attention_heads, dropout=dropout
            )
            self.output_size = output_size
        else:
            self.output_size = output_size if num_layers > 1 else hidden_size
            
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ELU()
        
    def forward(self, x: torch.Tensor, H: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Node features (num_nodes, input_size)
            H: Incidence matrix (num_nodes, num_hyperedges)
            
        Returns:
            node_embeddings: (num_nodes, output_size)
            attention_weights: (num_nodes, num_nodes) or None
        """
        # Pass through HGNN layers
        for i, (layer, norm) in enumerate(zip(self.hgnn_layers, self.norms)):
            x_new = layer(x, H)
            x_new = norm(x_new)
            x_new = self.activation(x_new)
            x_new = self.dropout(x_new)
            
            # Residual connection if dimensions match
            if x.size(-1) == x_new.size(-1):
                x = x + x_new
            else:
                x = x_new
                
        # Apply graph attention if enabled
        if self.use_attention:
            x, attention_weights = self.graph_attention(x, H)
        else:
            attention_weights = None
            
        return x, attention_weights


# =============================================================================
# Feature Fusion & Classifier
# =============================================================================

class FeatureFusion(nn.Module):
    """Feature Fusion module combining spatial and temporal embeddings.
    
    Concatenates embeddings and applies FC layers for classification.
    """
    
    def __init__(self, spatial_size: int, temporal_size: int, 
                 hidden_size: int = 128, num_classes: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        
        fusion_size = spatial_size + temporal_size
        
        self.fusion_net = nn.Sequential(
            nn.Linear(fusion_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
    def forward(self, spatial_embedding: torch.Tensor, 
                temporal_embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spatial_embedding: From HGNN (batch_size, spatial_size)
            temporal_embedding: From GRU (batch_size, temporal_size)
            
        Returns:
            logits: Classification logits (batch_size, num_classes)
        """
        # Concatenate embeddings
        fused = torch.cat([spatial_embedding, temporal_embedding], dim=-1)
        
        # Pass through FC layers
        logits = self.fusion_net(fused)
        
        return logits


# =============================================================================
# Main HGNN-TAF Model
# =============================================================================

class HGNNTAFModel(nn.Module):
    """HGNN-TAF: Hypergraph Neural Network with Temporal Attention Fusion.
    
    Complete model for click fraud detection combining:
    - Spatial learning via Hypergraph Neural Networks
    - Temporal learning via GRU with attention
    - Dual attention mechanisms
    - Feature fusion for final classification
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: Model configuration dictionary with keys:
                - node_feature_size: Input feature dimension per node
                - temporal_feature_size: Input feature dimension for temporal sequences
                - hidden_size: Hidden layer dimension
                - num_hgnn_layers: Number of HGNN layers
                - num_gru_layers: Number of GRU layers
                - attention_heads: Number of attention heads
                - dropout: Dropout probability
                - num_classes: Number of output classes (default 2: genuine/fraud)
        """
        super().__init__()
        
        self.config = config
        
        # Extract config
        node_feat_size = config.get('node_feature_size', 64)
        temporal_feat_size = config.get('temporal_feature_size', 32)
        hidden_size = config.get('hidden_size', 128)
        num_hgnn_layers = config.get('num_hgnn_layers', 2)
        num_gru_layers = config.get('num_gru_layers', 2)
        attention_heads = config.get('attention_heads', 4)
        dropout = config.get('dropout', 0.2)
        num_classes = config.get('num_classes', 2)
        
        # Spatial Stream (HGNN)
        self.spatial_stream = SpatialStream(
            input_size=node_feat_size,
            hidden_size=hidden_size,
            output_size=hidden_size,
            num_layers=num_hgnn_layers,
            dropout=dropout,
            use_attention=True,
            attention_heads=attention_heads
        )
        
        # Temporal Stream (GRU)
        self.temporal_stream = TemporalStream(
            input_size=temporal_feat_size,
            hidden_size=hidden_size // 2,  # Will be doubled if bidirectional
            num_layers=num_gru_layers,
            dropout=dropout,
            bidirectional=True,
            use_attention=True
        )
        
        # Feature Fusion & Classifier
        spatial_out_size = hidden_size  # From HGNN with attention
        temporal_out_size = hidden_size  # From bidirectional GRU
        
        self.fusion = FeatureFusion(
            spatial_size=spatial_out_size,
            temporal_size=temporal_out_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            dropout=dropout
        )
        
    def forward(self, node_features: torch.Tensor, H: torch.Tensor,
                temporal_sequences: torch.Tensor, 
                node_indices: torch.Tensor,
                seq_lengths: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass for fraud detection.
        
        Args:
            node_features: (num_nodes, node_feature_size) - Features for all nodes
            H: (num_nodes, num_hyperedges) - Incidence matrix
            temporal_sequences: (batch_size, seq_len, temporal_feature_size) - Click sequences
            node_indices: (batch_size,) - Node indices corresponding to each sequence
            seq_lengths: Optional (batch_size,) - Actual sequence lengths
            
        Returns:
            Dictionary with:
                - logits: (batch_size, num_classes)
                - probabilities: (batch_size, num_classes)
                - predictions: (batch_size,)
                - spatial_attention: Node attention weights
                - temporal_attention: Temporal attention weights
        """
        # Spatial Stream: Get node embeddings via HGNN
        node_embeddings, spatial_attention = self.spatial_stream(node_features, H)
        
        # Select embeddings for nodes in the batch
        batch_spatial = node_embeddings[node_indices]  # (batch_size, spatial_size)
        
        # Temporal Stream: Process click sequences
        temporal_embedding, temporal_attention = self.temporal_stream(
            temporal_sequences, seq_lengths
        )
        
        # Feature Fusion & Classification
        logits = self.fusion(batch_spatial, temporal_embedding)
        probabilities = F.softmax(logits, dim=-1)
        predictions = torch.argmax(probabilities, dim=-1)
        
        return {
            'logits': logits,
            'probabilities': probabilities,
            'predictions': predictions,
            'spatial_attention': spatial_attention,
            'temporal_attention': temporal_attention,
            'spatial_embeddings': batch_spatial,
            'temporal_embeddings': temporal_embedding
        }
    
    def predict(self, node_features: torch.Tensor, H: torch.Tensor,
                temporal_sequences: torch.Tensor,
                node_indices: torch.Tensor,
                seq_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Convenience method for inference."""
        self.eval()
        with torch.no_grad():
            output = self.forward(node_features, H, temporal_sequences, 
                                  node_indices, seq_lengths)
        return output['predictions']


# =============================================================================
# Feature Extractor for Phase 1 Data
# =============================================================================

class ClickFeatureExtractor:
    """Extracts features from raw click data for the HGNN-TAF model.
    
    Converts Phase 1 outputs into model-ready tensors.
    """
    
    def __init__(self, node_feature_size: int = 64, temporal_feature_size: int = 32):
        self.node_feature_size = node_feature_size
        self.temporal_feature_size = temporal_feature_size
        
    def create_node_features(self, num_nodes: int, node_types: List[str],
                             node_metadata: Optional[Dict] = None) -> torch.Tensor:
        """Create initial node features.
        
        Args:
            num_nodes: Number of nodes
            node_types: List of node type prefixes ('user', 'ip', 'device')
            node_metadata: Optional additional features per node
            
        Returns:
            Node feature tensor (num_nodes, node_feature_size)
        """
        # Create type embeddings (one-hot for user/ip/device)
        type_embedding = torch.zeros(num_nodes, 3)
        for i, ntype in enumerate(node_types):
            if 'user' in ntype:
                type_embedding[i, 0] = 1
            elif 'ip' in ntype:
                type_embedding[i, 1] = 1
            elif 'device' in ntype:
                type_embedding[i, 2] = 1
                
        # Random initialization for remaining features (to be learned)
        remaining_size = self.node_feature_size - 3
        if remaining_size > 0:
            learnable_features = torch.randn(num_nodes, remaining_size) * 0.1
            features = torch.cat([type_embedding, learnable_features], dim=-1)
        else:
            features = type_embedding[:, :self.node_feature_size]
            
        return features
    
    def create_temporal_features(self, click_sequence: List[Dict],
                                 max_seq_len: int = 50) -> Tuple[torch.Tensor, int]:
        """Create temporal features from a sequence of clicks.
        
        Args:
            click_sequence: List of click dictionaries with timestamp, ad_id, etc.
            max_seq_len: Maximum sequence length (pad/truncate)
            
        Returns:
            Temporal feature tensor (seq_len, temporal_feature_size)
            Actual sequence length
        """
        seq_len = min(len(click_sequence), max_seq_len)
        features = torch.zeros(max_seq_len, self.temporal_feature_size)
        
        for i, click in enumerate(click_sequence[:max_seq_len]):
            # Extract temporal features (customize based on available data)
            # Time-based features
            if 'hour' in click:
                features[i, 0] = click['hour'] / 24.0  # Normalized hour
            if 'minute' in click:
                features[i, 1] = click['minute'] / 60.0
            if 'day_of_week' in click:
                features[i, 2] = click['day_of_week'] / 7.0
                
            # Time delta features (time since last click)
            if 'time_delta' in click:
                features[i, 3] = min(click['time_delta'] / 3600, 1.0)  # Capped at 1 hour
                
            # Additional features can be added here
            # Random features for remaining dimensions (placeholder)
            remaining = self.temporal_feature_size - 4
            if remaining > 0:
                features[i, 4:4+remaining] = torch.randn(remaining) * 0.1
                
        return features, seq_len
    
    def scipy_to_torch(self, H_scipy: sparse.csr_matrix) -> torch.Tensor:
        """Convert scipy sparse matrix to PyTorch tensor."""
        H_coo = H_scipy.tocoo()
        indices = torch.tensor(np.vstack([H_coo.row, H_coo.col]), dtype=torch.long)
        values = torch.tensor(H_coo.data, dtype=torch.float32)
        shape = torch.Size(H_coo.shape)
        
        return torch.sparse_coo_tensor(indices, values, shape).to_dense()


# =============================================================================
# Training Utilities
# =============================================================================

class FraudDetectionTrainer:
    """Training utilities for HGNN-TAF model."""
    
    def __init__(self, model: HGNNTAFModel, device: str = 'cpu',
                 learning_rate: float = 1e-3, weight_decay: float = 1e-4):
        self.model = model.to(device)
        self.device = device
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        
        # Weighted loss for imbalanced fraud detection
        self.criterion = nn.CrossEntropyLoss()
        
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step."""
        self.model.train()
        
        # Move data to device
        node_features = batch['node_features'].to(self.device)
        H = batch['H'].to(self.device)
        temporal_sequences = batch['temporal_sequences'].to(self.device)
        node_indices = batch['node_indices'].to(self.device)
        labels = batch['labels'].to(self.device)
        seq_lengths = batch.get('seq_lengths')
        if seq_lengths is not None:
            seq_lengths = seq_lengths.to(self.device)
            
        # Forward pass
        self.optimizer.zero_grad()
        output = self.model(node_features, H, temporal_sequences, node_indices, seq_lengths)
        
        # Compute loss
        loss = self.criterion(output['logits'], labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Compute accuracy
        accuracy = (output['predictions'] == labels).float().mean().item()
        
        return {
            'loss': loss.item(),
            'accuracy': accuracy
        }
    
    @torch.no_grad()
    def evaluate(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Evaluation step."""
        self.model.eval()
        
        node_features = batch['node_features'].to(self.device)
        H = batch['H'].to(self.device)
        temporal_sequences = batch['temporal_sequences'].to(self.device)
        node_indices = batch['node_indices'].to(self.device)
        labels = batch['labels'].to(self.device)
        seq_lengths = batch.get('seq_lengths')
        if seq_lengths is not None:
            seq_lengths = seq_lengths.to(self.device)
            
        output = self.model(node_features, H, temporal_sequences, node_indices, seq_lengths)
        
        loss = self.criterion(output['logits'], labels)
        accuracy = (output['predictions'] == labels).float().mean().item()
        
        # Calculate precision, recall, F1 for fraud class (class 1)
        preds = output['predictions']
        tp = ((preds == 1) & (labels == 1)).sum().float()
        fp = ((preds == 1) & (labels == 0)).sum().float()
        fn = ((preds == 0) & (labels == 1)).sum().float()
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        return {
            'loss': loss.item(),
            'accuracy': accuracy,
            'precision': precision.item(),
            'recall': recall.item(),
            'f1': f1.item()
        }


# =============================================================================
# Demo / Test Functions
# =============================================================================

def create_demo_data(num_users: int = 100, num_ips: int = 20, num_devices: int = 30,
                     num_clicks: int = 500, fraud_ratio: float = 0.1) -> Dict[str, Any]:
    """Create synthetic demo data for testing the model."""
    
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Total nodes
    num_nodes = num_users + num_ips + num_devices
    
    # Create random incidence matrix (simplified)
    num_hyperedges = num_clicks + 10  # Session edges + some attribute edges
    H = torch.zeros(num_nodes, num_hyperedges)
    
    # Create session hyperedges (user, ip, device triplets)
    for he_idx in range(num_clicks):
        user_idx = np.random.randint(0, num_users)
        ip_idx = num_users + np.random.randint(0, num_ips)
        device_idx = num_users + num_ips + np.random.randint(0, num_devices)
        H[user_idx, he_idx] = 1
        H[ip_idx, he_idx] = 1
        H[device_idx, he_idx] = 1
    
    # Create attribute hyperedges (users sharing IP)
    for he_idx in range(num_clicks, num_hyperedges):
        num_shared = np.random.randint(2, 5)
        users = np.random.choice(num_users, num_shared, replace=False)
        for u in users:
            H[u, he_idx] = 1
    
    # Node types
    node_types = (['user'] * num_users + ['ip'] * num_ips + ['device'] * num_devices)
    
    # Node features
    node_features = torch.randn(num_nodes, 64)
    
    # Temporal sequences (batch of users)
    batch_size = 32
    seq_len = 20
    temporal_sequences = torch.randn(batch_size, seq_len, 32)
    
    # Random user indices for the batch
    node_indices = torch.randint(0, num_users, (batch_size,))
    
    # Labels (0: genuine, 1: fraud)
    num_fraud = int(batch_size * fraud_ratio)
    labels = torch.zeros(batch_size, dtype=torch.long)
    labels[:num_fraud] = 1
    labels = labels[torch.randperm(batch_size)]
    
    return {
        'node_features': node_features,
        'H': H,
        'temporal_sequences': temporal_sequences,
        'node_indices': node_indices,
        'labels': labels,
        'node_types': node_types,
        'num_nodes': num_nodes,
        'num_hyperedges': num_hyperedges
    }


def demo():
    """Run a demo of the HGNN-TAF model."""
    print("=" * 60)
    print("HGNN-TAF Phase 2: Hybrid Learning Engine Demo")
    print("=" * 60)
    
    # Create demo data
    print("\n1. Creating synthetic demo data...")
    data = create_demo_data()
    print(f"   - Nodes: {data['num_nodes']}")
    print(f"   - Hyperedges: {data['num_hyperedges']}")
    print(f"   - Batch size: {data['labels'].size(0)}")
    
    # Configure model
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
    
    print("\n2. Initializing HGNN-TAF model...")
    model = HGNNTAFModel(config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    
    # Forward pass
    print("\n3. Running forward pass...")
    model.eval()
    with torch.no_grad():
        output = model(
            data['node_features'],
            data['H'],
            data['temporal_sequences'],
            data['node_indices']
        )
    
    print(f"   - Logits shape: {output['logits'].shape}")
    print(f"   - Predictions: {output['predictions'][:10].tolist()}...")
    print(f"   - Probabilities (first 3):")
    for i in range(3):
        probs = output['probabilities'][i].tolist()
        print(f"     Sample {i}: Genuine={probs[0]:.3f}, Fraud={probs[1]:.3f}")
    
    # Training demo
    print("\n4. Training demo (3 epochs)...")
    trainer = FraudDetectionTrainer(model, device='cpu', learning_rate=1e-3)
    
    for epoch in range(3):
        metrics = trainer.train_step(data)
        print(f"   Epoch {epoch+1}: Loss={metrics['loss']:.4f}, Accuracy={metrics['accuracy']:.4f}")
    
    # Evaluation
    print("\n5. Final evaluation...")
    eval_metrics = trainer.evaluate(data)
    print(f"   - Loss: {eval_metrics['loss']:.4f}")
    print(f"   - Accuracy: {eval_metrics['accuracy']:.4f}")
    print(f"   - Precision: {eval_metrics['precision']:.4f}")
    print(f"   - Recall: {eval_metrics['recall']:.4f}")
    print(f"   - F1 Score: {eval_metrics['f1']:.4f}")
    
    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)
    
    return model, data, output


if __name__ == "__main__":
    demo()
