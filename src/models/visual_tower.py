"""
Visual Tower: Temporal Transformer Encoder.

This is the core component for processing video features.
It learns to capture temporal dynamics like:
- "Hook strength" in the opening seconds
- "Drop-off regions" where content stagnates
- "Overall temporal saliency" (which moments matter most)

Architecture (from PDF Figure 3):
- Input: X in R[T, 1536] (per-second embeddings)
- Linear Projection: 1536-d -> 512-d
- Positional Encoding
- Transformer Encoder (L layers)
- Attention Pooling -> v in R[512]
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from .components.positional_encoding import LearnedPositionalEncoding
from .components.attention_pooling import AttentionPooling


class VisualTower(nn.Module):
    """
    Temporal Transformer for learning creative dynamics from video.

    The self-attention mechanism is uniquely suited to learn patterns
    directly relevant to creative performance, capturing temporal
    relationships between different moments in the video.
    """

    def __init__(
        self,
        input_dim: int = 1536,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 300,
        feedforward_dim: Optional[int] = None,
    ):
        """
        Initialize the Visual Tower.

        Args:
            input_dim: Dimension of input features (1536 for VideoMAE)
            hidden_dim: Hidden dimension for transformer (512)
            num_layers: Number of transformer layers (4)
            num_heads: Number of attention heads (8)
            dropout: Dropout probability
            max_seq_len: Maximum sequence length in seconds
            feedforward_dim: Feedforward dimension (default: 4 * hidden_dim)
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        feedforward_dim = feedforward_dim or (hidden_dim * 4)

        # Linear projection: 1536-d -> 512-d
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Learned positional encoding
        self.positional_encoding = LearnedPositionalEncoding(
            d_model=hidden_dim,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN for better training stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        # Attention pooling to get global representation
        self.attention_pool = AttentionPooling(
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        # Layer norm for output
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process video features through the temporal transformer.

        Args:
            x: Per-second video embeddings [batch, seq_len, 1536]
            mask: Padding mask [batch, seq_len], True for masked positions

        Returns:
            Tuple of:
                - v: Global video embedding [batch, 512]
                - attention_weights: Temporal attention weights [batch, seq_len]
        """
        # Project to hidden dimension
        h = self.input_projection(x)  # [B, T, 512]

        # Add positional encoding
        h = self.positional_encoding(h)  # [B, T, 512]

        # Transformer encoding
        # Note: PyTorch TransformerEncoder expects mask where True = ignored
        z = self.transformer(h, src_key_padding_mask=mask)  # [B, T, 512]

        # Attention pooling to get global representation
        v, attention_weights = self.attention_pool(z, mask)  # [B, 512], [B, T]

        # Final layer norm
        v = self.output_norm(v)

        return v, attention_weights

    def get_temporal_features(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Get per-timestep features without pooling.

        Useful for detailed temporal analysis.

        Args:
            x: Per-second video embeddings [batch, seq_len, 1536]
            mask: Padding mask [batch, seq_len]

        Returns:
            Per-timestep features [batch, seq_len, 512]
        """
        h = self.input_projection(x)
        h = self.positional_encoding(h)
        z = self.transformer(h, src_key_padding_mask=mask)
        return z


class VisualTowerWithIntermediates(VisualTower):
    """
    Visual Tower that also returns intermediate layer outputs.

    Useful for analysis and debugging.
    """

    def forward_with_intermediates(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Forward pass with intermediate outputs.

        Returns:
            Tuple of:
                - v: Global video embedding
                - attention_weights: Pooling attention
                - intermediates: Dict with layer outputs
        """
        intermediates = {}

        # Input projection
        h = self.input_projection(x)
        intermediates["after_projection"] = h.clone()

        # Positional encoding
        h = self.positional_encoding(h)
        intermediates["after_pos_encoding"] = h.clone()

        # Transformer layers (manually iterate for intermediates)
        for i, layer in enumerate(self.transformer.layers):
            h = layer(h, src_key_padding_mask=mask)
            intermediates[f"after_layer_{i}"] = h.clone()

        # Attention pooling
        v, attention_weights = self.attention_pool(h, mask)
        v = self.output_norm(v)

        intermediates["pooled"] = v.clone()
        intermediates["attention_weights"] = attention_weights.clone()

        return v, attention_weights, intermediates
