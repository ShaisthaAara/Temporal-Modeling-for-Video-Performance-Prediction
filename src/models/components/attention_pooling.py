"""
Attention Pooling for aggregating temporal sequences.

Learns to attend to important timesteps when creating
a global video representation, providing interpretability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class AttentionPooling(nn.Module):
    """
    Attention-based pooling to aggregate a sequence into a single vector.

    This learns which timesteps are most important for prediction,
    providing interpretability via attention weights.

    Key insight from the PDF: "High attention early on indicates
    a strong, effective hook. Rapid decay suggests pacing failure."
    """

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.1,
    ):
        """
        Initialize attention pooling.

        Args:
            hidden_dim: Dimension of input features
            dropout: Dropout probability
        """
        super().__init__()
        self.hidden_dim = hidden_dim

        # Query vector for attention (learnable)
        self.query = nn.Parameter(torch.randn(hidden_dim))

        # Project keys from input
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)

        # Project values from input
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)

        # Scaling factor for dot product attention
        self.scale = hidden_dim ** 0.5

        # Initialize
        nn.init.xavier_uniform_(self.key_proj.weight)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.normal_(self.query, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pool sequence using attention.

        Args:
            x: Input sequence [batch, seq_len, hidden_dim]
            mask: Padding mask [batch, seq_len], True for masked positions

        Returns:
            Tuple of:
                - pooled: Global representation [batch, hidden_dim]
                - attention_weights: Attention over timesteps [batch, seq_len]
        """
        batch_size, seq_len, _ = x.shape

        # Project to keys and values
        keys = self.key_proj(x)  # [B, T, H]
        values = self.value_proj(x)  # [B, T, H]

        # Compute attention scores: query dot keys
        # query: [H], keys: [B, T, H] -> scores: [B, T]
        query = self.query.unsqueeze(0).unsqueeze(1)  # [1, 1, H]
        scores = torch.sum(query * keys, dim=-1) / self.scale  # [B, T]

        # Apply mask (set masked positions to -inf before softmax)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        # Softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)  # [B, T]

        # Handle all-masked sequences (avoid NaN)
        attention_weights = torch.nan_to_num(attention_weights, nan=0.0)

        attention_weights = self.dropout(attention_weights)

        # Weighted sum of values
        # attention_weights: [B, T], values: [B, T, H] -> pooled: [B, H]
        pooled = torch.einsum("bt,bth->bh", attention_weights, values)

        return pooled, attention_weights


class MultiHeadAttentionPooling(nn.Module):
    """
    Multi-head version of attention pooling.

    Uses multiple attention heads to capture different aspects
    of temporal importance.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        """
        Initialize multi-head attention pooling.

        Args:
            hidden_dim: Dimension of input features
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        # Query vectors for each head
        self.queries = nn.Parameter(torch.randn(num_heads, self.head_dim))

        # Project keys and values
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** 0.5

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.key_proj.weight)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.normal_(self.queries, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pool sequence using multi-head attention.

        Args:
            x: Input sequence [batch, seq_len, hidden_dim]
            mask: Padding mask [batch, seq_len]

        Returns:
            Tuple of:
                - pooled: Global representation [batch, hidden_dim]
                - attention_weights: Averaged attention [batch, seq_len]
        """
        batch_size, seq_len, _ = x.shape

        # Project to keys and values
        keys = self.key_proj(x)  # [B, T, H]
        values = self.value_proj(x)  # [B, T, H]

        # Reshape for multi-head: [B, T, num_heads, head_dim]
        keys = keys.view(batch_size, seq_len, self.num_heads, self.head_dim)
        values = values.view(batch_size, seq_len, self.num_heads, self.head_dim)

        # Transpose: [B, num_heads, T, head_dim]
        keys = keys.permute(0, 2, 1, 3)
        values = values.permute(0, 2, 1, 3)

        # queries: [num_heads, head_dim] -> [1, num_heads, 1, head_dim]
        queries = self.queries.unsqueeze(0).unsqueeze(2)

        # Attention scores: [B, num_heads, T]
        scores = torch.sum(queries * keys, dim=-1) / self.scale

        # Apply mask
        if mask is not None:
            mask = mask.unsqueeze(1)  # [B, 1, T]
            scores = scores.masked_fill(mask, float("-inf"))

        # Softmax
        attention_weights = F.softmax(scores, dim=-1)  # [B, num_heads, T]
        attention_weights = torch.nan_to_num(attention_weights, nan=0.0)
        attention_weights = self.dropout(attention_weights)

        # Weighted sum: [B, num_heads, head_dim]
        pooled = torch.einsum("bht,bhtd->bhd", attention_weights, values)

        # Reshape and project: [B, hidden_dim]
        pooled = pooled.reshape(batch_size, self.hidden_dim)
        pooled = self.output_proj(pooled)

        # Average attention weights across heads for interpretability
        avg_attention = attention_weights.mean(dim=1)  # [B, T]

        return pooled, avg_attention
