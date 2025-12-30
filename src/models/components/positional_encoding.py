"""
Positional Encoding for Temporal Transformer.

Provides both learned and sinusoidal position encodings
for encoding temporal position in video sequences.
"""

import torch
import torch.nn as nn
import math
from typing import Optional


class LearnedPositionalEncoding(nn.Module):
    """
    Learned positional encoding for temporal sequences.

    Each position has a learnable embedding that is added
    to the input features.
    """

    def __init__(
        self,
        d_model: int,
        max_seq_len: int = 300,
        dropout: float = 0.1,
    ):
        """
        Initialize learned positional encoding.

        Args:
            d_model: Dimension of the model (embedding size)
            max_seq_len: Maximum sequence length to support
            dropout: Dropout probability
        """
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Learnable position embeddings
        self.position_embeddings = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(p=dropout)

        # Initialize with small values
        nn.init.normal_(self.position_embeddings.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: Input tensor of shape [batch, seq_len, d_model]

        Returns:
            Tensor with positional encoding added [batch, seq_len, d_model]
        """
        batch_size, seq_len, _ = x.shape

        # Create position indices
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        positions = positions.expand(batch_size, -1)

        # Get positional embeddings
        pos_embeddings = self.position_embeddings(positions)

        # Add to input
        x = x + pos_embeddings
        x = self.dropout(x)

        return x


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from "Attention Is All You Need".

    Uses fixed sine and cosine functions of different frequencies
    to encode position information.
    """

    def __init__(
        self,
        d_model: int,
        max_seq_len: int = 300,
        dropout: float = 0.1,
    ):
        """
        Initialize sinusoidal positional encoding.

        Args:
            d_model: Dimension of the model
            max_seq_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)

        # Create sinusoidal encoding matrix
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer (not a parameter, but saved with model)
        pe = pe.unsqueeze(0)  # [1, max_seq_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: Input tensor of shape [batch, seq_len, d_model]

        Returns:
            Tensor with positional encoding added
        """
        seq_len = x.shape[1]
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class RelativePositionalEncoding(nn.Module):
    """
    Relative positional encoding for modeling temporal distances.

    Useful for video where relative timing between events
    matters more than absolute position.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int = 300,
    ):
        """
        Initialize relative positional encoding.

        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Relative position embeddings (2 * max_len - 1 for all relative distances)
        num_relative_positions = 2 * max_seq_len - 1
        self.relative_positions = nn.Embedding(num_relative_positions, self.head_dim)

        nn.init.xavier_uniform_(self.relative_positions.weight)

    def get_relative_positions_matrix(self, seq_len: int) -> torch.Tensor:
        """
        Generate relative position indices matrix.

        Args:
            seq_len: Sequence length

        Returns:
            Matrix of relative position indices [seq_len, seq_len]
        """
        range_vec = torch.arange(seq_len)
        distance_mat = range_vec.unsqueeze(0) - range_vec.unsqueeze(1)
        # Shift to make all values positive
        distance_mat = distance_mat + seq_len - 1
        return distance_mat

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Get relative positional embeddings for attention.

        Args:
            seq_len: Current sequence length
            device: Device to place tensors on

        Returns:
            Relative position embeddings [seq_len, seq_len, head_dim]
        """
        rel_pos_indices = self.get_relative_positions_matrix(seq_len).to(device)
        rel_pos_embeddings = self.relative_positions(rel_pos_indices)
        return rel_pos_embeddings
