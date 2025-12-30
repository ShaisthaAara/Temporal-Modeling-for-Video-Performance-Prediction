"""
Late Fusion Module.

Combines the Visual Tower output (v) and Context Tower output (c)
using late fusion - concatenation after independent encoding.

Key design choice (from PDF):
"Late fusion forces the model to learn a pure, powerful representation
of the video's temporal content BEFORE allowing context to influence
the final prediction."
"""

import torch
import torch.nn as nn
from typing import Optional


class LateFusion(nn.Module):
    """
    Late fusion module for combining visual and context embeddings.

    Late fusion is preferred over early fusion because:
    1. Prevents context from "polluting" visual representation learning
    2. Forces visual tower to capture meaningful temporal patterns
    3. Improves interpretability - can analyze each modality separately
    4. Builds robustness - visual features useful even without context
    """

    def __init__(
        self,
        visual_dim: int = 512,
        context_dim: int = 128,
        fusion_hidden_dim: int = 256,
        output_dim: int = 256,
        dropout: float = 0.1,
        num_layers: int = 2,
    ):
        """
        Initialize the late fusion module.

        Args:
            visual_dim: Dimension of visual embedding (512)
            context_dim: Dimension of context embedding (128)
            fusion_hidden_dim: Hidden dimension for fusion MLP
            output_dim: Output dimension (256)
            dropout: Dropout probability
            num_layers: Number of MLP layers
        """
        super().__init__()

        self.visual_dim = visual_dim
        self.context_dim = context_dim
        self.input_dim = visual_dim + context_dim  # 640

        # Build fusion MLP
        layers = []

        # First layer
        layers.extend([
            nn.Linear(self.input_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ])

        # Additional layers
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(fusion_hidden_dim, fusion_hidden_dim),
                nn.LayerNorm(fusion_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])

        # Output projection
        layers.append(nn.Linear(fusion_hidden_dim, output_dim))

        self.fusion_mlp = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for module in self.fusion_mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        visual_embedding: torch.Tensor,
        context_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse visual and context embeddings.

        Args:
            visual_embedding: v from Visual Tower [batch, 512]
            context_embedding: c from Context Tower [batch, 128]

        Returns:
            fused: Combined representation [batch, 256]
        """
        # Late fusion via concatenation
        combined = torch.cat([visual_embedding, context_embedding], dim=-1)

        # Fusion MLP
        fused = self.fusion_mlp(combined)

        return fused

    def forward_visual_only(
        self,
        visual_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass with only visual features.

        Useful for inference without context or for ablation studies.

        Args:
            visual_embedding: v from Visual Tower [batch, 512]

        Returns:
            fused: Representation [batch, 256]
        """
        batch_size = visual_embedding.shape[0]
        device = visual_embedding.device

        # Zero context embedding
        context_embedding = torch.zeros(
            batch_size, self.context_dim, device=device
        )

        return self.forward(visual_embedding, context_embedding)


class GatedFusion(nn.Module):
    """
    Gated fusion as an alternative to simple concatenation.

    Uses gating mechanism to control how much context influences
    the final representation.
    """

    def __init__(
        self,
        visual_dim: int = 512,
        context_dim: int = 128,
        output_dim: int = 256,
        dropout: float = 0.1,
    ):
        """
        Initialize gated fusion module.

        Args:
            visual_dim: Dimension of visual embedding
            context_dim: Dimension of context embedding
            output_dim: Output dimension
            dropout: Dropout probability
        """
        super().__init__()

        self.visual_dim = visual_dim
        self.context_dim = context_dim

        # Gate to control context influence
        self.context_gate = nn.Sequential(
            nn.Linear(context_dim, context_dim),
            nn.Sigmoid(),
        )

        # Project visual to output dim
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )

        # Project gated context to output dim
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )

        # Final combination
        self.output_proj = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        visual_embedding: torch.Tensor,
        context_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """
        Gated fusion of visual and context embeddings.

        Args:
            visual_embedding: [batch, visual_dim]
            context_embedding: [batch, context_dim]

        Returns:
            fused: [batch, output_dim]
        """
        # Gate the context
        gate = self.context_gate(context_embedding)
        gated_context = context_embedding * gate

        # Project both
        visual_proj = self.visual_proj(visual_embedding)
        context_proj = self.context_proj(gated_context)

        # Combine and output
        combined = torch.cat([visual_proj, context_proj], dim=-1)
        fused = self.output_proj(combined)

        return fused
