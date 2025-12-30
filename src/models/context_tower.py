"""
Context Tower: Low-Capacity Model for Conditioning.

This module processes contextual metadata (likes, shares, platform, time)
with intentionally limited capacity to prevent the model from "cheating"
by memorizing correlations between metadata and labels.

Design constraints (from PDF):
- Low Capacity: Simple to prevent memorization shortcuts
- Robustness: Handles missing features at inference time
- Regularization: Feature dropout during training
"""

import torch
import torch.nn as nn
from typing import Dict, Optional


class ContextTower(nn.Module):
    """
    Low-capacity MLP for processing contextual metadata.

    The intentionally simple architecture ensures the model
    cannot rely solely on context features, forcing it to
    learn meaningful visual representations.
    """

    def __init__(
        self,
        num_continuous_features: int = 4,
        categorical_dims: Optional[Dict[str, int]] = None,
        embedding_dim: int = 16,
        hidden_dim: int = 64,
        output_dim: int = 128,
        feature_dropout: float = 0.3,
    ):
        """
        Initialize the Context Tower.

        Args:
            num_continuous_features: Number of continuous features (likes, shares, etc.)
            categorical_dims: Dict mapping categorical feature names to vocab sizes
            embedding_dim: Dimension for categorical embeddings
            hidden_dim: Hidden layer dimension
            output_dim: Output embedding dimension (128)
            feature_dropout: Dropout rate for input features (robustness)
        """
        super().__init__()

        self.num_continuous = num_continuous_features
        self.categorical_dims = categorical_dims or {
            "platform": 5,
            "time_bucket": 24,
        }
        self.embedding_dim = embedding_dim
        self.output_dim = output_dim

        # Categorical embeddings
        self.categorical_embeddings = nn.ModuleDict({
            name: nn.Embedding(num_classes, embedding_dim)
            for name, num_classes in self.categorical_dims.items()
        })

        # Calculate total input dimension
        total_input_dim = (
            num_continuous_features
            + len(self.categorical_dims) * embedding_dim
        )

        # Feature dropout for robustness to missing features
        self.feature_dropout = nn.Dropout(feature_dropout)

        # Low-capacity MLP (intentionally simple - 2 layers only)
        self.mlp = nn.Sequential(
            nn.Linear(total_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(feature_dropout),
            nn.Linear(hidden_dim, output_dim),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with small values."""
        for name, embedding in self.categorical_embeddings.items():
            nn.init.normal_(embedding.weight, std=0.02)

        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def log_transform(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply log(1+x) transformation to count features.

        This normalizes the wide range of social media counts
        (views can range from 0 to millions).
        """
        return torch.log1p(torch.clamp(x, min=0))

    def forward(
        self,
        continuous_features: torch.Tensor,
        categorical_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Process context features.

        Args:
            continuous_features: [batch, num_continuous] - counts like likes, shares
            categorical_features: Dict of [batch] tensors - platform, time, etc.

        Returns:
            c: Context embedding [batch, 128]
        """
        # Log transform continuous features
        cont = self.log_transform(continuous_features)

        # Apply feature dropout to continuous features
        if self.training:
            cont = self.feature_dropout(cont)

        # Embed categorical features
        cat_embeddings = []
        for name, embedding_layer in self.categorical_embeddings.items():
            if name in categorical_features:
                cat_emb = embedding_layer(categorical_features[name])
                if self.training:
                    cat_emb = self.feature_dropout(cat_emb)
                cat_embeddings.append(cat_emb)

        # Concatenate all features
        if cat_embeddings:
            features = torch.cat([cont] + cat_embeddings, dim=-1)
        else:
            features = cont

        # MLP
        c = self.mlp(features)

        return c

    def forward_with_missing(
        self,
        continuous_features: Optional[torch.Tensor] = None,
        categorical_features: Optional[Dict[str, torch.Tensor]] = None,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Forward pass that handles missing features gracefully.

        Useful for inference when not all context is available.

        Args:
            continuous_features: Optional continuous features
            categorical_features: Optional categorical features
            batch_size: Batch size if features are missing
            device: Device for tensor creation

        Returns:
            Context embedding [batch, 128]
        """
        device = device or next(self.parameters()).device

        # Default continuous features to zeros if missing
        if continuous_features is None:
            continuous_features = torch.zeros(
                batch_size, self.num_continuous, device=device
            )

        # Default categorical features to zeros if missing
        if categorical_features is None:
            categorical_features = {
                name: torch.zeros(batch_size, dtype=torch.long, device=device)
                for name in self.categorical_dims
            }

        return self.forward(continuous_features, categorical_features)
