"""
End-to-End Video Performance Prediction Model.

Composes all components into a complete model:
- Visual Tower (Temporal Transformer)
- Context Tower (Low-Capacity MLP)
- Late Fusion
- Multi-Task Output Heads

This modular system forms the core predictive engine,
responsible for generating a performance score, rank, or bucket.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from .visual_tower import VisualTower
from .context_tower import ContextTower
from .fusion import LateFusion
from .output_heads import MultiTaskOutputHeads


class VideoPerformancePredictor(nn.Module):
    """
    Complete model for video performance prediction.

    Architecture (from PDF Figure 7):
        Video -> VideoMAE -> Per-second Embeddings (X)
                                    |
                                    v
                          Temporal Transformer
                            (Visual Tower)
                                    |
                                    v
                          Video Embedding (v)
                                    |
        Context Features -> MLP (c) |
                                    |
                                    v
                            Late Fusion MLP
                                    |
                                    v
                              Predictor -> y
    """

    def __init__(
        self,
        # Visual tower config
        video_input_dim: int = 1536,
        visual_hidden_dim: int = 512,
        num_transformer_layers: int = 4,
        num_attention_heads: int = 8,
        max_seq_len: int = 300,
        # Context tower config
        num_continuous_features: int = 4,
        categorical_dims: Optional[Dict[str, int]] = None,
        context_embedding_dim: int = 16,
        context_hidden_dim: int = 64,
        context_output_dim: int = 128,
        # Fusion config
        fusion_hidden_dim: int = 256,
        fusion_output_dim: int = 256,
        # Output config
        num_buckets: int = 4,
        num_view_buckets: int = 5,
        # Uncertainty config
        enable_uncertainty: bool = True,
        quantiles: Optional[list] = None,
        # View prediction config
        enable_view_prediction: bool = True,
        # Regularization
        dropout: float = 0.1,
        feature_dropout: float = 0.3,
    ):
        """
        Initialize the complete model.

        Args:
            video_input_dim: VideoMAE feature dimension (1536)
            visual_hidden_dim: Visual tower hidden dimension (512)
            num_transformer_layers: Number of transformer layers (4)
            num_attention_heads: Number of attention heads (8)
            max_seq_len: Maximum video length in seconds
            num_continuous_features: Number of context count features
            categorical_dims: Categorical feature dimensions
            context_embedding_dim: Embedding dim for categoricals
            context_hidden_dim: Context tower hidden dim
            context_output_dim: Context embedding dimension (128)
            fusion_hidden_dim: Fusion MLP hidden dimension
            fusion_output_dim: Fusion output dimension (256)
            num_buckets: Number of performance tiers
            num_view_buckets: Number of view count tiers (5)
            enable_uncertainty: Enable quantile regression
            quantiles: Quantile values for uncertainty estimation
            enable_view_prediction: Enable view count prediction heads
            dropout: General dropout rate
            feature_dropout: Context feature dropout rate
        """
        super().__init__()

        # Default categorical dimensions
        categorical_dims = categorical_dims or {
            "platform": 5,
            "time_bucket": 24,
        }

        # Visual Tower - temporal transformer
        self.visual_tower = VisualTower(
            input_dim=video_input_dim,
            hidden_dim=visual_hidden_dim,
            num_layers=num_transformer_layers,
            num_heads=num_attention_heads,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )

        # Context Tower - low-capacity MLP
        self.context_tower = ContextTower(
            num_continuous_features=num_continuous_features,
            categorical_dims=categorical_dims,
            embedding_dim=context_embedding_dim,
            hidden_dim=context_hidden_dim,
            output_dim=context_output_dim,
            feature_dropout=feature_dropout,
        )

        # Late Fusion
        self.fusion = LateFusion(
            visual_dim=visual_hidden_dim,
            context_dim=context_output_dim,
            fusion_hidden_dim=fusion_hidden_dim,
            output_dim=fusion_output_dim,
            dropout=dropout,
        )

        # Multi-Task Output Heads (with uncertainty and view prediction)
        self.output_heads = MultiTaskOutputHeads(
            input_dim=fusion_output_dim,
            num_buckets=num_buckets,
            num_view_buckets=num_view_buckets,
            dropout=dropout,
            enable_uncertainty=enable_uncertainty,
            quantiles=quantiles or [0.05, 0.5, 0.95],  # 90% prediction interval
            enable_view_prediction=enable_view_prediction,
        )

        # Store dimensions for reference
        self.visual_hidden_dim = visual_hidden_dim
        self.context_output_dim = context_output_dim
        self.fusion_output_dim = fusion_output_dim

    def forward(
        self,
        video_features: torch.Tensor,
        context_continuous: torch.Tensor,
        context_categorical: Dict[str, torch.Tensor],
        video_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Forward pass through the complete model.

        Args:
            video_features: Per-second embeddings [batch, seq_len, 1536]
            context_continuous: Count features [batch, num_continuous]
            context_categorical: Dict of [batch] categorical tensors
            video_mask: Padding mask [batch, seq_len], True = masked

        Returns:
            Tuple of:
                - predictions: Dict with regression, ranking, bucket outputs
                - attention_weights: Temporal attention [batch, seq_len]
        """
        # Visual Tower: video -> temporal embedding
        visual_embedding, attention_weights = self.visual_tower(
            video_features, mask=video_mask
        )  # [B, 512], [B, T]

        # Context Tower: metadata -> context embedding
        context_embedding = self.context_tower(
            context_continuous,
            context_categorical,
        )  # [B, 128]

        # Late Fusion: combine embeddings
        fused = self.fusion(
            visual_embedding, context_embedding
        )  # [B, 256]

        # Output Heads: multi-task predictions
        predictions = self.output_heads(fused)

        return predictions, attention_weights

    def forward_visual_only(
        self,
        video_features: torch.Tensor,
        video_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Forward pass with only visual features (no context).

        Useful for ablation studies or when context is unavailable.

        Args:
            video_features: [batch, seq_len, 1536]
            video_mask: [batch, seq_len]

        Returns:
            Predictions and attention weights
        """
        batch_size = video_features.shape[0]
        device = video_features.device

        # Visual tower
        visual_embedding, attention_weights = self.visual_tower(
            video_features, mask=video_mask
        )

        # Zero context
        context_embedding = torch.zeros(
            batch_size, self.context_output_dim, device=device
        )

        # Fusion and output
        fused = self.fusion(visual_embedding, context_embedding)
        predictions = self.output_heads(fused)

        return predictions, attention_weights

    def get_embeddings(
        self,
        video_features: torch.Tensor,
        context_continuous: torch.Tensor,
        context_categorical: Dict[str, torch.Tensor],
        video_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Get intermediate embeddings for analysis.

        Args:
            video_features: [batch, seq_len, 1536]
            context_continuous: [batch, num_continuous]
            context_categorical: Dict of [batch] tensors
            video_mask: [batch, seq_len]

        Returns:
            Dict with visual, context, and fused embeddings
        """
        visual_embedding, attention_weights = self.visual_tower(
            video_features, mask=video_mask
        )
        context_embedding = self.context_tower(
            context_continuous, context_categorical
        )
        fused = self.fusion(visual_embedding, context_embedding)

        return {
            "visual": visual_embedding,
            "context": context_embedding,
            "fused": fused,
            "attention_weights": attention_weights,
        }

    def get_interpretability_signals(
        self,
        video_features: torch.Tensor,
        context_continuous: torch.Tensor,
        context_categorical: Dict[str, torch.Tensor],
        video_mask: Optional[torch.Tensor] = None,
    ) -> Dict:
        """
        Extract signals for LLM explanation layer.

        Computes attention-based metrics for interpretability:
        - Hook strength (attention in first 5 seconds)
        - Engagement drop time (when attention drops)
        - Overall attention pattern

        Args:
            video_features: [batch, seq_len, 1536]
            context_continuous: [batch, num_continuous]
            context_categorical: Dict of [batch] tensors
            video_mask: [batch, seq_len]

        Returns:
            Dict with predictions and interpretability signals
        """
        predictions, attention_weights = self.forward(
            video_features, context_continuous, context_categorical, video_mask
        )

        batch_size, seq_len = attention_weights.shape

        # Compute hook strength (attention in first 5 seconds)
        hook_end = min(5, seq_len)
        hook_attention = attention_weights[:, :hook_end].sum(dim=1)

        # Find engagement drop time
        # (timestep where cumulative attention reaches 50% of total)
        attention_cumsum = attention_weights.cumsum(dim=1)
        total_attention = attention_weights.sum(dim=1, keepdim=True)
        threshold = 0.5 * total_attention
        drop_time = (attention_cumsum < threshold).sum(dim=1)

        # Classify attention pattern
        first_half = attention_weights[:, :seq_len // 2].sum(dim=1)
        second_half = attention_weights[:, seq_len // 2:].sum(dim=1)
        total = first_half + second_half + 1e-8

        # Pattern: front_loaded if >70% in first half, back_loaded if >60% in second half
        pattern_scores = torch.stack([
            first_half / total,  # front-loaded score
            second_half / total,  # back-loaded score
        ], dim=1)

        return {
            "predictions": predictions,
            "attention_weights": attention_weights,
            "hook_strength": hook_attention,
            "engagement_drop_time": drop_time,
            "pattern_scores": pattern_scores,
            "context_features": {
                "continuous": context_continuous,
                "categorical": context_categorical,
            },
        }


def create_model_from_config(config) -> VideoPerformancePredictor:
    """
    Create model from configuration object.

    Args:
        config: ModelConfig dataclass

    Returns:
        Initialized VideoPerformancePredictor
    """
    return VideoPerformancePredictor(
        video_input_dim=config.video_input_dim,
        visual_hidden_dim=config.visual_hidden_dim,
        num_transformer_layers=config.num_transformer_layers,
        num_attention_heads=config.num_attention_heads,
        max_seq_len=config.max_seq_len,
        num_continuous_features=config.num_continuous_features,
        categorical_dims=config.categorical_dims,
        context_embedding_dim=config.context_embedding_dim,
        context_hidden_dim=config.context_hidden_dim,
        context_output_dim=config.context_output_dim,
        fusion_hidden_dim=config.fusion_hidden_dim,
        fusion_output_dim=config.fusion_output_dim,
        num_buckets=config.num_buckets,
        dropout=config.dropout,
        feature_dropout=config.feature_dropout,
    )
