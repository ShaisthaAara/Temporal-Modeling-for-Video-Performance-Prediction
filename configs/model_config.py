"""Model and Training Configuration.

This module provides configuration dataclasses for the Video Performance Prediction model.

Available Configurations:
- ModelConfig / TrainingConfig: Full-sized model for GPU training
- LiteModelConfig / LiteTrainingConfig: Lightweight model for CPU training
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ModelConfig:
    """Configuration for the Video Performance Prediction model."""

    # Visual Tower
    video_input_dim: int = 1536
    visual_hidden_dim: int = 512
    num_transformer_layers: int = 4
    num_attention_heads: int = 8
    max_seq_len: int = 300

    # Context Tower
    num_continuous_features: int = 4
    categorical_dims: Dict[str, int] = field(
        default_factory=lambda: {"platform": 5, "time_bucket": 24}
    )
    context_embedding_dim: int = 16
    context_hidden_dim: int = 64
    context_output_dim: int = 128

    # Fusion
    fusion_hidden_dim: int = 256
    fusion_output_dim: int = 256

    # Output Heads
    num_buckets: int = 4

    # Uncertainty
    enable_uncertainty: bool = True
    confidence_level: float = 0.90  # 90% prediction interval
    quantiles: List[float] = field(
        default_factory=lambda: [0.05, 0.5, 0.95]
    )

    # Regularization
    dropout: float = 0.1
    feature_dropout: float = 0.3


@dataclass
class TrainingConfig:
    """Configuration for training."""

    # Data
    batch_size: int = 32
    num_workers: int = 4
    train_samples: int = 10000
    val_samples: int = 2000

    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_epochs: int = 100

    # Loss weights
    regression_weight: float = 1.0
    ranking_weight: float = 1.0
    bucketing_weight: float = 1.0
    uncertainty_weight: float = 0.5
    ranking_margin: float = 0.5

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every_n_epochs: int = 5

    # Logging
    log_dir: str = "logs"
    log_every_n_steps: int = 100

    # Early stopping
    patience: int = 10
    min_delta: float = 1e-4


@dataclass
class LiteModelConfig:
    """Lightweight configuration for CPU training.

    This configuration uses a smaller model that trains faster on CPU
    while still providing reasonable results.
    """

    # Visual Tower (smaller)
    video_input_dim: int = 1536
    visual_hidden_dim: int = 256  # Reduced from 512
    num_transformer_layers: int = 2  # Reduced from 4
    num_attention_heads: int = 4  # Reduced from 8
    max_seq_len: int = 60  # Reduced from 300

    # Context Tower (same as full)
    num_continuous_features: int = 4
    categorical_dims: Dict[str, int] = field(
        default_factory=lambda: {"platform": 5, "time_bucket": 24}
    )
    context_embedding_dim: int = 16
    context_hidden_dim: int = 64
    context_output_dim: int = 128

    # Fusion (smaller)
    fusion_hidden_dim: int = 128  # Reduced from 256
    fusion_output_dim: int = 128  # Reduced from 256

    # Output Heads
    num_buckets: int = 4

    # Uncertainty (disabled by default for lite)
    enable_uncertainty: bool = False
    confidence_level: float = 0.90
    quantiles: List[float] = field(
        default_factory=lambda: [0.05, 0.5, 0.95]
    )

    # Regularization
    dropout: float = 0.1
    feature_dropout: float = 0.3


@dataclass
class LiteTrainingConfig:
    """Lightweight training configuration for CPU.

    Optimized for faster training on CPU with fewer samples and epochs.
    """

    # Data (reduced)
    batch_size: int = 16  # Reduced from 32
    num_workers: int = 0  # CPU-friendly: no multiprocessing
    train_samples: int = 2000  # Reduced from 10000
    val_samples: int = 500  # Reduced from 2000

    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 200  # Reduced from 1000
    max_epochs: int = 20  # Reduced from 100

    # Loss weights
    regression_weight: float = 1.0
    ranking_weight: float = 1.0
    bucketing_weight: float = 1.0
    uncertainty_weight: float = 0.0  # Disabled for lite
    ranking_margin: float = 0.5

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every_n_epochs: int = 5

    # Logging
    log_dir: str = "logs"
    log_every_n_steps: int = 50  # More frequent for shorter training

    # Early stopping (more aggressive)
    patience: int = 5  # Reduced from 10
    min_delta: float = 1e-4

    # CPU-specific
    use_amp: bool = False  # Disable mixed precision for CPU


def get_lite_configs():
    """Get lightweight configurations for CPU training.

    Returns:
        tuple: (LiteModelConfig, LiteTrainingConfig)

    Example:
        >>> model_config, train_config = get_lite_configs()
        >>> model = VideoPerformancePredictor(**vars(model_config))
    """
    return LiteModelConfig(), LiteTrainingConfig()


def get_full_configs():
    """Get full configurations for GPU training.

    Returns:
        tuple: (ModelConfig, TrainingConfig)
    """
    return ModelConfig(), TrainingConfig()

