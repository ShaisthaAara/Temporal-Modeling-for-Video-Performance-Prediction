"""
Output Heads for Multi-Task Prediction.

Three output heads for different prediction tasks:
1. Regression: Predict continuous performance value
2. Ranking: Predict relative performance (pairwise comparison)
3. Bucketing: Classify into performance tiers

From PDF:
"Ranking often dominates regression in performance when dealing
with the high label noise typical of real-world social media data."
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class RegressionHead(nn.Module):
    """
    Regression head for predicting continuous performance values.

    Use case: Analytical models, quantitative forecasting
    Example: y = log(engagement_rate)
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        """
        Initialize regression head.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability
        """
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict continuous value.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Predicted values [batch]
        """
        return self.head(x).squeeze(-1)


class RankingHead(nn.Module):
    """
    Ranking head for pairwise performance comparison.

    Use case: Identifying top-performing creatives from a set
    Example: P(y_i > y_j | V_i, V_j)

    More robust to label noise than regression.
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        """
        Initialize ranking head.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability
        """
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute ranking score.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Ranking scores [batch]
        """
        return self.head(x).squeeze(-1)

    def compare(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute probability that video i outperforms video j.

        P(y_i > y_j) = sigmoid(score_i - score_j)

        Args:
            x_i: Features for video i [batch, input_dim]
            x_j: Features for video j [batch, input_dim]

        Returns:
            Probability [batch]
        """
        score_i = self.forward(x_i)
        score_j = self.forward(x_j)
        return torch.sigmoid(score_i - score_j)

    def compare_from_scores(
        self,
        score_i: torch.Tensor,
        score_j: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute comparison probability from pre-computed scores.

        Args:
            score_i: Ranking scores for video i [batch]
            score_j: Ranking scores for video j [batch]

        Returns:
            Probability [batch]
        """
        return torch.sigmoid(score_i - score_j)


class BucketingHead(nn.Module):
    """
    Bucketing head for classifying into performance tiers.

    Use case: Dashboards, non-technical user interfaces
    Example: y in {Low, Med, High, Viral}
    """

    BUCKET_NAMES = ["Low", "Medium", "High", "Viral"]

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        num_buckets: int = 4,
        dropout: float = 0.1,
    ):
        """
        Initialize bucketing head.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_buckets: Number of performance tiers
            dropout: Dropout probability
        """
        super().__init__()

        self.num_buckets = num_buckets

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_buckets),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute bucket logits.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Bucket logits [batch, num_buckets]
        """
        return self.head(x)

    def predict_bucket(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict bucket index.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Predicted bucket indices [batch]
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=-1)

    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get bucket probabilities.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Bucket probabilities [batch, num_buckets]
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def get_bucket_name(self, bucket_idx: int) -> str:
        """Get human-readable bucket name."""
        if bucket_idx < len(self.BUCKET_NAMES):
            return self.BUCKET_NAMES[bucket_idx]
        return f"Bucket_{bucket_idx}"


class UncertaintyHead(nn.Module):
    """
    Uncertainty-aware prediction head using quantile regression.

    Outputs prediction intervals [y_low, y_median, y_high] rather than
    point estimates, providing bounded ranges with defined confidence.

    From PDF: "The model output should be an uncertainty-aware performance
    prediction expressed as a bounded range rather than a single value."

    Uses quantile regression with pinball loss to learn the 5th, 50th,
    and 95th percentiles directly, without distributional assumptions.
    """

    DEFAULT_QUANTILES = [0.05, 0.5, 0.95]  # 90% prediction interval

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        quantiles: Optional[list] = None,
    ):
        """
        Initialize uncertainty head.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability
            quantiles: List of quantiles to predict (default: [0.05, 0.5, 0.95])
        """
        super().__init__()

        self.quantiles = quantiles or self.DEFAULT_QUANTILES
        self.num_quantiles = len(self.quantiles)

        # Shared feature extraction
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Separate heads for each quantile to prevent crossing
        # Lower quantile
        self.lower_head = nn.Linear(hidden_dim, 1)
        # Median (central estimate)
        self.median_head = nn.Linear(hidden_dim, 1)
        # Upper quantile (predict positive offset from median)
        self.upper_offset_head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),  # Ensures positive offset
        )
        # Lower offset from median (predict positive offset)
        self.lower_offset_head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),  # Ensures positive offset
        )

        self._init_weights()

    def _init_weights(self):
        for module in [self.shared, self.lower_head, self.median_head]:
            if isinstance(module, nn.Sequential):
                for m in module.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_uniform_(m.weight)
                        nn.init.zeros_(m.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict quantiles with monotonicity guarantee.

        Uses offset-based parameterization to ensure:
        lower <= median <= upper

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Quantile predictions [batch, 3] as [lower, median, upper]
        """
        h = self.shared(x)

        # Predict median directly
        median = self.median_head(h).squeeze(-1)

        # Predict offsets (guaranteed positive via Softplus)
        lower_offset = self.lower_offset_head(h).squeeze(-1)
        upper_offset = self.upper_offset_head(h).squeeze(-1)

        # Compute bounds with monotonicity guarantee
        lower = median - lower_offset
        upper = median + upper_offset

        # Stack as [batch, 3]
        return torch.stack([lower, median, upper], dim=-1)

    def predict_interval(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get prediction interval with named outputs.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Dict with 'lower', 'median', 'upper', 'confidence'
        """
        quantiles = self.forward(x)

        return {
            "lower": quantiles[:, 0],
            "median": quantiles[:, 1],
            "upper": quantiles[:, 2],
            "confidence": self.quantiles[2] - self.quantiles[0],  # e.g., 0.90
        }

    def get_interval_width(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute prediction interval width (measure of uncertainty).

        Larger width = more uncertainty.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Interval widths [batch]
        """
        quantiles = self.forward(x)
        return quantiles[:, 2] - quantiles[:, 0]


class ViewRegressionHead(nn.Module):
    """
    Regression head for predicting view counts.

    Predicts log(views) for numerical stability with large view counts.
    Output is exponentiated to get actual view count.
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict log view count.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Log view count predictions [batch]
        """
        return self.head(x).squeeze(-1)

    def predict_views(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict actual view count (exponentiated).

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            View count predictions [batch]
        """
        log_views = self.forward(x)
        return torch.exp(log_views)


class ViewBucketHead(nn.Module):
    """
    Classification head for view count tiers.

    Classifies videos into view ranges:
    - 0: <1K views
    - 1: 1K-10K views
    - 2: 10K-100K views
    - 3: 100K-1M views
    - 4: 1M+ views
    """

    VIEW_BUCKET_NAMES = ["<1K", "1K-10K", "10K-100K", "100K-1M", "1M+"]

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        num_buckets: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.num_buckets = num_buckets

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_buckets),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute view bucket logits.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            View bucket logits [batch, num_buckets]
        """
        return self.head(x)

    def predict_bucket(self, x: torch.Tensor) -> torch.Tensor:
        """Predict view bucket index."""
        logits = self.forward(x)
        return torch.argmax(logits, dim=-1)

    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Get view bucket probabilities."""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def get_bucket_name(self, bucket_idx: int) -> str:
        """Get human-readable bucket name."""
        if bucket_idx < len(self.VIEW_BUCKET_NAMES):
            return self.VIEW_BUCKET_NAMES[bucket_idx]
        return f"Bucket_{bucket_idx}"


class MultiTaskOutputHeads(nn.Module):
    """
    Combined multi-task output heads.

    Provides all prediction types from a shared representation:
    - Regression: Point estimate
    - Ranking: Score for pairwise comparison
    - Bucketing: Performance tier classification
    - Uncertainty: Prediction intervals [y_low, y_median, y_high]
    - View Prediction: View count regression and bucketing
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        num_buckets: int = 4,
        dropout: float = 0.1,
        enable_uncertainty: bool = True,
        enable_view_prediction: bool = True,
        num_view_buckets: int = 5,
        quantiles: Optional[list] = None,
    ):
        """
        Initialize multi-task heads.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension for each head
            num_buckets: Number of bucketing tiers
            dropout: Dropout probability
            enable_uncertainty: Whether to include uncertainty head
            enable_view_prediction: Whether to include view prediction heads
            num_view_buckets: Number of view tiers (default 5)
            quantiles: Quantiles for uncertainty (default: [0.05, 0.5, 0.95])
        """
        super().__init__()

        self.enable_uncertainty = enable_uncertainty
        self.enable_view_prediction = enable_view_prediction

        self.regression = RegressionHead(input_dim, hidden_dim, dropout)
        self.ranking = RankingHead(input_dim, hidden_dim, dropout)
        self.bucketing = BucketingHead(input_dim, hidden_dim, num_buckets, dropout)

        if enable_uncertainty:
            self.uncertainty = UncertaintyHead(
                input_dim, hidden_dim, dropout, quantiles
            )

        if enable_view_prediction:
            self.view_regression = ViewRegressionHead(input_dim, hidden_dim, dropout)
            self.view_bucketing = ViewBucketHead(input_dim, hidden_dim, num_view_buckets, dropout)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute all predictions.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Dictionary with:
                - regression: Continuous predictions [batch]
                - ranking_score: Ranking scores [batch]
                - bucket_logits: Bucket logits [batch, num_buckets]
                - prediction_interval: Dict with lower/median/upper [batch] (if enabled)
                - view_log_count: Log view count predictions [batch] (if enabled)
                - view_bucket_logits: View bucket logits [batch, 5] (if enabled)
        """
        outputs = {
            "regression": self.regression(x),
            "ranking_score": self.ranking(x),
            "bucket_logits": self.bucketing(x),
        }

        if self.enable_uncertainty:
            interval = self.uncertainty.predict_interval(x)
            outputs["prediction_interval"] = interval

        if self.enable_view_prediction:
            outputs["view_count"] = self.view_regression(x)  # log(views)
            outputs["view_bucket_logits"] = self.view_bucketing(x)

        return outputs

    def predict_all(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get all predictions with post-processing.

        Args:
            x: Fused features [batch, input_dim]

        Returns:
            Dictionary with processed predictions including intervals and view counts
        """
        outputs = self.forward(x)

        result = {
            "regression": outputs["regression"],
            "ranking_score": outputs["ranking_score"],
            "bucket_idx": torch.argmax(outputs["bucket_logits"], dim=-1),
            "bucket_probs": F.softmax(outputs["bucket_logits"], dim=-1),
        }

        if self.enable_uncertainty and "prediction_interval" in outputs:
            interval = outputs["prediction_interval"]
            result["prediction_interval"] = {
                "lower": interval["lower"],
                "median": interval["median"],
                "upper": interval["upper"],
                "confidence": interval["confidence"],
            }

        if self.enable_view_prediction and "view_count" in outputs:
            result["view_count_raw"] = torch.exp(outputs["view_count"])  # Convert from log
            result["view_bucket_idx"] = torch.argmax(outputs["view_bucket_logits"], dim=-1)
            result["view_bucket_probs"] = F.softmax(outputs["view_bucket_logits"], dim=-1)

        return result

