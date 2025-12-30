"""
Multi-Task Loss Functions.

Combines:
- MSE Loss for regression
- Margin Ranking Loss for pairwise ranking
- Cross-Entropy Loss for bucketing/classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class RegressionLoss(nn.Module):
    """MSE loss for continuous value prediction."""

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.mse = nn.MSELoss(reduction=reduction)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute regression loss.

        Args:
            predictions: Predicted values [batch]
            targets: Target values [batch]

        Returns:
            MSE loss scalar
        """
        return self.mse(predictions, targets)


class RankingLoss(nn.Module):
    """
    Margin ranking loss for pairwise comparisons.

    Loss = max(0, -y * (x_i - x_j) + margin)
    where y = 1 if sample i should rank higher than j, else -1
    """

    def __init__(self, margin: float = 0.5, reduction: str = "mean"):
        super().__init__()
        self.margin_loss = nn.MarginRankingLoss(margin=margin, reduction=reduction)

    def forward(
        self,
        score_i: torch.Tensor,
        score_j: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute ranking loss.

        Args:
            score_i: Ranking scores for sample i [num_pairs]
            score_j: Ranking scores for sample j [num_pairs]
            labels: 1 if y_i > y_j, -1 otherwise [num_pairs]

        Returns:
            Margin ranking loss scalar
        """
        return self.margin_loss(score_i, score_j, labels)


class BucketingLoss(nn.Module):
    """Cross-entropy loss for bucket classification."""

    def __init__(
        self,
        num_classes: int = 4,
        label_smoothing: float = 0.0,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute bucketing loss.

        Args:
            logits: Bucket logits [batch, num_classes]
            targets: Target bucket indices [batch]

        Returns:
            Cross-entropy loss scalar
        """
        return self.ce_loss(logits, targets)


class ViewCountLoss(nn.Module):
    """
    Loss for view count prediction in log-space.

    Uses smooth L1 (Huber) loss on log(views) for robustness
    to outliers from viral videos.
    """

    def __init__(self, reduction: str = "mean", beta: float = 1.0):
        """
        Initialize view count loss.

        Args:
            reduction: 'mean', 'sum', or 'none'
            beta: Threshold for smooth L1 transition
        """
        super().__init__()
        self.smooth_l1 = nn.SmoothL1Loss(reduction=reduction, beta=beta)

    def forward(
        self,
        log_predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute view count loss.

        Args:
            log_predictions: Predicted log(views) [batch]
            targets: Target view counts (raw numbers) [batch]

        Returns:
            Smooth L1 loss in log-space
        """
        # Convert targets to log-space (add 1 to avoid log(0))
        log_targets = torch.log1p(targets)
        return self.smooth_l1(log_predictions, log_targets)


class ViewBucketLoss(nn.Module):
    """Cross-entropy loss for view bucket classification."""

    def __init__(
        self,
        num_classes: int = 5,
        label_smoothing: float = 0.0,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute view bucket loss.

        Args:
            logits: View bucket logits [batch, num_classes]
            targets: Target view bucket indices [batch]

        Returns:
            Cross-entropy loss scalar
        """
        return self.ce_loss(logits, targets)


class QuantileLoss(nn.Module):
    """
    Pinball loss for quantile regression.

    L(y, ŷ, τ) = max(τ(y - ŷ), (τ-1)(y - ŷ))

    For τ=0.5 (median), this is equivalent to MAE.
    For τ<0.5, penalizes over-prediction more.
    For τ>0.5, penalizes under-prediction more.
    """

    def __init__(
        self,
        quantiles: list = None,
        reduction: str = "mean",
    ):
        """
        Initialize quantile loss.

        Args:
            quantiles: List of quantiles to compute loss for
                      (default: [0.05, 0.5, 0.95] for 90% prediction interval)
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.quantiles = quantiles or [0.05, 0.5, 0.95]
        self.reduction = reduction

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute quantile loss.

        Args:
            predictions: Predicted quantiles [batch, num_quantiles]
            targets: Target values [batch]

        Returns:
            Quantile loss
        """
        # Expand targets to match predictions shape
        targets = targets.unsqueeze(-1).expand_as(predictions)

        losses = []
        for i, q in enumerate(self.quantiles):
            pred_q = predictions[:, i]
            target = targets[:, i]

            errors = target - pred_q
            # Pinball loss: q * max(errors, 0) + (1-q) * max(-errors, 0)
            loss = torch.max(q * errors, (q - 1) * errors)
            losses.append(loss)

        # Stack and reduce
        all_losses = torch.stack(losses, dim=-1)

        if self.reduction == "mean":
            return all_losses.mean()
        elif self.reduction == "sum":
            return all_losses.sum()
        else:
            return all_losses


class IntervalLoss(nn.Module):
    """
    Combined loss for prediction intervals.

    Balances two objectives:
    1. Coverage: The interval should contain the true value
    2. Sharpness: The interval should be as narrow as possible

    This encourages well-calibrated, informative prediction intervals.
    """

    def __init__(
        self,
        coverage_weight: float = 1.0,
        sharpness_weight: float = 0.1,
        confidence_level: float = 0.90,
    ):
        """
        Initialize interval loss.

        Args:
            coverage_weight: Weight for coverage penalty
            sharpness_weight: Weight for interval width penalty
            confidence_level: Target coverage (e.g., 0.90 for 90% intervals)
        """
        super().__init__()
        self.coverage_weight = coverage_weight
        self.sharpness_weight = sharpness_weight
        self.confidence_level = confidence_level

    def forward(
        self,
        lower: torch.Tensor,
        upper: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute interval loss.

        Args:
            lower: Lower bounds [batch]
            upper: Upper bounds [batch]
            targets: True values [batch]

        Returns:
            Dict with 'coverage_loss', 'sharpness_loss', 'total'
        """
        # Coverage: penalize when target is outside interval
        below = torch.clamp(lower - targets, min=0)  # How far below lower bound
        above = torch.clamp(targets - upper, min=0)  # How far above upper bound
        coverage_loss = (below + above).mean()

        # Sharpness: penalize wide intervals
        width = upper - lower
        sharpness_loss = width.mean()

        # Combine
        total = (
            self.coverage_weight * coverage_loss
            + self.sharpness_weight * sharpness_loss
        )

        return {
            "coverage_loss": coverage_loss,
            "sharpness_loss": sharpness_loss,
            "total": total,
        }


class CombinedLoss(nn.Module):
    """
    Combined multi-task loss for video performance prediction.

    Balances regression, ranking, bucketing, and uncertainty objectives
    with configurable weights.
    """

    def __init__(
        self,
        regression_weight: float = 1.0,
        ranking_weight: float = 1.0,
        bucketing_weight: float = 1.0,
        uncertainty_weight: float = 0.5,
        view_regression_weight: float = 0.5,
        view_bucketing_weight: float = 0.5,
        ranking_margin: float = 0.5,
        label_smoothing: float = 0.0,
        num_buckets: int = 4,
        num_view_buckets: int = 5,
        quantiles: list = None,
        enable_view_prediction: bool = True,
    ):
        """
        Initialize combined loss.

        Args:
            regression_weight: Weight for regression loss
            ranking_weight: Weight for ranking loss
            bucketing_weight: Weight for bucketing loss
            uncertainty_weight: Weight for uncertainty (quantile + interval) loss
            view_regression_weight: Weight for view count regression loss
            view_bucketing_weight: Weight for view bucket classification loss
            ranking_margin: Margin for ranking loss
            label_smoothing: Label smoothing for bucketing
            num_buckets: Number of bucket classes
            num_view_buckets: Number of view bucket classes (5)
            quantiles: Quantiles for uncertainty loss (default: [0.05, 0.5, 0.95])
            enable_view_prediction: Whether to compute view prediction losses
        """
        super().__init__()

        self.regression_weight = regression_weight
        self.ranking_weight = ranking_weight
        self.bucketing_weight = bucketing_weight
        self.uncertainty_weight = uncertainty_weight
        self.view_regression_weight = view_regression_weight
        self.view_bucketing_weight = view_bucketing_weight
        self.enable_view_prediction = enable_view_prediction

        self.regression_loss = RegressionLoss()
        self.ranking_loss = RankingLoss(margin=ranking_margin)
        self.bucketing_loss = BucketingLoss(
            num_classes=num_buckets,
            label_smoothing=label_smoothing,
        )
        self.quantile_loss = QuantileLoss(quantiles=quantiles)
        self.interval_loss = IntervalLoss()

        # View count prediction losses
        if enable_view_prediction:
            self.view_count_loss = ViewCountLoss()
            self.view_bucket_loss = ViewBucketLoss(
                num_classes=num_view_buckets,
                label_smoothing=label_smoothing,
            )

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        pair_data: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.

        Args:
            predictions: Dict with 'regression', 'ranking_score', 'bucket_logits',
                        optionally 'prediction_interval', 'view_count', 'view_bucket_logits'
            targets: Dict with 'continuous', 'bucket_label', optionally
                    'view_count_label', 'view_bucket_label'
            pair_data: Optional dict with 'pair_i', 'pair_j', 'pair_labels'

        Returns:
            Dict with individual losses and total loss
        """
        losses = {}

        # Regression loss
        if "continuous" in targets and "regression" in predictions:
            losses["regression"] = (
                self.regression_loss(predictions["regression"], targets["continuous"])
                * self.regression_weight
            )

        # Ranking loss (requires pairs)
        if pair_data is not None and "ranking_score" in predictions:
            scores = predictions["ranking_score"]
            pair_i = pair_data["pair_i"]
            pair_j = pair_data["pair_j"]
            pair_labels = pair_data["pair_labels"]

            # Get scores for pairs
            score_i = scores[pair_i]
            score_j = scores[pair_j]

            losses["ranking"] = (
                self.ranking_loss(score_i, score_j, pair_labels)
                * self.ranking_weight
            )

        # Bucketing loss
        if "bucket_label" in targets and "bucket_logits" in predictions:
            losses["bucketing"] = (
                self.bucketing_loss(predictions["bucket_logits"], targets["bucket_label"])
                * self.bucketing_weight
            )

        # Uncertainty loss (quantile + interval)
        if "prediction_interval" in predictions and "continuous" in targets:
            interval = predictions["prediction_interval"]

            # Stack quantiles for quantile loss: [batch, 3]
            quantile_preds = torch.stack([
                interval["lower"],
                interval["median"],
                interval["upper"],
            ], dim=-1)

            quantile_loss = self.quantile_loss(quantile_preds, targets["continuous"])

            # Interval loss for sharpness
            interval_losses = self.interval_loss(
                interval["lower"],
                interval["upper"],
                targets["continuous"],
            )

            losses["uncertainty"] = (
                (quantile_loss + interval_losses["total"]) * self.uncertainty_weight
            )

        # View count prediction losses
        if self.enable_view_prediction:
            # View count regression loss (in log-space)
            if "view_count_label" in targets and "view_count" in predictions:
                losses["view_regression"] = (
                    self.view_count_loss(
                        predictions["view_count"],
                        targets["view_count_label"]
                    )
                    * self.view_regression_weight
                )

            # View bucket classification loss
            if "view_bucket_label" in targets and "view_bucket_logits" in predictions:
                losses["view_bucketing"] = (
                    self.view_bucket_loss(
                        predictions["view_bucket_logits"],
                        targets["view_bucket_label"]
                    )
                    * self.view_bucketing_weight
                )

        # Total loss
        losses["total"] = sum(losses.values())

        return losses

    def forward_single_task(
        self,
        task: str,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        pair_data: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Compute loss for a single task.

        Args:
            task: 'regression', 'ranking', or 'bucketing'
            predictions: Task predictions
            targets: Task targets
            pair_data: Pair data for ranking task

        Returns:
            Loss scalar
        """
        if task == "regression":
            return self.regression_loss(predictions, targets)

        elif task == "ranking":
            if pair_data is None:
                raise ValueError("pair_data required for ranking loss")
            score_i = predictions[pair_data["pair_i"]]
            score_j = predictions[pair_data["pair_j"]]
            return self.ranking_loss(score_i, score_j, pair_data["pair_labels"])

        elif task == "bucketing":
            return self.bucketing_loss(predictions, targets)

        else:
            raise ValueError(f"Unknown task: {task}")


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance in bucketing.

    Useful when 'Viral' bucket is rare compared to others.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        """
        Initialize focal loss.

        Args:
            alpha: Weighting factor
            gamma: Focusing parameter (higher = more focus on hard examples)
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits: [batch, num_classes]
            targets: [batch]

        Returns:
            Focal loss
        """
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)  # probability of correct class
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss
