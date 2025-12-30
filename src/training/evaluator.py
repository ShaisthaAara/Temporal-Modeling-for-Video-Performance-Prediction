"""
Evaluation metrics and utilities for Video Performance Prediction.

Computes:
- Regression metrics (MSE, MAE, R²)
- Ranking metrics (Pairwise accuracy, NDCG)
- Classification metrics (Accuracy, F1, Confusion matrix)
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

from ..models.full_model import VideoPerformancePredictor
from ..losses.combined_loss import CombinedLoss
from ..data.dataloader import create_intra_batch_pairs


class Evaluator:
    """
    Evaluator for multi-task video performance prediction.

    Computes comprehensive metrics for all three tasks:
    regression, ranking, and bucketing.
    """

    def __init__(
        self,
        model: VideoPerformancePredictor,
        device: torch.device,
    ):
        """
        Initialize evaluator.

        Args:
            model: The prediction model
            device: Device to run evaluation on
        """
        self.model = model
        self.device = device

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        loss_fn: Optional[CombinedLoss] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Evaluate model on a dataset.

        Args:
            dataloader: Evaluation data loader
            loss_fn: Optional loss function for computing loss

        Returns:
            Tuple of (average_loss, metrics_dict)
        """
        self.model.eval()

        # Accumulators
        total_loss = 0.0
        num_batches = 0

        all_regression_preds = []
        all_regression_labels = []
        all_bucket_preds = []
        all_bucket_labels = []
        all_ranking_scores = []

        for batch in dataloader:
            # Move to device
            video_features = batch["video_features"].to(self.device)
            video_mask = batch["video_mask"].to(self.device)
            context_continuous = batch["context_continuous"].to(self.device)
            context_categorical = {
                k: v.to(self.device) for k, v in batch["context_categorical"].items()
            }
            continuous_label = batch["continuous_label"].to(self.device)
            bucket_label = batch["bucket_label"].to(self.device)

            # View prediction labels (if available)
            view_count_label = None
            view_bucket_label = None
            if "view_count_label" in batch:
                view_count_label = batch["view_count_label"].to(self.device)
            if "view_bucket_label" in batch:
                view_bucket_label = batch["view_bucket_label"].to(self.device)

            # Forward pass
            predictions, _ = self.model(
                video_features,
                context_continuous,
                context_categorical,
                video_mask,
            )

            # Compute loss if provided
            if loss_fn is not None:
                pair_data = create_intra_batch_pairs(batch)
                if pair_data:
                    pair_data = {k: v.to(self.device) for k, v in pair_data.items()}

                # Build targets dict
                targets = {
                    "continuous": continuous_label,
                    "bucket_label": bucket_label,
                }
                if view_count_label is not None:
                    targets["view_count_label"] = view_count_label
                if view_bucket_label is not None:
                    targets["view_bucket_label"] = view_bucket_label

                losses = loss_fn(
                    predictions,
                    targets,
                    pair_data,
                )
                total_loss += losses["total"].item()
                num_batches += 1

            # Collect predictions
            all_regression_preds.append(predictions["regression"].cpu())
            all_regression_labels.append(continuous_label.cpu())
            all_bucket_preds.append(predictions["bucket_logits"].argmax(dim=-1).cpu())
            all_bucket_labels.append(bucket_label.cpu())
            all_ranking_scores.append(predictions["ranking_score"].cpu())

        # Concatenate all predictions
        regression_preds = torch.cat(all_regression_preds)
        regression_labels = torch.cat(all_regression_labels)
        bucket_preds = torch.cat(all_bucket_preds)
        bucket_labels = torch.cat(all_bucket_labels)
        ranking_scores = torch.cat(all_ranking_scores)

        # Compute metrics
        metrics = {}

        # Regression metrics
        metrics.update(self._compute_regression_metrics(
            regression_preds, regression_labels
        ))

        # Bucketing metrics
        metrics.update(self._compute_bucketing_metrics(
            bucket_preds, bucket_labels
        ))

        # Ranking metrics
        metrics.update(self._compute_ranking_metrics(
            ranking_scores, regression_labels
        ))

        avg_loss = total_loss / max(num_batches, 1)

        return avg_loss, metrics

    def _compute_regression_metrics(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute regression metrics."""
        # MSE
        mse = ((predictions - labels) ** 2).mean().item()

        # MAE
        mae = (predictions - labels).abs().mean().item()

        # R² score
        ss_res = ((labels - predictions) ** 2).sum()
        ss_tot = ((labels - labels.mean()) ** 2).sum()
        r2 = 1 - (ss_res / (ss_tot + 1e-8)).item()

        # Correlation
        correlation = torch.corrcoef(
            torch.stack([predictions, labels])
        )[0, 1].item()

        return {
            "regression_mse": mse,
            "regression_mae": mae,
            "regression_r2": r2,
            "regression_correlation": correlation,
        }

    def _compute_bucketing_metrics(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute bucketing/classification metrics."""
        num_classes = 4

        # Accuracy
        correct = (predictions == labels).sum().item()
        total = len(labels)
        accuracy = correct / total

        # Per-class accuracy
        class_correct = defaultdict(int)
        class_total = defaultdict(int)

        for pred, label in zip(predictions.tolist(), labels.tolist()):
            class_total[label] += 1
            if pred == label:
                class_correct[label] += 1

        class_accuracies = {}
        for c in range(num_classes):
            if class_total[c] > 0:
                class_accuracies[f"bucket_{c}_accuracy"] = (
                    class_correct[c] / class_total[c]
                )

        # F1 score (macro)
        f1_scores = []
        for c in range(num_classes):
            tp = ((predictions == c) & (labels == c)).sum().item()
            fp = ((predictions == c) & (labels != c)).sum().item()
            fn = ((predictions != c) & (labels == c)).sum().item()

            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            f1_scores.append(f1)

        macro_f1 = np.mean(f1_scores)

        metrics = {
            "bucket_accuracy": accuracy,
            "bucket_macro_f1": macro_f1,
        }
        metrics.update(class_accuracies)

        return metrics

    def _compute_ranking_metrics(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute ranking metrics."""
        n = len(scores)

        # Pairwise accuracy (on a sample of pairs)
        num_pairs = min(10000, n * (n - 1) // 2)
        correct_pairs = 0

        for _ in range(num_pairs):
            i, j = np.random.choice(n, size=2, replace=False)
            score_diff = scores[i] - scores[j]
            label_diff = labels[i] - labels[j]

            if (score_diff > 0 and label_diff > 0) or (score_diff < 0 and label_diff < 0):
                correct_pairs += 1
            elif score_diff == 0 or label_diff == 0:
                correct_pairs += 0.5

        pairwise_accuracy = correct_pairs / num_pairs

        # Spearman correlation
        score_ranks = torch.argsort(torch.argsort(scores)).float()
        label_ranks = torch.argsort(torch.argsort(labels)).float()
        spearman = torch.corrcoef(
            torch.stack([score_ranks, label_ranks])
        )[0, 1].item()

        return {
            "ranking_pairwise_accuracy": pairwise_accuracy,
            "ranking_spearman": spearman,
        }

    @torch.no_grad()
    def get_predictions(
        self,
        dataloader: DataLoader,
    ) -> Dict[str, torch.Tensor]:
        """
        Get all predictions from the model.

        Args:
            dataloader: Data loader

        Returns:
            Dict with all predictions and labels
        """
        self.model.eval()

        all_data = defaultdict(list)

        for batch in dataloader:
            video_features = batch["video_features"].to(self.device)
            video_mask = batch["video_mask"].to(self.device)
            context_continuous = batch["context_continuous"].to(self.device)
            context_categorical = {
                k: v.to(self.device) for k, v in batch["context_categorical"].items()
            }

            predictions, attention = self.model(
                video_features,
                context_continuous,
                context_categorical,
                video_mask,
            )

            all_data["regression_pred"].append(predictions["regression"].cpu())
            all_data["ranking_score"].append(predictions["ranking_score"].cpu())
            all_data["bucket_logits"].append(predictions["bucket_logits"].cpu())
            all_data["attention_weights"].append(attention.cpu())
            all_data["continuous_label"].append(batch["continuous_label"])
            all_data["bucket_label"].append(batch["bucket_label"])

        return {k: torch.cat(v) for k, v in all_data.items()}


def compute_metrics_summary(metrics: Dict[str, float]) -> str:
    """Format metrics as a summary string."""
    lines = [
        "=== Evaluation Results ===",
        "",
        "Regression:",
        f"  MSE:         {metrics.get('regression_mse', 0):.4f}",
        f"  MAE:         {metrics.get('regression_mae', 0):.4f}",
        f"  R²:          {metrics.get('regression_r2', 0):.4f}",
        f"  Correlation: {metrics.get('regression_correlation', 0):.4f}",
        "",
        "Bucketing:",
        f"  Accuracy:    {metrics.get('bucket_accuracy', 0):.4f}",
        f"  Macro F1:    {metrics.get('bucket_macro_f1', 0):.4f}",
        "",
        "Ranking:",
        f"  Pairwise Acc: {metrics.get('ranking_pairwise_accuracy', 0):.4f}",
        f"  Spearman:     {metrics.get('ranking_spearman', 0):.4f}",
    ]
    return "\n".join(lines)
