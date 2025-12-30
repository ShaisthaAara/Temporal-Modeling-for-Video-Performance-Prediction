"""
Inference utilities for Video Performance Prediction.

Provides a clean interface for making predictions on new videos.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union
from pathlib import Path

from ..models.full_model import VideoPerformancePredictor


class Predictor:
    """
    High-level interface for video performance prediction.

    Handles model loading, preprocessing, and inference.
    """

    BUCKET_NAMES = ["Low", "Medium", "High", "Viral"]
    VIEW_BUCKET_NAMES = ["<1K", "1K-10K", "10K-100K", "100K-1M", "1M+"]
    VIEW_BUCKET_THRESHOLDS = [1_000, 10_000, 100_000, 1_000_000]

    def __init__(
        self,
        model: Optional[VideoPerformancePredictor] = None,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize predictor.

        Args:
            model: Pre-initialized model (optional)
            checkpoint_path: Path to model checkpoint (optional)
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Load model
        if model is not None:
            self.model = model.to(self.device)
        elif checkpoint_path is not None:
            self.model = self._load_from_checkpoint(checkpoint_path)
        else:
            raise ValueError("Must provide either model or checkpoint_path")

        self.model.eval()

    def _load_from_checkpoint(
        self,
        checkpoint_path: str,
    ) -> VideoPerformancePredictor:
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Create model with default config
        model = VideoPerformancePredictor()
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(self.device)

        return model

    @torch.no_grad()
    def predict(
        self,
        video_features: torch.Tensor,
        context_continuous: Optional[torch.Tensor] = None,
        context_categorical: Optional[Dict[str, torch.Tensor]] = None,
        video_mask: Optional[torch.Tensor] = None,
    ) -> Dict:
        """
        Make predictions for video(s).

        Args:
            video_features: Per-second embeddings [batch, seq_len, 1536] or [seq_len, 1536]
            context_continuous: Context counts [batch, 4] or [4]
            context_categorical: Dict with platform, time_bucket
            video_mask: Padding mask [batch, seq_len]

        Returns:
            Dict with predictions and interpretability signals
        """
        # Handle single video input
        if video_features.dim() == 2:
            video_features = video_features.unsqueeze(0)

        batch_size, seq_len, _ = video_features.shape

        # Move to device
        video_features = video_features.to(self.device)

        # Handle missing context
        if context_continuous is None:
            context_continuous = torch.zeros(batch_size, 4, device=self.device)
        else:
            if context_continuous.dim() == 1:
                context_continuous = context_continuous.unsqueeze(0)
            context_continuous = context_continuous.to(self.device)

        if context_categorical is None:
            context_categorical = {
                "platform": torch.zeros(batch_size, dtype=torch.long, device=self.device),
                "time_bucket": torch.zeros(batch_size, dtype=torch.long, device=self.device),
            }
        else:
            context_categorical = {
                k: v.to(self.device) for k, v in context_categorical.items()
            }

        if video_mask is not None:
            video_mask = video_mask.to(self.device)

        # Get predictions with interpretability signals
        signals = self.model.get_interpretability_signals(
            video_features,
            context_continuous,
            context_categorical,
            video_mask,
        )

        # Format output
        predictions = signals["predictions"]
        attention = signals["attention_weights"]

        results = {
            # Raw predictions
            "regression_score": predictions["regression"].cpu(),
            "ranking_score": predictions["ranking_score"].cpu(),
            "bucket_logits": predictions["bucket_logits"].cpu(),

            # Processed predictions
            "predicted_bucket": predictions["bucket_logits"].argmax(dim=-1).cpu(),
            "bucket_probabilities": torch.softmax(
                predictions["bucket_logits"], dim=-1
            ).cpu(),

            # Interpretability
            "attention_weights": attention.cpu(),
            "hook_strength": signals["hook_strength"].cpu(),
            "engagement_drop_time": signals["engagement_drop_time"].cpu(),
        }

        # Add prediction intervals if available
        if "prediction_interval" in predictions:
            interval = predictions["prediction_interval"]
            results["prediction_interval"] = {
                "lower": interval["lower"].cpu(),
                "median": interval["median"].cpu(),
                "upper": interval["upper"].cpu(),
                "confidence": interval["confidence"],
            }

        # Add view predictions if available
        if "view_count" in predictions:
            results["view_count"] = predictions["view_count"].cpu()
        if "view_bucket_logits" in predictions:
            results["view_bucket_logits"] = predictions["view_bucket_logits"].cpu()
            results["predicted_view_bucket"] = predictions["view_bucket_logits"].argmax(dim=-1).cpu()
            results["view_bucket_probabilities"] = torch.softmax(
                predictions["view_bucket_logits"], dim=-1
            ).cpu()

        return results

    def predict_single(
        self,
        video_features: torch.Tensor,
        context_continuous: Optional[torch.Tensor] = None,
        context_categorical: Optional[Dict[str, int]] = None,
    ) -> Dict:
        """
        Predict for a single video with friendly output.

        Args:
            video_features: [seq_len, 1536]
            context_continuous: [4] (likes, shares, comments, views)
            context_categorical: Dict with 'platform' and 'time_bucket' as ints

        Returns:
            Dict with human-readable results
        """
        # Convert categorical to tensors
        cat_tensors = None
        if context_categorical is not None:
            cat_tensors = {
                k: torch.tensor([v], dtype=torch.long)
                for k, v in context_categorical.items()
            }

        results = self.predict(
            video_features,
            context_continuous,
            cat_tensors,
        )

        # Format for single video
        bucket_idx = results["predicted_bucket"][0].item()
        bucket_probs = results["bucket_probabilities"][0].tolist()

        output = {
            "regression_score": results["regression_score"][0].item(),
            "ranking_score": results["ranking_score"][0].item(),
            "predicted_bucket": self.BUCKET_NAMES[bucket_idx],
            "bucket_probabilities": {
                name: prob for name, prob in zip(self.BUCKET_NAMES, bucket_probs)
            },
            "hook_strength": results["hook_strength"][0].item(),
            "engagement_drop_time": results["engagement_drop_time"][0].item(),
            "attention_weights": results["attention_weights"][0].tolist(),
        }

        # Add prediction interval if available
        if "prediction_interval" in results:
            interval = results["prediction_interval"]
            lower = interval["lower"][0].item()
            median = interval["median"][0].item()
            upper = interval["upper"][0].item()
            confidence = interval["confidence"]

            # Format as percentage
            conf_pct = int(confidence * 100)

            output["prediction_interval"] = {
                "lower": lower,
                "median": median,
                "upper": upper,
                "confidence": confidence,
                "display": f"{lower:.2f} - {upper:.2f} ({conf_pct}% CI)",
            }

        # Add view predictions if available
        if "view_count" in results:
            log_views = results["view_count"][0].item()
            # Convert from log-space to actual views (expm1 is inverse of log1p)
            predicted_views = max(0, torch.expm1(torch.tensor(log_views)).item())

            # Determine view bucket from regression
            regression_bucket_idx = 0
            for i, threshold in enumerate(self.VIEW_BUCKET_THRESHOLDS):
                if predicted_views >= threshold:
                    regression_bucket_idx = i + 1

            # Get classifier bucket if available
            classifier_bucket_idx = None
            classifier_confidence = 0.0
            if "view_bucket_probabilities" in results:
                classifier_bucket_idx = results["predicted_view_bucket"][0].item()
                view_probs = results["view_bucket_probabilities"][0].tolist()
                classifier_confidence = view_probs[classifier_bucket_idx]

            # Validation: Check if regression and classifier agree
            predictions_consistent = True
            if classifier_bucket_idx is not None:
                bucket_diff = abs(regression_bucket_idx - classifier_bucket_idx)
                # Allow 1 tier difference, flag if more
                if bucket_diff > 1:
                    predictions_consistent = False

            # If inconsistent, use classifier prediction to estimate views
            if not predictions_consistent and classifier_bucket_idx is not None:
                # Use midpoint of classifier's predicted bucket
                predicted_views = self._bucket_to_estimated_views(classifier_bucket_idx)
                final_bucket_idx = classifier_bucket_idx
                used_fallback = True
            else:
                final_bucket_idx = regression_bucket_idx
                used_fallback = False

            # Format view count for display
            output["predicted_views"] = {
                "raw": predicted_views,
                "formatted": self._format_view_count(predicted_views),
                "bucket": self.VIEW_BUCKET_NAMES[final_bucket_idx],
                "predictions_consistent": predictions_consistent,
                "used_classifier_fallback": used_fallback,
            }

            # Add debug info
            output["predicted_views"]["_debug"] = {
                "raw_log_output": log_views,
                "regression_bucket": self.VIEW_BUCKET_NAMES[regression_bucket_idx],
                "classifier_bucket": self.VIEW_BUCKET_NAMES[classifier_bucket_idx] if classifier_bucket_idx is not None else None,
            }

        # Add view bucket probabilities if available
        if "view_bucket_probabilities" in results:
            view_probs = results["view_bucket_probabilities"][0].tolist()
            output["view_bucket_probabilities"] = {
                name: prob for name, prob in zip(self.VIEW_BUCKET_NAMES, view_probs)
            }

            # Add predicted bucket from probabilities
            if "predicted_views" in output:
                prob_bucket_idx = results["predicted_view_bucket"][0].item()
                output["predicted_views"]["bucket_from_classifier"] = self.VIEW_BUCKET_NAMES[prob_bucket_idx]
                output["predicted_views"]["bucket_confidence"] = view_probs[prob_bucket_idx]

        return output

    def _bucket_to_estimated_views(self, bucket_idx: int) -> float:
        """Convert bucket index to estimated view count (geometric mean of range)."""
        import math
        # Bucket ranges: [0, 1K), [1K, 10K), [10K, 100K), [100K, 1M), [1M, inf)
        bucket_ranges = [
            (100, 1_000),           # <1K: estimate 100-1K, midpoint ~316
            (1_000, 10_000),        # 1K-10K: midpoint ~3.16K
            (10_000, 100_000),      # 10K-100K: midpoint ~31.6K
            (100_000, 1_000_000),   # 100K-1M: midpoint ~316K
            (1_000_000, 10_000_000),  # 1M+: estimate 1M-10M, midpoint ~3.16M
        ]
        if bucket_idx < len(bucket_ranges):
            low, high = bucket_ranges[bucket_idx]
            # Geometric mean for log-normal distribution
            return math.sqrt(low * high)
        return 100_000  # Default fallback

    def _format_view_count(self, views: float) -> str:
        """Format view count in human-readable form (e.g., '125K')."""
        if views >= 1_000_000:
            return f"{views / 1_000_000:.1f}M"
        elif views >= 1_000:
            return f"{views / 1_000:.0f}K"
        else:
            return f"{int(views)}"

    def _compute_view_range(self, views: float, uncertainty: float = 0.5) -> tuple:
        """Compute view count range based on uncertainty."""
        # Use log-scale for range
        import math
        log_views = math.log1p(views)
        log_lower = log_views - uncertainty
        log_upper = log_views + uncertainty

        lower = max(0, math.expm1(log_lower))
        upper = math.expm1(log_upper)

        return lower, upper

    def compare_videos(
        self,
        video_features_a: torch.Tensor,
        video_features_b: torch.Tensor,
        context_a: Optional[Dict] = None,
        context_b: Optional[Dict] = None,
    ) -> Dict:
        """
        Compare two videos and predict which will perform better.

        Args:
            video_features_a: First video features [seq_len, 1536]
            video_features_b: Second video features [seq_len, 1536]
            context_a: Context for first video
            context_b: Context for second video

        Returns:
            Comparison results
        """
        pred_a = self.predict_single(
            video_features_a,
            context_a.get("continuous") if context_a else None,
            context_a.get("categorical") if context_a else None,
        )
        pred_b = self.predict_single(
            video_features_b,
            context_b.get("continuous") if context_b else None,
            context_b.get("categorical") if context_b else None,
        )

        # Compare ranking scores
        prob_a_better = torch.sigmoid(
            torch.tensor(pred_a["ranking_score"] - pred_b["ranking_score"])
        ).item()

        winner = "A" if prob_a_better > 0.5 else "B"
        confidence = max(prob_a_better, 1 - prob_a_better)

        return {
            "video_a": pred_a,
            "video_b": pred_b,
            "winner": winner,
            "probability_a_better": prob_a_better,
            "confidence": confidence,
            "recommendation": (
                f"Video {winner} is predicted to perform better "
                f"with {confidence:.1%} confidence."
            ),
        }

    def batch_predict(
        self,
        video_features_list: List[torch.Tensor],
        max_seq_len: int = 60,
    ) -> List[Dict]:
        """
        Predict for a batch of videos with different lengths.

        Args:
            video_features_list: List of [seq_len_i, 1536] tensors
            max_seq_len: Maximum sequence length for padding

        Returns:
            List of prediction dicts
        """
        batch_size = len(video_features_list)

        # Pad to same length
        padded_features = []
        masks = []

        for features in video_features_list:
            seq_len = features.shape[0]
            if seq_len < max_seq_len:
                padding = torch.zeros(max_seq_len - seq_len, features.shape[1])
                features = torch.cat([features, padding], dim=0)
            else:
                features = features[:max_seq_len]
                seq_len = max_seq_len

            padded_features.append(features)

            mask = torch.zeros(max_seq_len, dtype=torch.bool)
            mask[seq_len:] = True
            masks.append(mask)

        # Stack into batch
        batch_features = torch.stack(padded_features)
        batch_mask = torch.stack(masks)

        # Predict
        results = self.predict(batch_features, video_mask=batch_mask)

        # Split results per video
        output = []
        for i in range(batch_size):
            bucket_idx = results["predicted_bucket"][i].item()
            bucket_probs = results["bucket_probabilities"][i].tolist()

            output.append({
                "regression_score": results["regression_score"][i].item(),
                "ranking_score": results["ranking_score"][i].item(),
                "predicted_bucket": self.BUCKET_NAMES[bucket_idx],
                "bucket_probabilities": {
                    name: prob for name, prob in zip(self.BUCKET_NAMES, bucket_probs)
                },
                "hook_strength": results["hook_strength"][i].item(),
            })

        return output
