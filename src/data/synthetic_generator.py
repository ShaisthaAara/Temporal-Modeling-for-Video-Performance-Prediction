"""
Synthetic Data Pipeline for Video Performance Prediction.

Generates mock data with realistic temporal patterns:
- Hook strength (attention in first 3-5 seconds)
- Novelty decay over time
- Platform-specific biases
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class SyntheticVideoSample:
    """A single synthetic video sample with all features and labels."""

    video_features: torch.Tensor  # [T, 1536]
    context_continuous: torch.Tensor  # [num_continuous]
    context_categorical: Dict[str, int]
    continuous_label: float
    bucket_label: int
    video_id: str
    duration: int

    # View count prediction labels
    view_count_label: float  # Predicted view count (raw number)
    view_bucket_label: int  # View tier (0-4)

    # Metadata for debugging/analysis
    hook_strength: float
    novelty_decay_rate: float
    platform: str


class SyntheticDataGenerator:
    """
    Generates synthetic data with realistic patterns for video performance prediction.

    Key patterns modeled:
    - Hook strength: Strong visual engagement in first 3-5 seconds
    - Novelty decay: Performance decays as visual novelty is lost
    - Platform effects: Different engagement patterns per platform
    """

    BUCKET_THRESHOLDS = [0.25, 0.50, 0.75]  # Low, Med, High, Viral
    BUCKET_NAMES = ["Low", "Medium", "High", "Viral"]
    PLATFORMS = ["tiktok", "youtube", "instagram", "facebook", "twitter"]

    # View count buckets: <1K, 1K-10K, 10K-100K, 100K-1M, 1M+
    VIEW_BUCKET_THRESHOLDS = [1_000, 10_000, 100_000, 1_000_000]
    VIEW_BUCKET_NAMES = ["<1K", "1K-10K", "10K-100K", "100K-1M", "1M+"]

    def __init__(
        self,
        feature_dim: int = 1536,
        min_duration: int = 5,
        max_duration: int = 60,
        seed: Optional[int] = None,
    ):
        """
        Initialize the synthetic data generator.

        Args:
            feature_dim: Dimension of per-second video features (default: 1536 for VideoMAE)
            min_duration: Minimum video duration in seconds
            max_duration: Maximum video duration in seconds
            seed: Random seed for reproducibility
        """
        self.feature_dim = feature_dim
        self.min_duration = min_duration
        self.max_duration = max_duration

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

    def generate_video_features(
        self,
        duration: int,
        hook_strength: float,
        novelty_decay_rate: float,
    ) -> torch.Tensor:
        """
        Generate per-second video features with temporal patterns.

        The features encode:
        - Motion statistics & pacing
        - Shot composition & camera angles
        - Implicit on-screen text (OCR)
        - Lighting & color contrast
        - Temporal novelty & scene changes

        Args:
            duration: Video length in seconds
            hook_strength: Engagement quality of first 5 seconds [0, 1]
            novelty_decay_rate: How fast novelty decays [0, 1]

        Returns:
            Tensor of shape [duration, feature_dim]
        """
        # Base features - random with some temporal correlation
        features = torch.randn(duration, self.feature_dim)

        # Add temporal smoothing (adjacent seconds are similar)
        for t in range(1, duration):
            features[t] = 0.7 * features[t] + 0.3 * features[t - 1]

        # Modulate features based on temporal patterns
        for t in range(duration):
            # Hook region (first 5 seconds) - stronger, more salient features
            if t < 5:
                # Boost magnitude based on hook strength
                boost = 1.0 + 0.5 * hook_strength
                features[t] *= boost

                # Add "attention-grabbing" signal in specific dimensions
                hook_dims = slice(0, 100)
                features[t, hook_dims] += hook_strength * 0.5

            else:
                # Apply novelty decay after the hook
                time_since_hook = t - 5
                decay_factor = np.exp(-novelty_decay_rate * time_since_hook / 10)
                features[t] *= (0.5 + 0.5 * decay_factor)

                # Occasional "novelty spikes" to simulate scene changes
                if np.random.random() < 0.1:
                    features[t] *= 1.3

        # Normalize to reasonable range
        features = features / (features.norm(dim=1, keepdim=True) + 1e-8)
        features = features * np.sqrt(self.feature_dim)

        return features

    def generate_context_features(
        self,
        platform: str,
    ) -> Tuple[torch.Tensor, Dict[str, int]]:
        """
        Generate context features with platform-specific distributions.

        Args:
            platform: Social media platform name

        Returns:
            Tuple of (continuous_features, categorical_features)
        """
        # Platform-specific base metrics (simulating different user bases)
        platform_configs = {
            "tiktok": {"multiplier": 1.5, "engagement_boost": 0.2},
            "youtube": {"multiplier": 1.0, "engagement_boost": 0.0},
            "instagram": {"multiplier": 1.2, "engagement_boost": 0.1},
            "facebook": {"multiplier": 0.8, "engagement_boost": -0.1},
            "twitter": {"multiplier": 0.7, "engagement_boost": -0.15},
        }

        config = platform_configs.get(platform, {"multiplier": 1.0, "engagement_boost": 0.0})
        multiplier = config["multiplier"]

        # Generate count features (likes, shares, comments, views)
        # Using lognormal to simulate real social media distributions
        continuous = torch.tensor(
            [
                max(0, np.random.lognormal(8, 2) * multiplier),  # likes
                max(0, np.random.lognormal(6, 2) * multiplier),  # shares
                max(0, np.random.lognormal(7, 2) * multiplier),  # comments
                max(0, np.random.lognormal(10, 2) * multiplier),  # views
            ],
            dtype=torch.float32,
        )

        # Categorical features
        categorical = {
            "platform": self.PLATFORMS.index(platform),
            "time_bucket": np.random.randint(0, 24),  # Hour of posting
        }

        return continuous, categorical

    def compute_label(
        self,
        hook_strength: float,
        novelty_decay_rate: float,
        context_continuous: torch.Tensor,
        platform: str,
    ) -> float:
        """
        Compute synthetic performance label.

        The label is primarily determined by visual factors (hook strength, novelty),
        with minor influence from context. This reflects the architecture's design
        where visual content should dominate predictions.

        Args:
            hook_strength: Quality of the opening hook [0, 1]
            novelty_decay_rate: Rate of novelty decay [0, 1]
            context_continuous: Context features tensor
            platform: Platform name

        Returns:
            Performance label in [0, 1]
        """
        # Platform engagement boost
        platform_boosts = {
            "tiktok": 0.1,
            "youtube": 0.0,
            "instagram": 0.05,
            "facebook": -0.05,
            "twitter": -0.1,
        }
        platform_boost = platform_boosts.get(platform, 0.0)

        # Base score from visual factors (70% weight)
        # Hook strength is most important (per the PDF)
        visual_score = 0.5 * hook_strength + 0.2 * (1 - novelty_decay_rate)

        # Context influence (10% weight) - intentionally low
        views = context_continuous[3].item()
        context_score = 0.1 * np.tanh(np.log1p(views) / 25)

        # Platform effect (5% weight)
        platform_score = 0.05 * (0.5 + platform_boost)

        # Random noise (15% weight) - simulates real-world label noise
        noise = np.random.normal(0, 0.15)

        # Combine all factors
        label = visual_score + context_score + platform_score + noise

        # Clip to valid range
        return float(np.clip(label, 0, 1))

    def label_to_bucket(self, label: float) -> int:
        """
        Convert continuous label to bucket index.

        Buckets: 0=Low, 1=Medium, 2=High, 3=Viral
        """
        for i, threshold in enumerate(self.BUCKET_THRESHOLDS):
            if label < threshold:
                return i
        return len(self.BUCKET_THRESHOLDS)  # Viral

    def compute_view_count_label(
        self,
        hook_strength: float,
        novelty_decay_rate: float,
        duration: int,
        platform: str,
    ) -> float:
        """
        Compute synthetic view count prediction.

        View count is influenced by:
        - Hook strength (viral openings attract more views)
        - Platform (TikTok has different distribution than YouTube)
        - Duration (longer videos accumulate more views)
        - Random viral variance (lottery effect)

        Args:
            hook_strength: Quality of the opening hook [0, 1]
            novelty_decay_rate: Rate of novelty decay [0, 1]
            duration: Video duration in seconds
            platform: Platform name

        Returns:
            Predicted view count (raw number)
        """
        # Platform multipliers (TikTok videos get more views on average)
        platform_multipliers = {
            "tiktok": 2.0,
            "youtube": 1.5,
            "instagram": 1.2,
            "facebook": 0.8,
            "twitter": 0.6,
        }
        platform_mult = platform_multipliers.get(platform, 1.0)

        # Base views from hook strength (0-100K base)
        base_views = hook_strength * 100_000

        # Novelty factor (low decay = sustained interest = more views)
        novelty_factor = 1.0 + 0.5 * (1 - novelty_decay_rate)

        # Duration bonus (longer = more accumulated views, log scale)
        duration_factor = 1.0 + np.log1p(duration) / 10

        # Random viral variance (some videos go viral randomly)
        # Using lognormal for heavy-tailed distribution
        viral_variance = np.exp(np.random.normal(0, 1.0))

        # Combine factors
        views = base_views * platform_mult * novelty_factor * duration_factor * viral_variance

        # Add minimum floor and apply some noise
        views = max(100, views + np.random.normal(0, views * 0.1))

        return float(views)

    def view_to_bucket(self, view_count: float) -> int:
        """
        Convert view count to bucket index.

        Buckets: 0=<1K, 1=1K-10K, 2=10K-100K, 3=100K-1M, 4=1M+
        """
        for i, threshold in enumerate(self.VIEW_BUCKET_THRESHOLDS):
            if view_count < threshold:
                return i
        return len(self.VIEW_BUCKET_THRESHOLDS)  # 1M+

    def generate_sample(self, video_id: Optional[str] = None) -> SyntheticVideoSample:
        """
        Generate a single synthetic video sample.

        Args:
            video_id: Optional ID for the sample

        Returns:
            SyntheticVideoSample with all features and labels
        """
        # Random video parameters
        duration = np.random.randint(self.min_duration, self.max_duration + 1)
        hook_strength = np.random.uniform(0, 1)
        novelty_decay_rate = np.random.uniform(0, 0.5)
        platform = np.random.choice(self.PLATFORMS)

        # Generate features
        video_features = self.generate_video_features(
            duration, hook_strength, novelty_decay_rate
        )
        context_continuous, context_categorical = self.generate_context_features(platform)

        # Compute labels
        continuous_label = self.compute_label(
            hook_strength, novelty_decay_rate, context_continuous, platform
        )
        bucket_label = self.label_to_bucket(continuous_label)

        # Compute view count labels
        view_count_label = self.compute_view_count_label(
            hook_strength, novelty_decay_rate, duration, platform
        )
        view_bucket_label = self.view_to_bucket(view_count_label)

        return SyntheticVideoSample(
            video_features=video_features,
            context_continuous=context_continuous,
            context_categorical=context_categorical,
            continuous_label=continuous_label,
            bucket_label=bucket_label,
            video_id=video_id or f"video_{np.random.randint(1_000_000)}",
            duration=duration,
            view_count_label=view_count_label,
            view_bucket_label=view_bucket_label,
            hook_strength=hook_strength,
            novelty_decay_rate=novelty_decay_rate,
            platform=platform,
        )

    def generate_dataset(
        self,
        num_samples: int,
        seed: Optional[int] = None,
    ) -> List[SyntheticVideoSample]:
        """
        Generate a dataset of synthetic samples.

        Args:
            num_samples: Number of samples to generate
            seed: Optional seed for this specific dataset

        Returns:
            List of SyntheticVideoSample objects
        """
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        samples = []
        for i in range(num_samples):
            sample = self.generate_sample(video_id=f"video_{i:06d}")
            samples.append(sample)

        return samples

    def generate_ranking_pairs(
        self,
        samples: List[SyntheticVideoSample],
        pairs_per_sample: int = 5,
    ) -> List[Tuple[int, int, int]]:
        """
        Generate pairs for ranking loss.

        Args:
            samples: List of samples to create pairs from
            pairs_per_sample: Number of pairs to create per sample

        Returns:
            List of (idx_i, idx_j, label) where label is 1 if y_i > y_j, else -1
        """
        n = len(samples)
        pairs = []

        for i in range(n):
            # Sample random partners for this sample
            partners = np.random.choice(
                [j for j in range(n) if j != i],
                size=min(pairs_per_sample, n - 1),
                replace=False,
            )

            for j in partners:
                label = 1 if samples[i].continuous_label > samples[j].continuous_label else -1
                pairs.append((i, j, label))

        return pairs

    def get_statistics(self, samples: List[SyntheticVideoSample]) -> Dict:
        """
        Compute statistics for a dataset.

        Args:
            samples: List of samples

        Returns:
            Dictionary with dataset statistics
        """
        labels = [s.continuous_label for s in samples]
        buckets = [s.bucket_label for s in samples]
        durations = [s.duration for s in samples]
        hooks = [s.hook_strength for s in samples]

        bucket_counts = {
            name: buckets.count(i) for i, name in enumerate(self.BUCKET_NAMES)
        }

        return {
            "num_samples": len(samples),
            "label_mean": np.mean(labels),
            "label_std": np.std(labels),
            "label_min": np.min(labels),
            "label_max": np.max(labels),
            "bucket_distribution": bucket_counts,
            "duration_mean": np.mean(durations),
            "duration_std": np.std(durations),
            "hook_strength_mean": np.mean(hooks),
            "hook_strength_std": np.std(hooks),
        }
