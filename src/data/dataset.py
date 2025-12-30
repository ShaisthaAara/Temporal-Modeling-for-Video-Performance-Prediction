"""
PyTorch Dataset for Video Performance Prediction.

Handles:
- Variable-length video sequences with padding
- Multi-task labels (regression, ranking, bucketing)
- Efficient batching with collate function
"""

import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple
import numpy as np

from .synthetic_generator import SyntheticVideoSample


class VideoPerformanceDataset(Dataset):
    """
    PyTorch Dataset for video performance prediction.

    Handles variable-length sequences and provides all necessary
    features for the multi-task prediction model.
    """

    def __init__(
        self,
        samples: List[SyntheticVideoSample],
        max_seq_len: Optional[int] = None,
        include_pairs: bool = False,
        pairs_per_sample: int = 5,
    ):
        """
        Initialize the dataset.

        Args:
            samples: List of SyntheticVideoSample objects
            max_seq_len: Maximum sequence length (longer videos are truncated)
            include_pairs: Whether to generate ranking pairs
            pairs_per_sample: Number of ranking pairs per sample
        """
        self.samples = samples
        self.max_seq_len = max_seq_len or max(s.duration for s in samples)

        # Generate ranking pairs if needed
        self.pairs = None
        if include_pairs:
            self.pairs = self._generate_pairs(pairs_per_sample)

    def _generate_pairs(self, pairs_per_sample: int) -> List[Tuple[int, int, int]]:
        """Generate ranking pairs for margin loss."""
        n = len(self.samples)
        pairs = []

        for i in range(n):
            # Get random comparison partners
            num_partners = min(pairs_per_sample, n - 1)
            partners = np.random.choice(
                [j for j in range(n) if j != i],
                size=num_partners,
                replace=False,
            )

            for j in partners:
                # Label: 1 if sample i has higher performance than j, else -1
                if self.samples[i].continuous_label > self.samples[j].continuous_label:
                    label = 1
                else:
                    label = -1
                pairs.append((i, j, label))

        return pairs

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.

        Returns dict with:
            - video_features: [seq_len, feature_dim]
            - video_mask: [seq_len] (True for padded positions)
            - context_continuous: [num_continuous]
            - context_categorical: dict of scalars
            - continuous_label: scalar
            - bucket_label: scalar (int)
            - duration: scalar (int)
        """
        sample = self.samples[idx]

        # Get video features (possibly truncated)
        video_features = sample.video_features
        duration = min(sample.duration, self.max_seq_len)
        video_features = video_features[:duration]

        # Pad to max_seq_len
        if duration < self.max_seq_len:
            padding = torch.zeros(
                self.max_seq_len - duration,
                video_features.shape[1],
            )
            video_features = torch.cat([video_features, padding], dim=0)

        # Create attention mask (True = masked/padded)
        video_mask = torch.zeros(self.max_seq_len, dtype=torch.bool)
        video_mask[duration:] = True

        return {
            "video_features": video_features,
            "video_mask": video_mask,
            "context_continuous": sample.context_continuous,
            "context_platform": torch.tensor(
                sample.context_categorical["platform"], dtype=torch.long
            ),
            "context_time_bucket": torch.tensor(
                sample.context_categorical["time_bucket"], dtype=torch.long
            ),
            "continuous_label": torch.tensor(
                sample.continuous_label, dtype=torch.float32
            ),
            "bucket_label": torch.tensor(sample.bucket_label, dtype=torch.long),
            "view_count_label": torch.tensor(
                sample.view_count_label, dtype=torch.float32
            ),
            "view_bucket_label": torch.tensor(
                sample.view_bucket_label, dtype=torch.long
            ),
            "duration": torch.tensor(duration, dtype=torch.long),
            "idx": torch.tensor(idx, dtype=torch.long),
        }

    def get_ranking_pairs(self, batch_indices: torch.Tensor) -> Optional[Dict]:
        """
        Get ranking pairs for a batch.

        Args:
            batch_indices: Indices of samples in the current batch

        Returns:
            Dict with pair_i, pair_j, pair_labels tensors, or None
        """
        if self.pairs is None:
            return None

        batch_set = set(batch_indices.tolist())
        batch_pairs = []

        # Find pairs where both samples are in the batch
        for i, j, label in self.pairs:
            if i in batch_set and j in batch_set:
                # Map global indices to batch indices
                batch_i = (batch_indices == i).nonzero(as_tuple=True)[0].item()
                batch_j = (batch_indices == j).nonzero(as_tuple=True)[0].item()
                batch_pairs.append((batch_i, batch_j, label))

        if not batch_pairs:
            return None

        pair_i = torch.tensor([p[0] for p in batch_pairs], dtype=torch.long)
        pair_j = torch.tensor([p[1] for p in batch_pairs], dtype=torch.long)
        pair_labels = torch.tensor([p[2] for p in batch_pairs], dtype=torch.float32)

        return {
            "pair_i": pair_i,
            "pair_j": pair_j,
            "pair_labels": pair_labels,
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for batching.

    Stacks all tensors and handles categorical features as dict.
    """
    return {
        "video_features": torch.stack([b["video_features"] for b in batch]),
        "video_mask": torch.stack([b["video_mask"] for b in batch]),
        "context_continuous": torch.stack([b["context_continuous"] for b in batch]),
        "context_categorical": {
            "platform": torch.stack([b["context_platform"] for b in batch]),
            "time_bucket": torch.stack([b["context_time_bucket"] for b in batch]),
        },
        "continuous_label": torch.stack([b["continuous_label"] for b in batch]),
        "bucket_label": torch.stack([b["bucket_label"] for b in batch]),
        "view_count_label": torch.stack([b["view_count_label"] for b in batch]),
        "view_bucket_label": torch.stack([b["view_bucket_label"] for b in batch]),
        "duration": torch.stack([b["duration"] for b in batch]),
        "idx": torch.stack([b["idx"] for b in batch]),
    }
