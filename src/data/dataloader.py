"""
DataLoader Factory for Video Performance Prediction.

Creates train/val/test dataloaders with proper configuration.
"""

import torch
from torch.utils.data import DataLoader, random_split
from typing import Dict, Optional, Tuple

from .synthetic_generator import SyntheticDataGenerator
from .dataset import VideoPerformanceDataset, collate_fn


def create_dataloaders(
    train_samples: int = 10000,
    val_samples: int = 2000,
    test_samples: int = 2000,
    batch_size: int = 32,
    num_workers: int = 4,
    max_seq_len: int = 60,
    include_pairs: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders with synthetic data.

    Args:
        train_samples: Number of training samples
        val_samples: Number of validation samples
        test_samples: Number of test samples
        batch_size: Batch size for all loaders
        num_workers: Number of data loading workers
        max_seq_len: Maximum sequence length
        include_pairs: Whether to include ranking pairs
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create generator
    generator = SyntheticDataGenerator(seed=seed)

    # Generate datasets with different seeds
    train_data = generator.generate_dataset(train_samples, seed=seed)
    val_data = generator.generate_dataset(val_samples, seed=seed + 1)
    test_data = generator.generate_dataset(test_samples, seed=seed + 2)

    # Create dataset objects
    train_dataset = VideoPerformanceDataset(
        train_data,
        max_seq_len=max_seq_len,
        include_pairs=include_pairs,
    )
    val_dataset = VideoPerformanceDataset(
        val_data,
        max_seq_len=max_seq_len,
        include_pairs=False,  # No pairs needed for validation
    )
    test_dataset = VideoPerformanceDataset(
        test_data,
        max_seq_len=max_seq_len,
        include_pairs=False,
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


def create_ranking_pairs_for_batch(
    dataset: VideoPerformanceDataset,
    batch: Dict[str, torch.Tensor],
) -> Optional[Dict[str, torch.Tensor]]:
    """
    Generate ranking pairs for a batch during training.

    Instead of pre-computing all pairs, this generates pairs
    on-the-fly within the batch for efficiency.

    Args:
        dataset: The dataset (for accessing ranking pairs)
        batch: Current batch dictionary

    Returns:
        Dictionary with pair indices and labels, or None
    """
    return dataset.get_ranking_pairs(batch["idx"])


def create_intra_batch_pairs(
    batch: Dict[str, torch.Tensor],
    num_pairs_per_sample: int = 3,
) -> Dict[str, torch.Tensor]:
    """
    Create ranking pairs within a batch on-the-fly.

    This is more efficient than pre-computing pairs across
    the entire dataset.

    Args:
        batch: Current batch dictionary
        num_pairs_per_sample: Pairs to create per sample

    Returns:
        Dictionary with pair_i, pair_j, pair_labels
    """
    batch_size = batch["continuous_label"].shape[0]
    labels = batch["continuous_label"]

    pair_i_list = []
    pair_j_list = []
    pair_labels_list = []

    for i in range(batch_size):
        # Sample random comparison partners
        num_partners = min(num_pairs_per_sample, batch_size - 1)
        partners = torch.randperm(batch_size)
        partners = partners[partners != i][:num_partners]

        for j in partners.tolist():
            pair_i_list.append(i)
            pair_j_list.append(j)
            # 1 if y_i > y_j, -1 otherwise
            label = 1.0 if labels[i] > labels[j] else -1.0
            pair_labels_list.append(label)

    return {
        "pair_i": torch.tensor(pair_i_list, dtype=torch.long),
        "pair_j": torch.tensor(pair_j_list, dtype=torch.long),
        "pair_labels": torch.tensor(pair_labels_list, dtype=torch.float32),
    }
