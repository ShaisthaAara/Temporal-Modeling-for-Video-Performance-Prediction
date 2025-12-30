"""
Tests for synthetic data generation.

Run with: pytest tests/test_synthetic_data.py -v
"""

import pytest
import torch
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.synthetic_generator import SyntheticDataGenerator, SyntheticVideoSample
from src.data.dataset import VideoPerformanceDataset, collate_fn
from src.data.dataloader import create_dataloaders, create_intra_batch_pairs


class TestSyntheticGenerator:
    """Tests for synthetic data generator."""

    @pytest.fixture
    def generator(self):
        """Create generator with fixed seed."""
        return SyntheticDataGenerator(seed=42)

    def test_generate_single_sample(self, generator):
        """Test generating a single sample."""
        sample = generator.generate_sample()

        assert isinstance(sample, SyntheticVideoSample)
        assert sample.video_features.dim() == 2
        assert sample.video_features.shape[1] == 1536
        assert sample.context_continuous.shape == (4,)
        assert "platform" in sample.context_categorical
        assert "time_bucket" in sample.context_categorical
        assert 0 <= sample.continuous_label <= 1
        assert sample.bucket_label in [0, 1, 2, 3]

    def test_video_feature_dimensions(self, generator):
        """Test video features have correct dimensions."""
        sample = generator.generate_sample()

        duration = sample.duration
        assert sample.video_features.shape == (duration, 1536)

    def test_duration_range(self, generator):
        """Test video duration is within specified range."""
        for _ in range(100):
            sample = generator.generate_sample()
            assert generator.min_duration <= sample.duration <= generator.max_duration

    def test_bucket_label_consistency(self, generator):
        """Test bucket labels match thresholds."""
        for _ in range(100):
            sample = generator.generate_sample()
            label = sample.continuous_label
            bucket = sample.bucket_label

            # Check bucket assignment
            if label < 0.25:
                assert bucket == 0, f"Label {label} should be bucket 0"
            elif label < 0.50:
                assert bucket == 1, f"Label {label} should be bucket 1"
            elif label < 0.75:
                assert bucket == 2, f"Label {label} should be bucket 2"
            else:
                assert bucket == 3, f"Label {label} should be bucket 3"

    def test_generate_dataset(self, generator):
        """Test generating a dataset."""
        num_samples = 100
        samples = generator.generate_dataset(num_samples)

        assert len(samples) == num_samples
        assert all(isinstance(s, SyntheticVideoSample) for s in samples)

    def test_reproducibility(self):
        """Test that same seed produces same data."""
        gen1 = SyntheticDataGenerator(seed=123)
        gen2 = SyntheticDataGenerator(seed=123)

        sample1 = gen1.generate_sample("test")
        sample2 = gen2.generate_sample("test")

        assert torch.allclose(sample1.video_features, sample2.video_features)
        assert sample1.continuous_label == sample2.continuous_label

    def test_hook_strength_affects_features(self):
        """Test that hook strength affects early features."""
        gen = SyntheticDataGenerator(seed=42)

        # Generate with low and high hook strength
        low_hook_features = gen.generate_video_features(
            duration=30, hook_strength=0.1, novelty_decay_rate=0.3
        )
        high_hook_features = gen.generate_video_features(
            duration=30, hook_strength=0.9, novelty_decay_rate=0.3
        )

        # High hook should have larger magnitude in first 5 seconds
        low_hook_norm = low_hook_features[:5].norm()
        high_hook_norm = high_hook_features[:5].norm()

        assert high_hook_norm > low_hook_norm

    def test_ranking_pairs(self, generator):
        """Test ranking pair generation."""
        samples = generator.generate_dataset(20)
        pairs = generator.generate_ranking_pairs(samples, pairs_per_sample=3)

        assert len(pairs) > 0

        for i, j, label in pairs:
            assert i != j
            assert label in [-1, 1]

            # Verify label correctness
            if samples[i].continuous_label > samples[j].continuous_label:
                assert label == 1
            else:
                assert label == -1

    def test_statistics(self, generator):
        """Test statistics computation."""
        samples = generator.generate_dataset(100)
        stats = generator.get_statistics(samples)

        assert stats["num_samples"] == 100
        assert 0 <= stats["label_mean"] <= 1
        assert stats["label_std"] >= 0
        assert sum(stats["bucket_distribution"].values()) == 100


class TestVideoPerformanceDataset:
    """Tests for PyTorch dataset."""

    @pytest.fixture
    def samples(self):
        """Generate sample data."""
        gen = SyntheticDataGenerator(seed=42)
        return gen.generate_dataset(50)

    @pytest.fixture
    def dataset(self, samples):
        """Create dataset."""
        return VideoPerformanceDataset(samples, max_seq_len=60)

    def test_dataset_length(self, dataset, samples):
        """Test dataset length."""
        assert len(dataset) == len(samples)

    def test_getitem_keys(self, dataset):
        """Test that __getitem__ returns expected keys."""
        item = dataset[0]

        expected_keys = [
            "video_features",
            "video_mask",
            "context_continuous",
            "context_platform",
            "context_time_bucket",
            "continuous_label",
            "bucket_label",
            "duration",
            "idx",
        ]

        for key in expected_keys:
            assert key in item, f"Missing key: {key}"

    def test_feature_shapes(self, dataset):
        """Test feature tensor shapes."""
        item = dataset[0]

        assert item["video_features"].shape == (60, 1536)  # max_seq_len, feature_dim
        assert item["video_mask"].shape == (60,)
        assert item["context_continuous"].shape == (4,)

    def test_padding_mask(self, dataset, samples):
        """Test that padding mask is correct."""
        item = dataset[0]
        duration = samples[0].duration

        # Non-padded positions should be False
        assert not item["video_mask"][:min(duration, 60)].any()

        # If duration < max_seq_len, padded positions should be True
        if duration < 60:
            assert item["video_mask"][duration:].all()

    def test_collate_fn(self, dataset):
        """Test batch collation."""
        batch = [dataset[i] for i in range(4)]
        collated = collate_fn(batch)

        assert collated["video_features"].shape == (4, 60, 1536)
        assert collated["video_mask"].shape == (4, 60)
        assert collated["continuous_label"].shape == (4,)
        assert collated["bucket_label"].shape == (4,)

    def test_with_pairs(self, samples):
        """Test dataset with ranking pairs."""
        dataset = VideoPerformanceDataset(
            samples, max_seq_len=60, include_pairs=True
        )

        assert dataset.pairs is not None
        assert len(dataset.pairs) > 0


class TestDataLoader:
    """Tests for data loader factory."""

    def test_create_dataloaders(self):
        """Test creating train/val/test loaders."""
        train_loader, val_loader, test_loader = create_dataloaders(
            train_samples=100,
            val_samples=20,
            test_samples=20,
            batch_size=8,
            num_workers=0,  # For testing
        )

        assert len(train_loader.dataset) == 100
        assert len(val_loader.dataset) == 20
        assert len(test_loader.dataset) == 20

    def test_batch_iteration(self):
        """Test iterating through batches."""
        train_loader, _, _ = create_dataloaders(
            train_samples=32,
            val_samples=8,
            test_samples=8,
            batch_size=8,
            num_workers=0,
        )

        batch = next(iter(train_loader))

        assert batch["video_features"].shape[0] == 8
        assert "context_categorical" in batch
        assert "platform" in batch["context_categorical"]

    def test_intra_batch_pairs(self):
        """Test creating ranking pairs within batch."""
        train_loader, _, _ = create_dataloaders(
            train_samples=32,
            val_samples=8,
            test_samples=8,
            batch_size=8,
            num_workers=0,
        )

        batch = next(iter(train_loader))
        pairs = create_intra_batch_pairs(batch, num_pairs_per_sample=3)

        assert "pair_i" in pairs
        assert "pair_j" in pairs
        assert "pair_labels" in pairs

        # Check pair indices are valid
        assert pairs["pair_i"].max() < 8
        assert pairs["pair_j"].max() < 8

        # Check labels are -1 or 1
        assert torch.all((pairs["pair_labels"] == 1) | (pairs["pair_labels"] == -1))


class TestDataQuality:
    """Tests for data quality and distributions."""

    def test_label_distribution(self):
        """Test that labels cover full range."""
        gen = SyntheticDataGenerator(seed=42)
        samples = gen.generate_dataset(1000)

        labels = [s.continuous_label for s in samples]

        # Should have samples across the range
        assert min(labels) < 0.2
        assert max(labels) > 0.8

    def test_platform_distribution(self):
        """Test that all platforms are represented."""
        gen = SyntheticDataGenerator(seed=42)
        samples = gen.generate_dataset(1000)

        platforms = set(s.platform for s in samples)

        # Should have all platforms
        assert len(platforms) == 5

    def test_bucket_balance(self):
        """Test bucket distribution is reasonable."""
        gen = SyntheticDataGenerator(seed=42)
        samples = gen.generate_dataset(1000)
        stats = gen.get_statistics(samples)

        # Each bucket should have some samples
        for bucket, count in stats["bucket_distribution"].items():
            assert count > 50, f"Bucket {bucket} has too few samples: {count}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
