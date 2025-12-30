"""
Dataset for Real Video Files.

Handles loading and processing real video files for training and inference.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import json
import numpy as np

from .video_processor import create_feature_extractor, VideoFeatureExtractor


class VideoFileDataset(Dataset):
    """
    Dataset for real video files.

    Can work with:
    1. Pre-extracted features (fast, recommended for training)
    2. Raw video files (extracts features on-the-fly)
    """

    def __init__(
        self,
        video_dir: Optional[Union[str, Path]] = None,
        features_dir: Optional[Union[str, Path]] = None,
        metadata_file: Optional[Union[str, Path]] = None,
        max_seq_len: int = 60,
        feature_extractor: Optional[VideoFeatureExtractor] = None,
        cache_features: bool = True,
    ):
        """
        Initialize video dataset.

        Args:
            video_dir: Directory containing video files
            features_dir: Directory with pre-extracted features (.pt files)
            metadata_file: JSON file with video metadata and labels
            max_seq_len: Maximum sequence length in seconds
            feature_extractor: Extractor for raw videos (optional)
            cache_features: Cache extracted features to disk
        """
        self.video_dir = Path(video_dir) if video_dir else None
        self.features_dir = Path(features_dir) if features_dir else None
        self.max_seq_len = max_seq_len
        self.feature_extractor = feature_extractor
        self.cache_features = cache_features

        # Load metadata
        self.samples = []
        if metadata_file:
            self._load_metadata(metadata_file)
        elif features_dir:
            self._scan_features_dir()
        elif video_dir:
            self._scan_video_dir()

        print(f"Loaded {len(self.samples)} samples")

    def _load_metadata(self, metadata_file: Union[str, Path]):
        """Load metadata from JSON file."""
        with open(metadata_file, 'r') as f:
            data = json.load(f)

        for item in data:
            self.samples.append({
                "video_id": item.get("video_id", item.get("filename", "")),
                "video_path": item.get("video_path"),
                "features_path": item.get("features_path"),
                "continuous_label": item.get("label", item.get("engagement_rate", 0.5)),
                "bucket_label": item.get("bucket", self._label_to_bucket(
                    item.get("label", item.get("engagement_rate", 0.5))
                )),
                "context": item.get("context", {}),
            })

    def _scan_features_dir(self):
        """Scan directory for pre-extracted features."""
        for pt_file in self.features_dir.glob("*.pt"):
            video_id = pt_file.stem
            self.samples.append({
                "video_id": video_id,
                "features_path": str(pt_file),
                "continuous_label": 0.5,  # Placeholder
                "bucket_label": 2,
                "context": {},
            })

    def _scan_video_dir(self):
        """Scan directory for video files."""
        video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
        for ext in video_extensions:
            for video_file in self.video_dir.glob(f"*{ext}"):
                video_id = video_file.stem
                self.samples.append({
                    "video_id": video_id,
                    "video_path": str(video_file),
                    "continuous_label": 0.5,
                    "bucket_label": 2,
                    "context": {},
                })

    def _label_to_bucket(self, label: float) -> int:
        """Convert continuous label to bucket."""
        if label < 0.25:
            return 0
        elif label < 0.50:
            return 1
        elif label < 0.75:
            return 2
        else:
            return 3

    def __len__(self) -> int:
        return len(self.samples)

    def _load_features(self, sample: Dict) -> torch.Tensor:
        """Load or extract features for a sample."""
        # Try pre-extracted features first
        if "features_path" in sample and sample["features_path"]:
            features_path = Path(sample["features_path"])
            if features_path.exists():
                return torch.load(features_path)

        # Check cache
        if self.features_dir and self.cache_features:
            cache_path = self.features_dir / f"{sample['video_id']}.pt"
            if cache_path.exists():
                return torch.load(cache_path)

        # Extract from video
        if "video_path" in sample and sample["video_path"]:
            if self.feature_extractor is None:
                self.feature_extractor = create_feature_extractor(use_videomae=True)

            features = self.feature_extractor.extract_features(
                sample["video_path"],
                end_time=self.max_seq_len,
            )

            # Cache if enabled
            if self.features_dir and self.cache_features:
                self.features_dir.mkdir(parents=True, exist_ok=True)
                cache_path = self.features_dir / f"{sample['video_id']}.pt"
                torch.save(features, cache_path)

            return features

        raise ValueError(f"No features or video path for sample: {sample['video_id']}")

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        sample = self.samples[idx]

        # Load features
        features = self._load_features(sample)
        duration = min(features.shape[0], self.max_seq_len)

        # Truncate or pad
        if features.shape[0] > self.max_seq_len:
            features = features[:self.max_seq_len]
        elif features.shape[0] < self.max_seq_len:
            padding = torch.zeros(
                self.max_seq_len - features.shape[0],
                features.shape[1],
            )
            features = torch.cat([features, padding], dim=0)

        # Create mask
        mask = torch.zeros(self.max_seq_len, dtype=torch.bool)
        mask[duration:] = True

        # Parse context
        context = sample.get("context", {})
        context_continuous = torch.tensor([
            context.get("likes", 0),
            context.get("shares", 0),
            context.get("comments", 0),
            context.get("views", 0),
        ], dtype=torch.float32)

        platform_map = {"tiktok": 0, "youtube": 1, "instagram": 2, "facebook": 3, "twitter": 4}
        platform = platform_map.get(context.get("platform", "youtube"), 1)
        time_bucket = context.get("posting_hour", 12)

        return {
            "video_features": features,
            "video_mask": mask,
            "context_continuous": context_continuous,
            "context_platform": torch.tensor(platform, dtype=torch.long),
            "context_time_bucket": torch.tensor(time_bucket, dtype=torch.long),
            "continuous_label": torch.tensor(sample["continuous_label"], dtype=torch.float32),
            "bucket_label": torch.tensor(sample["bucket_label"], dtype=torch.long),
            "duration": torch.tensor(duration, dtype=torch.long),
            "video_id": sample["video_id"],
        }


def extract_and_save_features(
    video_dir: Union[str, Path],
    output_dir: Union[str, Path],
    use_videomae: bool = True,
    max_duration: int = 60,
    device: Optional[str] = None,
):
    """
    Pre-extract and save features for all videos in a directory.

    Args:
        video_dir: Directory containing video files
        output_dir: Directory to save feature files
        use_videomae: Use VideoMAE (recommended) or simple extractor
        max_duration: Maximum video duration to process
        device: Device for VideoMAE
    """
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create extractor
    extractor = create_feature_extractor(use_videomae=use_videomae, device=device)

    # Find video files
    video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    video_files = []
    for ext in video_extensions:
        video_files.extend(video_dir.glob(f"*{ext}"))

    print(f"Found {len(video_files)} videos")

    # Process each video
    for video_path in video_files:
        output_path = output_dir / f"{video_path.stem}.pt"

        if output_path.exists():
            print(f"Skipping {video_path.name} (already processed)")
            continue

        try:
            print(f"Processing {video_path.name}...")
            features = extractor.extract_features(
                video_path,
                end_time=max_duration,
            )
            torch.save(features, output_path)
            print(f"  Saved: {output_path.name} ({features.shape[0]} seconds)")

        except Exception as e:
            print(f"  Error: {e}")

    print("Done!")


def create_metadata_template(
    video_dir: Union[str, Path],
    output_file: Union[str, Path],
):
    """
    Create a metadata JSON template for videos.

    Args:
        video_dir: Directory containing videos
        output_file: Output JSON file path
    """
    video_dir = Path(video_dir)
    output_file = Path(output_file)

    video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    video_files = []
    for ext in video_extensions:
        video_files.extend(video_dir.glob(f"*{ext}"))

    metadata = []
    for video_path in video_files:
        metadata.append({
            "video_id": video_path.stem,
            "video_path": str(video_path),
            "label": 0.5,  # Fill in actual engagement rate
            "context": {
                "platform": "youtube",  # tiktok, youtube, instagram, facebook, twitter
                "likes": 0,
                "shares": 0,
                "comments": 0,
                "views": 0,
                "posting_hour": 12,
            }
        })

    with open(output_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Created metadata template: {output_file}")
    print(f"Contains {len(metadata)} entries")
    print("Please fill in the 'label' and 'context' fields for each video")
