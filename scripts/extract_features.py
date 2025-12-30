#!/usr/bin/env python
"""
Extract VideoMAE features from video files.

Pre-extracting features is recommended for training as it's much faster
than extracting on-the-fly during training.

Usage:
    python scripts/extract_features.py videos/ --output features/
    python scripts/extract_features.py video.mp4 --output features/
    python scripts/extract_features.py videos/ --simple  # Without GPU
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from src.data.video_processor import create_feature_extractor
from src.data.video_dataset import extract_and_save_features, create_metadata_template


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract video features using VideoMAE"
    )

    parser.add_argument(
        "input",
        type=str,
        help="Video file or directory containing videos"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="features",
        help="Output directory for feature files"
    )
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Use simple extractor (no GPU/VideoMAE required)"
    )
    parser.add_argument(
        "--max_duration",
        type=int,
        default=60,
        help="Maximum video duration to process (seconds)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for VideoMAE (cuda/cpu)"
    )
    parser.add_argument(
        "--create_metadata",
        action="store_true",
        help="Create metadata JSON template"
    )

    return parser.parse_args()


def extract_single_video(
    video_path: str,
    output_dir: str,
    use_videomae: bool = True,
    max_duration: int = 60,
    device: str = None,
):
    """Extract features from a single video."""
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{video_path.stem}.pt"

    if output_path.exists():
        print(f"Features already exist: {output_path}")
        features = torch.load(output_path)
        print(f"Shape: {features.shape}")
        return features

    print(f"Extracting features from: {video_path}")

    extractor = create_feature_extractor(
        use_videomae=use_videomae,
        device=device,
    )

    features = extractor.extract_features(
        video_path,
        end_time=max_duration,
    )

    torch.save(features, output_path)
    print(f"Saved to: {output_path}")
    print(f"Shape: {features.shape} ({features.shape[0]} seconds, {features.shape[1]}-d)")

    return features


def main():
    args = parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)

    if args.create_metadata:
        if input_path.is_dir():
            metadata_file = output_dir / "metadata.json"
            create_metadata_template(input_path, metadata_file)
        else:
            print("--create_metadata requires a directory input")
        return

    use_videomae = not args.simple
    print(f"Feature extractor: {'VideoMAE' if use_videomae else 'Simple (histogram-based)'}")

    if input_path.is_dir():
        # Process directory
        extract_and_save_features(
            video_dir=input_path,
            output_dir=output_dir,
            use_videomae=use_videomae,
            max_duration=args.max_duration,
            device=args.device,
        )
    else:
        # Process single video
        extract_single_video(
            video_path=input_path,
            output_dir=output_dir,
            use_videomae=use_videomae,
            max_duration=args.max_duration,
            device=args.device,
        )


if __name__ == "__main__":
    main()
