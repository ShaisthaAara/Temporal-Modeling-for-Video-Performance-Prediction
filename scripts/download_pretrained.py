#!/usr/bin/env python
"""
Download and manage pretrained model checkpoints.

This script provides commands for downloading pretrained models and
checking their availability.

Usage:
    python scripts/download_pretrained.py                    # Download lite model
    python scripts/download_pretrained.py --model standard   # Download standard model
    python scripts/download_pretrained.py --list             # List available models
    python scripts/download_pretrained.py --status           # Check local availability
    python scripts/download_pretrained.py --train-fallback   # Train if download unavailable
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download and manage pretrained model checkpoints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/download_pretrained.py                    # Download lite model
  python scripts/download_pretrained.py --model standard   # Download standard
  python scripts/download_pretrained.py --list             # List available models
  python scripts/download_pretrained.py --status           # Check what's downloaded
  python scripts/download_pretrained.py --train-fallback   # Train if no download
        """
    )

    parser.add_argument(
        "--model", type=str, default="lite",
        choices=["lite", "standard", "full"],
        help="Model to download (default: lite)"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all available pretrained models"
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Check which models are available locally"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-download even if checkpoint exists"
    )
    parser.add_argument(
        "--no-verify", action="store_true",
        help="Skip checksum verification"
    )
    parser.add_argument(
        "--train-fallback", action="store_true",
        help="If download unavailable, train the model instead"
    )

    return parser.parse_args()


def list_models():
    """Display available pretrained models."""
    from src.utils.pretrained import list_available_models, PRETRAINED_MODELS

    print("Available Pretrained Models:")
    print("=" * 60)
    for name, description in list_available_models().items():
        info = PRETRAINED_MODELS[name]
        status = "Available" if info["url"] else "Not uploaded yet"
        print(f"\n{name}:")
        print(f"  Description: {description}")
        print(f"  Status: {status}")
        config = info["config"]
        print(f"  Config: {config['visual_hidden_dim']}d, "
              f"{config['num_transformer_layers']} layers, "
              f"{config['num_attention_heads']} heads")


def check_status():
    """Check local availability of models."""
    from src.utils.pretrained import (
        check_pretrained_availability,
        get_checkpoint_path,
        get_checkpoint_dir,
    )

    print("Local Model Status:")
    print("=" * 60)

    availability = check_pretrained_availability()
    for name, available in availability.items():
        path = get_checkpoint_path(name)
        status = "Downloaded" if available else "Not found"
        print(f"\n{name}: {status}")
        print(f"  Path: {path}")

    # Check for locally trained model
    local_best = get_checkpoint_dir() / "best.pt"
    if local_best.exists():
        print(f"\nLocally trained model found: {local_best}")
        import os
        size = os.path.getsize(local_best) / (1024 * 1024)
        print(f"  Size: {size:.1f} MB")


def download_model(model_name: str, force: bool = False, verify: bool = True):
    """Download a pretrained model."""
    from src.utils.pretrained import download_checkpoint

    print(f"Downloading pretrained model: {model_name}")
    print("=" * 60)

    try:
        path = download_checkpoint(model_name, force=force, verify=verify)
        print(f"\nSuccess! Checkpoint saved to: {path}")
        print("\nTo use this model:")
        print(f"  python scripts/predict_video.py video.mp4 --checkpoint {path}")
        return True
    except RuntimeError as e:
        print(f"\nError: {e}")
        return False


def train_fallback(model_name: str):
    """Train model as fallback when download unavailable."""
    import subprocess

    mode_mapping = {
        "lite": "minimal",
        "standard": "standard",
        "full": "full",
    }

    mode = mode_mapping.get(model_name, "standard")
    print(f"\nDownload unavailable. Training {model_name} model locally...")
    print("=" * 60)

    cmd = [sys.executable, "scripts/train_quick.py", "--mode", mode]
    print(f"Running: {' '.join(cmd)}\n")

    try:
        subprocess.run(cmd, check=True)
        print("\nTraining complete!")

        # Copy to pretrained location
        from src.utils.pretrained import save_as_pretrained, get_checkpoint_dir

        checkpoint_dir = get_checkpoint_dir()
        best_pt = checkpoint_dir / "best.pt"

        if best_pt.exists():
            from src.utils.pretrained import PRETRAINED_MODELS
            config = PRETRAINED_MODELS[model_name]["config"]
            save_as_pretrained(best_pt, model_name, config)

        return True
    except subprocess.CalledProcessError as e:
        print(f"\nTraining failed: {e}")
        return False


def main():
    args = parse_args()

    if args.list:
        list_models()
        return

    if args.status:
        check_status()
        return

    # Try to download
    success = download_model(args.model, force=args.force, verify=not args.no_verify)

    # Fallback to training if requested
    if not success and args.train_fallback:
        success = train_fallback(args.model)

    if not success:
        print("\n" + "-" * 60)
        print("Alternative options:")
        print("-" * 60)
        print("\n1. Train the model yourself:")
        print(f"   python scripts/train_quick.py --mode {args.model}")
        print("\n2. Use a locally trained model:")
        print("   python scripts/predict_video.py video.mp4 --checkpoint checkpoints/best.pt")
        print("\n3. Try with --train-fallback flag:")
        print(f"   python scripts/download_pretrained.py --model {args.model} --train-fallback")
        sys.exit(1)


if __name__ == "__main__":
    main()
