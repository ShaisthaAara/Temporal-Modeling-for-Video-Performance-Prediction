"""Pretrained model utilities.

This module provides functions for downloading, loading, and managing
pretrained model checkpoints.

Example:
    >>> from src.utils.pretrained import load_pretrained_model
    >>> model, config = load_pretrained_model("lite")
    >>> # Make predictions with the pretrained model
"""

import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
from urllib.request import urlretrieve
from urllib.error import URLError, HTTPError

import torch

# Add project root to path if needed
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


# Registry of available pretrained models
# Format: model_name -> {url, sha256, description, config}
PRETRAINED_MODELS: Dict[str, Dict[str, Any]] = {
    "lite": {
        "url": None,  # To be filled when model is uploaded
        "sha256": None,
        "description": "Lightweight model for CPU inference (~2M params)",
        "config": {
            "visual_hidden_dim": 256,
            "num_transformer_layers": 2,
            "num_attention_heads": 4,
            "max_seq_len": 60,
        },
    },
    "standard": {
        "url": None,  # To be filled when model is uploaded
        "sha256": None,
        "description": "Standard model with balanced speed/quality (~5M params)",
        "config": {
            "visual_hidden_dim": 384,
            "num_transformer_layers": 3,
            "num_attention_heads": 6,
            "max_seq_len": 120,
        },
    },
    "full": {
        "url": None,  # To be filled when model is uploaded
        "sha256": None,
        "description": "Full-sized model for best quality (~10M params)",
        "config": {
            "visual_hidden_dim": 512,
            "num_transformer_layers": 4,
            "num_attention_heads": 8,
            "max_seq_len": 300,
        },
    },
}


def get_checkpoint_dir() -> Path:
    """Get the directory for storing checkpoints.

    Returns:
        Path: Directory path for checkpoints
    """
    checkpoint_dir = project_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir


def get_checkpoint_path(model_name: str = "lite") -> Path:
    """Get the path where a pretrained checkpoint should be stored.

    Args:
        model_name: Name of the model ("lite", "standard", "full")

    Returns:
        Path: Full path to the checkpoint file
    """
    if model_name not in PRETRAINED_MODELS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: {list(PRETRAINED_MODELS.keys())}"
        )
    return get_checkpoint_dir() / f"pretrained_{model_name}.pt"


def list_available_models() -> Dict[str, str]:
    """List all available pretrained models with descriptions.

    Returns:
        Dict mapping model names to their descriptions
    """
    return {
        name: info["description"]
        for name, info in PRETRAINED_MODELS.items()
    }


def _compute_sha256(filepath: Path) -> str:
    """Compute SHA256 hash of a file.

    Args:
        filepath: Path to the file

    Returns:
        Hexadecimal SHA256 hash string
    """
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def _download_with_progress(url: str, destination: Path) -> None:
    """Download a file with progress indication.

    Args:
        url: URL to download from
        destination: Path to save the file
    """
    def progress_hook(count, block_size, total_size):
        percent = min(100, count * block_size * 100 // total_size)
        print(f"\rDownloading: {percent}%", end="", flush=True)

    try:
        urlretrieve(url, destination, progress_hook)
        print()  # New line after progress
    except (URLError, HTTPError) as e:
        if destination.exists():
            destination.unlink()
        raise RuntimeError(f"Failed to download: {e}")


def download_checkpoint(
    model_name: str = "lite",
    force: bool = False,
    verify: bool = True,
) -> Path:
    """Download a pretrained checkpoint.

    Args:
        model_name: Name of the model to download
        force: If True, download even if file exists
        verify: If True, verify SHA256 checksum after download

    Returns:
        Path to the downloaded checkpoint

    Raises:
        ValueError: If model_name is not recognized
        RuntimeError: If download fails or checksum doesn't match
    """
    if model_name not in PRETRAINED_MODELS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: {list(PRETRAINED_MODELS.keys())}"
        )

    model_info = PRETRAINED_MODELS[model_name]
    checkpoint_path = get_checkpoint_path(model_name)

    # Check if URL is available
    if model_info["url"] is None:
        raise RuntimeError(
            f"Pretrained model '{model_name}' is not yet available for download.\n"
            f"You can train your own using:\n"
            f"  python scripts/train_quick.py --mode {model_name}\n"
            f"\nOr check the project repository for updates."
        )

    # Check if already downloaded
    if checkpoint_path.exists() and not force:
        if verify and model_info["sha256"]:
            actual_hash = _compute_sha256(checkpoint_path)
            if actual_hash == model_info["sha256"]:
                print(f"Checkpoint already exists and verified: {checkpoint_path}")
                return checkpoint_path
            else:
                print("Existing checkpoint failed verification, re-downloading...")
        else:
            print(f"Checkpoint already exists: {checkpoint_path}")
            return checkpoint_path

    # Download
    print(f"Downloading {model_name} model...")
    print(f"  From: {model_info['url']}")
    print(f"  To: {checkpoint_path}")

    _download_with_progress(model_info["url"], checkpoint_path)

    # Verify checksum
    if verify and model_info["sha256"]:
        actual_hash = _compute_sha256(checkpoint_path)
        if actual_hash != model_info["sha256"]:
            checkpoint_path.unlink()
            raise RuntimeError(
                f"Checksum mismatch! Expected {model_info['sha256']}, "
                f"got {actual_hash}"
            )
        print("Checksum verified successfully.")

    print(f"Downloaded successfully: {checkpoint_path}")
    return checkpoint_path


def load_pretrained_model(
    model_name: str = "lite",
    device: Optional[str] = None,
    download: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a pretrained model.

    Args:
        model_name: Name of the model to load
        device: Device to load model on ("cpu", "cuda", or None for auto)
        download: If True, download checkpoint if not found locally

    Returns:
        Tuple of (model, config_dict)

    Raises:
        ValueError: If model_name is not recognized
        FileNotFoundError: If checkpoint not found and download=False
    """
    from src.models.full_model import VideoPerformancePredictor

    if model_name not in PRETRAINED_MODELS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: {list(PRETRAINED_MODELS.keys())}"
        )

    checkpoint_path = get_checkpoint_path(model_name)
    model_info = PRETRAINED_MODELS[model_name]

    # Handle missing checkpoint
    if not checkpoint_path.exists():
        # Check for locally trained model
        local_best = get_checkpoint_dir() / "best.pt"
        if local_best.exists():
            print(f"Using locally trained model: {local_best}")
            checkpoint_path = local_best
        elif download and model_info["url"]:
            checkpoint_path = download_checkpoint(model_name)
        else:
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}\n"
                f"Train a model first using:\n"
                f"  python scripts/train_quick.py --mode {model_name}"
            )

    # Determine device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create model with appropriate config
    config = model_info["config"]
    model = VideoPerformancePredictor(
        video_input_dim=1536,
        visual_hidden_dim=config["visual_hidden_dim"],
        num_transformer_layers=config["num_transformer_layers"],
        num_attention_heads=config["num_attention_heads"],
        max_seq_len=config["max_seq_len"],
        dropout=0.1,
    )

    # Load weights
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Handle different checkpoint formats
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    print(f"Model loaded successfully on {device}")
    return model, config


def save_as_pretrained(
    checkpoint_path: Path,
    model_name: str,
    model_config: Dict[str, Any],
) -> Path:
    """Save a trained checkpoint in the pretrained format.

    This function copies a checkpoint to the pretrained location and
    computes its SHA256 hash for verification.

    Args:
        checkpoint_path: Path to the source checkpoint
        model_name: Name to save as ("lite", "standard", "full")
        model_config: Model configuration dict

    Returns:
        Path to the saved pretrained checkpoint
    """
    import shutil

    if model_name not in PRETRAINED_MODELS:
        raise ValueError(
            f"Unknown model name: {model_name}. "
            f"Use one of: {list(PRETRAINED_MODELS.keys())}"
        )

    dest_path = get_checkpoint_path(model_name)

    # Copy checkpoint
    shutil.copy2(checkpoint_path, dest_path)

    # Compute hash
    sha256 = _compute_sha256(dest_path)

    print(f"Saved pretrained checkpoint: {dest_path}")
    print(f"SHA256: {sha256}")
    print(f"\nTo register this model for distribution, add to PRETRAINED_MODELS:")
    print(f'  "{model_name}": {{')
    print(f'      "url": "YOUR_DOWNLOAD_URL",')
    print(f'      "sha256": "{sha256}",')
    print(f"      ...")
    print(f"  }}")

    return dest_path


def check_pretrained_availability() -> Dict[str, bool]:
    """Check which pretrained models are available locally.

    Returns:
        Dict mapping model names to availability status
    """
    return {
        name: get_checkpoint_path(name).exists()
        for name in PRETRAINED_MODELS
    }
