#!/usr/bin/env python
"""
Quick Training Script for CPU users.

This script provides a simplified, CPU-optimized training experience with
sensible defaults that work well without a GPU.

Usage:
    python scripts/train_quick.py                    # Default lite training
    python scripts/train_quick.py --mode minimal     # Very quick test (~2-5 min)
    python scripts/train_quick.py --mode standard    # Standard lite training (~10-20 min)
    python scripts/train_quick.py --mode full        # Full training (longer, better results)
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from src.data.dataloader import create_dataloaders
from src.models.full_model import VideoPerformancePredictor
from src.losses.combined_loss import CombinedLoss
from src.training.trainer import Trainer
from src.training.evaluator import compute_metrics_summary


# Predefined training configurations
TRAINING_MODES = {
    "minimal": {
        "description": "Quick test (~2-5 min on CPU)",
        "epochs": 5,
        "batch_size": 8,
        "train_samples": 500,
        "val_samples": 100,
        "visual_hidden_dim": 128,
        "num_transformer_layers": 1,
        "num_attention_heads": 2,
        "learning_rate": 1e-3,
        "patience": 3,
    },
    "standard": {
        "description": "Balanced training (~10-20 min on CPU)",
        "epochs": 20,
        "batch_size": 16,
        "train_samples": 2000,
        "val_samples": 500,
        "visual_hidden_dim": 256,
        "num_transformer_layers": 2,
        "num_attention_heads": 4,
        "learning_rate": 1e-4,
        "patience": 5,
    },
    "full": {
        "description": "Full training (~30-60 min on CPU, best results)",
        "epochs": 50,
        "batch_size": 16,
        "train_samples": 5000,
        "val_samples": 1000,
        "visual_hidden_dim": 512,
        "num_transformer_layers": 4,
        "num_attention_heads": 8,
        "learning_rate": 1e-4,
        "patience": 10,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quick training script with CPU-optimized defaults",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Training Modes:
  minimal   - Quick test (~2-5 min on CPU)
              Tiny model, few samples, just to verify everything works

  standard  - Balanced training (~10-20 min on CPU) [DEFAULT]
              Good balance of speed and quality for CPU users

  full      - Full training (~30-60 min on CPU)
              Best results, but takes longer on CPU

Examples:
  python scripts/train_quick.py                     # Standard mode
  python scripts/train_quick.py --mode minimal      # Quick test
  python scripts/train_quick.py --mode full         # Best quality
        """
    )

    parser.add_argument(
        "--mode", type=str, default="standard",
        choices=["minimal", "standard", "full"],
        help="Training mode (default: standard)"
    )
    parser.add_argument(
        "--checkpoint_dir", type=str, default="checkpoints",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--log_dir", type=str, default="logs",
        help="Directory for TensorBoard logs"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--force_cpu", action="store_true",
        help="Force CPU even if GPU is available"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Get configuration for selected mode
    config = TRAINING_MODES[args.mode]

    # Set seeds for reproducibility
    torch.manual_seed(args.seed)

    # Device selection
    if args.force_cpu or not torch.cuda.is_available():
        device = "cpu"
    else:
        device = "cuda"
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 60)
    print("Video Performance Prediction - Quick Training")
    print("=" * 60)
    print(f"\nMode: {args.mode.upper()}")
    print(f"Description: {config['description']}")
    print(f"Device: {device}")
    print()

    # Display configuration
    print("Configuration:")
    print(f"  Epochs: {config['epochs']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Training samples: {config['train_samples']}")
    print(f"  Validation samples: {config['val_samples']}")
    print(f"  Model size: {config['visual_hidden_dim']}d, {config['num_transformer_layers']} layers")
    print()

    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader, _ = create_dataloaders(
        train_samples=config["train_samples"],
        val_samples=config["val_samples"],
        batch_size=config["batch_size"],
        num_workers=0,  # CPU-friendly: no multiprocessing
        max_seq_len=60,
        seed=args.seed,
    )
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")

    # Create model
    print("\nCreating model...")
    model = VideoPerformancePredictor(
        video_input_dim=1536,
        visual_hidden_dim=config["visual_hidden_dim"],
        num_transformer_layers=config["num_transformer_layers"],
        num_attention_heads=config["num_attention_heads"],
        max_seq_len=60,
        dropout=0.1,
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    # Create loss function
    loss_fn = CombinedLoss(
        regression_weight=1.0,
        ranking_weight=1.0,
        bucketing_weight=1.0,
    )

    # Create trainer with CPU-friendly settings
    print("\nInitializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        learning_rate=config["learning_rate"],
        weight_decay=0.01,
        warmup_steps=min(500, config["train_samples"] // config["batch_size"]),
        max_epochs=config["epochs"],
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        patience=config["patience"],
        device=device,
        use_amp=False,  # Disable mixed precision for CPU
    )

    # Train
    print("\nStarting training...")
    print("-" * 60)
    history = trainer.train()

    # Final evaluation
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)

    # Load best model and evaluate
    best_checkpoint = Path(args.checkpoint_dir) / "best.pt"
    if best_checkpoint.exists():
        print(f"\nBest model saved to: {best_checkpoint}")
        checkpoint = torch.load(best_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        _, final_metrics = trainer.evaluator.evaluate(val_loader, loss_fn)
        print("\nFinal Validation Metrics:")
        print(compute_metrics_summary(final_metrics))

    print(f"\nCheckpoints saved to: {args.checkpoint_dir}/")
    print(f"TensorBoard logs: {args.log_dir}/")

    print("\n" + "-" * 60)
    print("Next Steps:")
    print("-" * 60)
    print("1. To view training curves:")
    print(f"   tensorboard --logdir {args.log_dir}")
    print()
    print("2. To make predictions:")
    print(f"   python scripts/predict_video.py video.mp4 --checkpoint {args.checkpoint_dir}/best.pt")
    print()
    print("3. To run demo with trained model:")
    print(f"   python scripts/demo.py --synthetic")


if __name__ == "__main__":
    main()
