#!/usr/bin/env python
"""
Training script for Video Performance Prediction model.

Usage:
    python scripts/train.py
    python scripts/train.py --epochs 50 --batch_size 64
    python scripts/train.py --resume checkpoints/epoch_10.pt
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from configs.model_config import ModelConfig, TrainingConfig
from src.data.dataloader import create_dataloaders
from src.models.full_model import VideoPerformancePredictor
from src.losses.combined_loss import CombinedLoss
from src.training.trainer import Trainer
from src.training.evaluator import compute_metrics_summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Video Performance Prediction model"
    )

    # Data
    parser.add_argument(
        "--train_samples", type=int, default=10000,
        help="Number of training samples"
    )
    parser.add_argument(
        "--val_samples", type=int, default=2000,
        help="Number of validation samples"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help="Data loader workers"
    )
    parser.add_argument(
        "--max_seq_len", type=int, default=60,
        help="Maximum video length in seconds"
    )

    # Model
    parser.add_argument(
        "--visual_hidden_dim", type=int, default=512,
        help="Visual tower hidden dimension"
    )
    parser.add_argument(
        "--num_transformer_layers", type=int, default=4,
        help="Number of transformer layers"
    )
    parser.add_argument(
        "--num_attention_heads", type=int, default=8,
        help="Number of attention heads"
    )
    parser.add_argument(
        "--dropout", type=float, default=0.1,
        help="Dropout rate"
    )

    # Training
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.01,
        help="Weight decay"
    )
    parser.add_argument(
        "--warmup_steps", type=int, default=1000,
        help="LR warmup steps"
    )
    parser.add_argument(
        "--patience", type=int, default=10,
        help="Early stopping patience"
    )

    # Loss weights
    parser.add_argument(
        "--regression_weight", type=float, default=1.0,
        help="Weight for regression loss"
    )
    parser.add_argument(
        "--ranking_weight", type=float, default=1.0,
        help="Weight for ranking loss"
    )
    parser.add_argument(
        "--bucketing_weight", type=float, default=1.0,
        help="Weight for bucketing loss"
    )

    # Checkpoints
    parser.add_argument(
        "--checkpoint_dir", type=str, default="checkpoints",
        help="Checkpoint directory"
    )
    parser.add_argument(
        "--log_dir", type=str, default="logs",
        help="TensorBoard log directory"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from"
    )

    # Device
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device (cuda/cpu/auto)"
    )
    parser.add_argument(
        "--no_amp", action="store_true",
        help="Disable automatic mixed precision"
    )

    # Seed
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Set seeds
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 60)
    print("Video Performance Prediction - Training")
    print("=" * 60)

    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader, _ = create_dataloaders(
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")

    # Create model
    print("\nCreating model...")
    model = VideoPerformancePredictor(
        video_input_dim=1536,
        visual_hidden_dim=args.visual_hidden_dim,
        num_transformer_layers=args.num_transformer_layers,
        num_attention_heads=args.num_attention_heads,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Create loss function
    loss_fn = CombinedLoss(
        regression_weight=args.regression_weight,
        ranking_weight=args.ranking_weight,
        bucketing_weight=args.bucketing_weight,
    )

    # Create trainer
    print("\nInitializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        patience=args.patience,
        device=args.device,
        use_amp=not args.no_amp,
    )

    # Resume from checkpoint if specified
    if args.resume:
        print(f"\nResuming from: {args.resume}")
        trainer.load_checkpoint(args.resume)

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
        print(f"\nLoading best model from: {best_checkpoint}")
        checkpoint = torch.load(best_checkpoint, map_location=trainer.device)
        model.load_state_dict(checkpoint["model_state_dict"])

        _, final_metrics = trainer.evaluator.evaluate(val_loader, loss_fn)
        print("\nFinal Validation Metrics:")
        print(compute_metrics_summary(final_metrics))

    print(f"\nCheckpoints saved to: {args.checkpoint_dir}")
    print(f"TensorBoard logs: {args.log_dir}")
    print("\nTo view training curves, run:")
    print(f"  tensorboard --logdir {args.log_dir}")


if __name__ == "__main__":
    main()
