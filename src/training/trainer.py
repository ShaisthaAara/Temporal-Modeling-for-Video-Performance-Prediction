"""
Training loop for Video Performance Prediction model.

Handles:
- Multi-task training with combined loss
- Learning rate scheduling
- Checkpointing
- Logging to TensorBoard
- Early stopping
"""

import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Optional, Callable
from tqdm import tqdm
import json
from pathlib import Path

from ..models.full_model import VideoPerformancePredictor
from ..losses.combined_loss import CombinedLoss
from ..data.dataloader import create_intra_batch_pairs
from .evaluator import Evaluator


class Trainer:
    """
    Trainer for Video Performance Prediction model.

    Handles the complete training loop with support for:
    - Multi-task learning
    - Gradient accumulation
    - Mixed precision training
    - Checkpointing and resumption
    - Early stopping
    """

    def __init__(
        self,
        model: VideoPerformancePredictor,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: CombinedLoss,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 1000,
        max_epochs: int = 100,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "logs",
        log_every_n_steps: int = 100,
        eval_every_n_epochs: int = 1,
        save_every_n_epochs: int = 5,
        patience: int = 10,
        min_delta: float = 1e-4,
        device: Optional[str] = None,
        use_amp: bool = True,
    ):
        """
        Initialize trainer.

        Args:
            model: VideoPerformancePredictor model
            train_loader: Training data loader
            val_loader: Validation data loader
            loss_fn: Combined loss function
            learning_rate: Initial learning rate
            weight_decay: L2 regularization
            warmup_steps: LR warmup steps
            max_epochs: Maximum training epochs
            gradient_accumulation_steps: Steps to accumulate gradients
            max_grad_norm: Gradient clipping norm
            checkpoint_dir: Directory for checkpoints
            log_dir: Directory for TensorBoard logs
            log_every_n_steps: Logging frequency
            eval_every_n_epochs: Evaluation frequency
            save_every_n_epochs: Checkpoint frequency
            patience: Early stopping patience
            min_delta: Minimum improvement for early stopping
            device: Device to use ('cuda', 'cpu', or None for auto)
            use_amp: Use automatic mixed precision
        """
        # Device setup
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Model
        self.model = model.to(self.device)

        # Data
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Loss
        self.loss_fn = loss_fn

        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # Learning rate scheduler (warmup + cosine decay)
        total_steps = max_epochs * len(train_loader) // gradient_accumulation_steps
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        decay_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=learning_rate * 0.1,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_steps],
        )

        # Training config
        self.max_epochs = max_epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.log_every_n_steps = log_every_n_steps
        self.eval_every_n_epochs = eval_every_n_epochs
        self.save_every_n_epochs = save_every_n_epochs

        # Mixed precision
        self.use_amp = use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None

        # Checkpointing
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Logging
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)

        # Early stopping
        self.patience = patience
        self.min_delta = min_delta
        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0

        # Evaluator
        self.evaluator = Evaluator(model, self.device)

        # Training state
        self.global_step = 0
        self.current_epoch = 0

    def train(self) -> Dict:
        """
        Run the complete training loop.

        Returns:
            Dict with training history
        """
        history = {
            "train_loss": [],
            "val_loss": [],
            "val_metrics": [],
        }

        print(f"Starting training on {self.device}")
        print(f"Total epochs: {self.max_epochs}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"Training samples: {len(self.train_loader.dataset)}")

        for epoch in range(self.current_epoch, self.max_epochs):
            self.current_epoch = epoch

            # Training epoch
            train_loss = self._train_epoch(epoch)
            history["train_loss"].append(train_loss)

            # Validation
            if (epoch + 1) % self.eval_every_n_epochs == 0:
                val_loss, val_metrics = self._validate(epoch)
                history["val_loss"].append(val_loss)
                history["val_metrics"].append(val_metrics)

                # Early stopping check
                if val_loss < self.best_val_loss - self.min_delta:
                    self.best_val_loss = val_loss
                    self.epochs_without_improvement = 0
                    self._save_checkpoint("best.pt", is_best=True)
                else:
                    self.epochs_without_improvement += 1

                if self.epochs_without_improvement >= self.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            # Save checkpoint
            if (epoch + 1) % self.save_every_n_epochs == 0:
                self._save_checkpoint(f"epoch_{epoch + 1}.pt")

        # Final save
        self._save_checkpoint("final.pt")
        self.writer.close()

        return history

    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        progress = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{self.max_epochs}",
            leave=False,
        )

        for batch_idx, batch in enumerate(progress):
            loss = self._train_step(batch)
            total_loss += loss
            num_batches += 1

            # Update progress bar
            progress.set_postfix({"loss": f"{loss:.4f}"})

            # Logging
            if self.global_step % self.log_every_n_steps == 0:
                self.writer.add_scalar("train/loss", loss, self.global_step)
                self.writer.add_scalar(
                    "train/lr",
                    self.scheduler.get_last_lr()[0],
                    self.global_step,
                )

        avg_loss = total_loss / num_batches
        self.writer.add_scalar("train/epoch_loss", avg_loss, epoch)
        print(f"Epoch {epoch + 1} - Train Loss: {avg_loss:.4f}")

        return avg_loss

    def _train_step(self, batch: Dict) -> float:
        """Single training step."""
        # Move to device
        video_features = batch["video_features"].to(self.device)
        video_mask = batch["video_mask"].to(self.device)
        context_continuous = batch["context_continuous"].to(self.device)
        context_categorical = {
            k: v.to(self.device) for k, v in batch["context_categorical"].items()
        }
        continuous_label = batch["continuous_label"].to(self.device)
        bucket_label = batch["bucket_label"].to(self.device)

        # View prediction labels (if available)
        view_count_label = None
        view_bucket_label = None
        if "view_count_label" in batch:
            view_count_label = batch["view_count_label"].to(self.device)
        if "view_bucket_label" in batch:
            view_bucket_label = batch["view_bucket_label"].to(self.device)

        # Create ranking pairs within batch
        pair_data = create_intra_batch_pairs(batch)
        if pair_data:
            pair_data = {k: v.to(self.device) for k, v in pair_data.items()}

        # Forward pass with mixed precision
        with torch.amp.autocast('cuda', enabled=self.use_amp):
            predictions, _ = self.model(
                video_features,
                context_continuous,
                context_categorical,
                video_mask,
            )

            # Build targets dict
            targets = {
                "continuous": continuous_label,
                "bucket_label": bucket_label,
            }
            if view_count_label is not None:
                targets["view_count_label"] = view_count_label
            if view_bucket_label is not None:
                targets["view_bucket_label"] = view_bucket_label

            losses = self.loss_fn(
                predictions,
                targets,
                pair_data,
            )
            loss = losses["total"] / self.gradient_accumulation_steps

        # Backward pass
        if self.use_amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        # Gradient update
        if (self.global_step + 1) % self.gradient_accumulation_steps == 0:
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad()

        self.global_step += 1

        return losses["total"].item()

    def _validate(self, epoch: int):
        """Run validation."""
        val_loss, metrics = self.evaluator.evaluate(
            self.val_loader,
            self.loss_fn,
        )

        # Log metrics
        self.writer.add_scalar("val/loss", val_loss, epoch)
        for name, value in metrics.items():
            self.writer.add_scalar(f"val/{name}", value, epoch)

        print(f"Epoch {epoch + 1} - Val Loss: {val_loss:.4f}")
        print(f"  Regression MSE: {metrics.get('regression_mse', 0):.4f}")
        print(f"  Bucket Accuracy: {metrics.get('bucket_accuracy', 0):.4f}")

        return val_loss, metrics

    def _save_checkpoint(self, filename: str, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
        }

        if self.use_amp:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)

        if is_best:
            print(f"Saved best model (val_loss: {self.best_val_loss:.4f})")

    def load_checkpoint(self, path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]

        if self.use_amp and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
