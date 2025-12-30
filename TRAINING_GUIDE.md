# Training Guide

This guide explains how to train the Video Performance Prediction model, with a focus on simplified options for CPU users.

## Quick Start

### For CPU Users (Recommended)

```bash
# Fastest option - ~10-20 minutes
python scripts/train_quick.py

# Even faster test - ~2-5 minutes
python scripts/train_quick.py --mode minimal
```

### For GPU Users

```bash
# Full training with GPU
python scripts/train.py --epochs 100 --batch_size 32
```

## Understanding the Training Process

### What Happens During Training

1. **Data Generation**: Synthetic data is automatically generated (no real videos needed!)
2. **Forward Pass**: Video features flow through the model architecture
3. **Loss Calculation**: Five losses are combined:
   - Regression loss (MSE): Predicts continuous performance score
   - Ranking loss: Learns to compare videos
   - Bucketing loss: Classifies into Low/Medium/High/Viral
   - View count loss: Predicts number of views (log-space)
   - View bucket loss: Classifies into view tiers (<1K to 1M+)
4. **Backpropagation**: Model weights are updated
5. **Early Stopping**: Training stops when validation loss plateaus

### Model Architecture

```
Video Features (1536-d per second)
        │
        ▼
┌───────────────────┐
│   Visual Tower    │  ← Temporal Transformer
│ (analyzes video)  │
└───────────────────┘
        │
        ▼
┌───────────────────┐     ┌──────────────────┐
│   Late Fusion     │ ◄── │  Context Tower   │
│ (combines info)   │     │ (likes, platform)│
└───────────────────┘     └──────────────────┘
        │
        ▼
┌───────────────────┐
│   Output Heads    │
│ - Regression      │  → Performance score (0-1)
│ - Ranking         │  → Comparison score
│ - Bucketing       │  → Low/Medium/High/Viral
│ - View Count      │  → Predicted views (50K, 1M, etc.)
│ - View Bucket     │  → <1K / 1K-10K / 10K-100K / 100K-1M / 1M+
└───────────────────┘
```

## Training Modes

### Using train_quick.py (Simplified)

The `train_quick.py` script provides three preset modes optimized for different needs:

| Mode | Time (CPU) | Samples | Model Size | Use Case |
|------|------------|---------|------------|----------|
| `minimal` | ~2-5 min | 500 | Tiny | Quick test, verify setup |
| `standard` | ~10-20 min | 2,000 | Small | Balanced, recommended for CPU |
| `full` | ~30-60 min | 5,000 | Medium | Best quality on CPU |

```bash
# Minimal - just to test the pipeline
python scripts/train_quick.py --mode minimal

# Standard - good balance (default)
python scripts/train_quick.py --mode standard

# Full - best quality
python scripts/train_quick.py --mode full
```

### Using train.py (Full Control)

For complete control over training parameters:

```bash
python scripts/train.py \
    --epochs 20 \
    --batch_size 16 \
    --train_samples 2000 \
    --val_samples 500 \
    --visual_hidden_dim 256 \
    --num_transformer_layers 2 \
    --num_attention_heads 4 \
    --num_workers 0 \
    --no_amp \
    --patience 5
```

### Key Parameters Explained

| Parameter | Default | CPU Recommendation | Description |
|-----------|---------|-------------------|-------------|
| `--epochs` | 100 | 20 | Number of training passes |
| `--batch_size` | 32 | 16 | Samples per batch |
| `--train_samples` | 10000 | 2000 | Training data size |
| `--visual_hidden_dim` | 512 | 256 | Model width |
| `--num_transformer_layers` | 4 | 2 | Model depth |
| `--num_workers` | 4 | 0 | Data loading workers |
| `--no_amp` | False | True | Disable mixed precision |
| `--patience` | 10 | 5 | Early stopping patience |

## CPU-Specific Tips

### Why CPU Training is Different

1. **No Mixed Precision**: Use `--no_amp` flag (GPU-only feature)
2. **Single-threaded Data Loading**: Use `--num_workers 0` on Windows
3. **Smaller Batches**: CPU memory is typically more limited
4. **Smaller Model**: Reduces computation time significantly

### Recommended CPU Settings

```bash
python scripts/train.py \
    --epochs 20 \
    --batch_size 16 \
    --train_samples 2000 \
    --visual_hidden_dim 256 \
    --num_transformer_layers 2 \
    --num_workers 0 \
    --no_amp \
    --patience 5
```

Or simply:

```bash
python scripts/train_quick.py  # Uses all these settings automatically
```

## After Training

### Where Are My Models?

```
checkpoints/
├── best.pt          # Best model (use this!)
├── epoch_5.pt       # Periodic checkpoints
├── epoch_10.pt
└── ...
```

### Using Your Trained Model

```bash
# Make predictions on a video
python scripts/predict_video.py video.mp4 --checkpoint checkpoints/best.pt

# Run demo with trained model
python scripts/demo.py --synthetic
```

### Programmatic Usage

```python
from src.models.full_model import VideoPerformancePredictor
from src.inference.predictor import Predictor
import torch

# Load trained model
model = VideoPerformancePredictor(
    visual_hidden_dim=256,  # Match your training config
    num_transformer_layers=2,
)

checkpoint = torch.load("checkpoints/best.pt", map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])

# Create predictor
predictor = Predictor(model=model, device="cpu")

# Make prediction
result = predictor.predict_single(video_features)
print(f"Score: {result['regression_score']:.2f}")
print(f"Category: {result['predicted_bucket']}")

# View count prediction (if available)
if "predicted_views" in result:
    print(f"Predicted Views: {result['predicted_views']['formatted']}")
    print(f"View Tier: {result['predicted_views']['bucket']}")
```

## Pre-trained Models

### Checking Available Models

```bash
python scripts/download_pretrained.py --list
python scripts/download_pretrained.py --status
```

### Downloading (When Available)

```bash
python scripts/download_pretrained.py --model lite
```

### Training as Fallback

```bash
# Automatically train if download unavailable
python scripts/download_pretrained.py --model lite --train-fallback
```

## Monitoring Training

### TensorBoard

```bash
# Start TensorBoard
tensorboard --logdir logs

# Open in browser: http://localhost:6006
```

### What to Look For

1. **Loss curves**: Should decrease over time
2. **Validation metrics**: Should improve, then plateau
3. **Learning rate**: Should decay over time

## Troubleshooting

### Common Issues

| Problem | Solution |
|---------|----------|
| Out of memory | Reduce `--batch_size` to 8 |
| Training too slow | Use `--mode minimal` for testing |
| Windows multiprocessing error | Use `--num_workers 0` |
| Poor results | Try more epochs or larger model |
| NaN losses | Reduce learning rate (`--learning_rate 5e-5`) |

### Getting Help

1. Check the error message carefully
2. Try `--mode minimal` first to verify setup
3. Check [README.md](README.md) for general documentation
4. Open an issue on the project repository

## Configuration Reference

### LiteModelConfig (CPU-optimized)

```python
visual_hidden_dim: 256    # Reduced from 512
num_transformer_layers: 2  # Reduced from 4
num_attention_heads: 4     # Reduced from 8
max_seq_len: 60           # Reduced from 300
```

### LiteTrainingConfig (CPU-optimized)

```python
batch_size: 16            # Reduced from 32
num_workers: 0            # CPU-friendly
train_samples: 2000       # Reduced from 10000
max_epochs: 20            # Reduced from 100
patience: 5               # Reduced from 10
use_amp: False            # Disabled for CPU
```

## Summary

| Goal | Command |
|------|---------|
| Quick test | `python scripts/train_quick.py --mode minimal` |
| CPU training | `python scripts/train_quick.py` |
| GPU training | `python scripts/train.py` |
| Check pretrained | `python scripts/download_pretrained.py --status` |
| Use trained model | `python scripts/predict_video.py video.mp4 --checkpoint checkpoints/best.pt` |
