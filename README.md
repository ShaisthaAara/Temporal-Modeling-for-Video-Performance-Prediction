# Video Performance Prediction System

A modular deep learning system for predicting the real-world performance of marketing videos using temporal dynamics analysis and multimodal conditioning.

## Overview

This system predicts how well a marketing video will perform (engagement rate, virality potential) by analyzing:

- **Temporal Visual Dynamics**: How visual content evolves second-by-second (hooks, pacing, novelty decay)
- **Contextual Signals**: Platform, posting time, historical metrics
- **Multi-Task Predictions**: Regression scores, relative rankings, performance tier classification, and **view count predictions**

### Key Features

- **Temporal Transformer Architecture**: Captures "hook strength" in opening seconds and engagement patterns
- **Late Fusion Design**: Prevents context from polluting visual representation learning
- **Five Prediction Modes**: Regression, Ranking, Bucketing (Low/Medium/High/Viral), View Count, and View Tier
- **Popularity Prediction**: Estimates view count with range (e.g., "50K - 200K views") and tier classification
- **LLM Explanation Layer**: Translates model outputs to natural language insights
- **VideoMAE Integration**: State-of-the-art video feature extraction

---

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage Guide](#usage-guide)
  - [Training](#training)
  - [Feature Extraction](#feature-extraction)
  - [Prediction](#prediction)
  - [Batch Processing](#batch-processing)
- [Configuration Options](#configuration-options)
- [Architecture Details](#architecture-details)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)

---

## Installation

### Prerequisites

- Python 3.9+
- CUDA 11.8+ (recommended for GPU acceleration)
- 8GB+ RAM (16GB recommended)
- GPU with 6GB+ VRAM (for VideoMAE feature extraction)

### Step 1: Clone and Setup Environment

```bash
# Clone the repository
cd Temporal_Dynamics_Modular_Prediction

# Create virtual environment
python -m venv venv

# Activate environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
# Install all dependencies
pip install -r requirements.txt
```

#### Dependency Groups

| Category | Packages | Purpose |
|----------|----------|---------|
| Core ML | torch, torchvision, transformers | Model training and inference |
| Video Processing | opencv-python, decord, Pillow | Video loading and frame extraction |
| Training | tensorboard, tqdm | Progress tracking and visualization |
| Configuration | pyyaml, pydantic | Config management |
| LLM Integration | openai | Natural language explanations |
| Testing | pytest, pytest-cov | Unit and integration tests |

### Step 3: Verify Installation

```bash
# Run demo with synthetic data (no GPU required)
python scripts/demo.py --synthetic

# Run tests
pytest tests/ -v
```

### Optional: GPU Setup for VideoMAE

For optimal performance with real videos:

```bash
# Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Verify CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## Quick Start

### 1. Run Demo (No Video Required)

```bash
python scripts/demo.py --synthetic
```

This demonstrates the full pipeline with synthetic data.

### 2. Train on Synthetic Data

```bash
python scripts/train.py --epochs 50 --batch_size 32
```

### 3. Predict on Real Video

```bash
# Extract features and predict
python scripts/predict_video.py path/to/video.mp4 --explain
```

### 4. View Training Progress

```bash
tensorboard --logdir logs/
```

---

## Project Structure

```
Temporal_Dynamics_Modular_Prediction/
├── README.md                         # This file
├── DOCUMENTATION.md                  # Detailed technical documentation
├── requirements.txt                  # Python dependencies
│
├── configs/                          # Configuration
│   ├── __init__.py
│   └── model_config.py              # Model and training hyperparameters
│
├── src/                              # Source code
│   ├── __init__.py
│   │
│   ├── data/                         # Data handling
│   │   ├── synthetic_generator.py   # Generate training data
│   │   ├── video_processor.py       # VideoMAE feature extraction
│   │   ├── video_dataset.py         # Real video dataset
│   │   ├── dataset.py               # PyTorch Dataset
│   │   └── dataloader.py            # DataLoader factory
│   │
│   ├── models/                       # Neural network modules
│   │   ├── components/
│   │   │   ├── positional_encoding.py
│   │   │   └── attention_pooling.py
│   │   ├── visual_tower.py          # Temporal Transformer
│   │   ├── context_tower.py         # Context MLP
│   │   ├── fusion.py                # Late fusion
│   │   ├── output_heads.py          # Prediction heads
│   │   └── full_model.py            # Complete model
│   │
│   ├── losses/                       # Loss functions
│   │   └── combined_loss.py         # Multi-task loss
│   │
│   ├── training/                     # Training utilities
│   │   ├── trainer.py               # Training loop
│   │   └── evaluator.py             # Metrics and evaluation
│   │
│   └── inference/                    # Inference utilities
│       ├── predictor.py             # High-level prediction API
│       └── llm_explainer.py         # Natural language explanations
│
├── scripts/                          # Executable scripts
│   ├── train.py                     # Training entry point
│   ├── extract_features.py          # Video feature extraction
│   ├── predict_video.py             # Video prediction
│   └── demo.py                      # Quick demonstration
│
├── tests/                            # Test suite
│   ├── test_models.py               # Model unit tests
│   └── test_synthetic_data.py       # Data pipeline tests
│
├── checkpoints/                      # Saved models (created during training)
├── logs/                             # TensorBoard logs (created during training)
└── features/                         # Cached video features (created during extraction)
```

---

## Usage Guide

### Training

#### Basic Training

```bash
python scripts/train.py
```

#### Training with Custom Parameters

```bash
python scripts/train.py \
    --epochs 100 \
    --batch_size 64 \
    --learning_rate 1e-4 \
    --train_samples 20000 \
    --val_samples 4000
```

#### Training Options

| Option | Default | Description |
|--------|---------|-------------|
| `--epochs` | 100 | Number of training epochs |
| `--batch_size` | 32 | Batch size |
| `--learning_rate` | 1e-4 | Initial learning rate |
| `--weight_decay` | 0.01 | L2 regularization |
| `--warmup_steps` | 1000 | LR warmup steps |
| `--train_samples` | 10000 | Training samples (synthetic) |
| `--val_samples` | 2000 | Validation samples |
| `--max_seq_len` | 60 | Max video length (seconds) |
| `--patience` | 10 | Early stopping patience |
| `--checkpoint_dir` | checkpoints | Checkpoint directory |
| `--log_dir` | logs | TensorBoard log directory |
| `--resume` | None | Resume from checkpoint |
| `--device` | auto | Device (cuda/cpu) |
| `--no_amp` | False | Disable mixed precision |

#### Loss Weights

```bash
python scripts/train.py \
    --regression_weight 1.0 \
    --ranking_weight 1.5 \
    --bucketing_weight 1.0
```

#### Resume Training

```bash
python scripts/train.py --resume checkpoints/epoch_50.pt
```

---

### Feature Extraction

Pre-extract features for faster training and inference.

#### Extract from Single Video

```bash
python scripts/extract_features.py video.mp4 --output features/
```

#### Extract from Directory

```bash
python scripts/extract_features.py videos/ --output features/
```

#### Feature Extraction Options

| Option | Default | Description |
|--------|---------|-------------|
| `--output` | features | Output directory |
| `--simple` | False | Use simple extractor (no GPU) |
| `--max_duration` | 60 | Max video duration (seconds) |
| `--device` | auto | Device for VideoMAE |
| `--create_metadata` | False | Create metadata JSON template |

#### Without GPU (Simple Extractor)

```bash
python scripts/extract_features.py videos/ --output features/ --simple
```

Uses histogram and edge features instead of VideoMAE. Less accurate but works on CPU.

#### Create Metadata Template

```bash
python scripts/extract_features.py videos/ --output features/ --create_metadata
```

Creates `metadata.json` template for adding labels and context.

---

### Prediction

#### Single Video Prediction

```bash
python scripts/predict_video.py video.mp4
```

#### With Trained Model

```bash
python scripts/predict_video.py video.mp4 --checkpoint checkpoints/best.pt
```

#### With Natural Language Explanation

```bash
python scripts/predict_video.py video.mp4 --checkpoint checkpoints/best.pt --explain
```

#### With Context Information

```bash
python scripts/predict_video.py video.mp4 \
    --checkpoint checkpoints/best.pt \
    --platform tiktok \
    --likes 10000 \
    --views 500000 \
    --explain
```

#### Prediction Options

| Option | Default | Description |
|--------|---------|-------------|
| `--checkpoint` | None | Model checkpoint path |
| `--explain` | False | Generate explanation |
| `--use_videomae` | True | Use VideoMAE features |
| `--simple_extractor` | False | Use simple features |
| `--device` | auto | Device |
| `--max_duration` | 60 | Max duration to process |
| `--platform` | youtube | Platform context |
| `--likes` | 0 | Likes count |
| `--shares` | 0 | Shares count |
| `--comments` | 0 | Comments count |
| `--views` | 0 | Views count |

---

### Batch Processing

#### Process Directory of Videos

```bash
python scripts/predict_video.py videos/ --batch --output results.json
```

#### Batch Options

| Option | Default | Description |
|--------|---------|-------------|
| `--batch` | False | Enable batch mode |
| `--output` | None | Output JSON file |

---

## Configuration Options

### Model Configuration

Edit `configs/model_config.py`:

```python
@dataclass
class ModelConfig:
    # Visual Tower
    video_input_dim: int = 1536      # VideoMAE output dimension
    visual_hidden_dim: int = 512     # Transformer hidden size
    num_transformer_layers: int = 4   # Number of transformer layers
    num_attention_heads: int = 8      # Attention heads
    max_seq_len: int = 300            # Max video length (seconds)

    # Context Tower
    num_continuous_features: int = 4  # likes, shares, comments, views
    context_output_dim: int = 128     # Context embedding size

    # Fusion
    fusion_hidden_dim: int = 256
    fusion_output_dim: int = 256

    # Output
    num_buckets: int = 4              # Low, Medium, High, Viral

    # Regularization
    dropout: float = 0.1
    feature_dropout: float = 0.3      # Context feature dropout
```

### Training Configuration

```python
@dataclass
class TrainingConfig:
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_epochs: int = 100

    # Loss weights
    regression_weight: float = 1.0
    ranking_weight: float = 1.0
    bucketing_weight: float = 1.0
    ranking_margin: float = 0.5

    # Early stopping
    patience: int = 10
    min_delta: float = 1e-4
```

---

## Architecture Details

### Overview

```
Video → VideoMAE → Per-second Embeddings (1536-d)
                          ↓
                 Temporal Transformer
                   (Visual Tower)
                          ↓
                 Video Embedding (512-d)
                          ↓
Context → MLP (128-d) → Late Fusion (640-d → 256-d)
                          ↓
                    Output Heads
                   ↙    ↓    ↘    ↘
            Regression Ranking Bucketing View Count
```

### Components

| Component | Input | Output | Purpose |
|-----------|-------|--------|---------|
| VideoMAE | 16 frames | 768-d | Extract visual features |
| Visual Tower | [T, 1536] | 512-d | Learn temporal patterns |
| Context Tower | metadata | 128-d | Encode context |
| Late Fusion | 640-d | 256-d | Combine modalities |
| Regression Head | 256-d | 1 | Continuous score |
| Ranking Head | 256-d | 1 | Relative ranking |
| Bucketing Head | 256-d | 4 | Performance tier |
| View Count Head | 256-d | 1 | Predicted views (log-space) |
| View Bucket Head | 256-d | 5 | View tier (<1K to 1M+) |

### Why This Architecture?

1. **Late Fusion**: Prevents context from "cheating" - model must learn visual quality
2. **Low-Capacity Context**: Forces reliance on video content
3. **Attention Pooling**: Provides interpretable temporal importance
4. **Multi-Task Learning**: Ranking is robust to noisy labels

---

## API Reference

### Predictor Class

```python
from src.inference.predictor import Predictor

# Initialize
predictor = Predictor(checkpoint_path="checkpoints/best.pt")

# Single prediction
result = predictor.predict_single(
    video_features,          # [seq_len, 1536]
    context_continuous,      # [4] - likes, shares, comments, views
    context_categorical,     # {"platform": 0, "time_bucket": 12}
)

# Result keys:
# - regression_score: float
# - ranking_score: float
# - predicted_bucket: str ("Low"/"Medium"/"High"/"Viral")
# - bucket_probabilities: dict
# - predicted_views: dict with 'raw', 'formatted', 'bucket'
# - view_bucket_probabilities: dict (<1K to 1M+)
# - hook_strength: float
# - engagement_drop_time: int
# - attention_weights: list
```

### Feature Extractor

```python
from src.data.video_processor import create_feature_extractor

# Create extractor
extractor = create_feature_extractor(use_videomae=True, device="cuda")

# Extract features
features = extractor.extract_features(
    "video.mp4",
    start_time=0.0,
    end_time=30.0,
)
# Returns: torch.Tensor [duration, 1536]
```

### LLM Explainer

```python
from src.inference.llm_explainer import LLMExplainer

explainer = LLMExplainer()

# Create summary from predictions
summary = explainer.create_summary(predictions, attention_weights)

# Generate explanation
explanation = explainer.generate_explanation(summary)
print(explanation)
```

---

## Examples

### Example 1: Quick Evaluation

```python
import torch
from src.models.full_model import VideoPerformancePredictor
from src.inference.predictor import Predictor
from src.data.video_processor import create_feature_extractor

# Load model
model = VideoPerformancePredictor()
checkpoint = torch.load("checkpoints/best.pt")
model.load_state_dict(checkpoint["model_state_dict"])

# Extract features
extractor = create_feature_extractor(use_videomae=True)
features = extractor.extract_features("my_video.mp4", end_time=30)

# Predict
predictor = Predictor(model=model)
result = predictor.predict_single(features)

print(f"Predicted: {result['predicted_bucket']}")
print(f"Hook Strength: {result['hook_strength']:.2f}")

# View count prediction
if "predicted_views" in result:
    print(f"Predicted Views: {result['predicted_views']['formatted']}")
    print(f"View Tier: {result['predicted_views']['bucket']}")
```

### Example 2: Compare Two Videos

```python
from src.inference.predictor import Predictor

predictor = Predictor(checkpoint_path="checkpoints/best.pt")

comparison = predictor.compare_videos(
    features_a,
    features_b,
)

print(comparison["recommendation"])
# "Video A is predicted to perform better with 73.2% confidence."
```

### Example 3: Training with Custom Data

```python
from src.data.video_dataset import VideoFileDataset
from torch.utils.data import DataLoader

# Create dataset from pre-extracted features
dataset = VideoFileDataset(
    features_dir="features/",
    metadata_file="metadata.json",
)

loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

---

## Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

```bash
# Reduce batch size
python scripts/train.py --batch_size 16

# Or use CPU
python scripts/train.py --device cpu
```

#### 2. VideoMAE Not Loading

```bash
# Check transformers installation
pip install transformers>=4.30.0

# Use simple extractor as fallback
python scripts/predict_video.py video.mp4 --simple_extractor
```

#### 3. Video Loading Errors

```bash
# Install decord for faster loading
pip install decord

# Or ensure opencv is installed
pip install opencv-python
```

#### 4. Slow Feature Extraction

Pre-extract features once:

```bash
python scripts/extract_features.py videos/ --output features/
```

Then use cached features for training/inference.

### Performance Tips

1. **Pre-extract features** for training datasets
2. **Use mixed precision** (enabled by default on GPU)
3. **Adjust batch size** based on GPU memory
4. **Use decord** for faster video loading
5. **Cache features** to disk for repeated use

---

## License

This project is for research and educational purposes.

## Citation

If you use this work, please cite:

```
@software{video_performance_prediction,
  title={Video Performance Prediction System},
  year={2024},
  description={Temporal dynamics analysis for marketing video performance prediction}
}
```

## Acknowledgments

- VideoMAE: MCG-NJU for the pre-trained model
- PyTorch team for the deep learning framework
- HuggingFace for transformers library
