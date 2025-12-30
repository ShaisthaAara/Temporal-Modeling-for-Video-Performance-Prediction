# Video Performance Prediction System - Technical Documentation

## Complete Technical Reference

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Theoretical Foundation](#2-theoretical-foundation)
3. [Data Pipeline](#3-data-pipeline)
4. [Model Components](#4-model-components)
5. [Loss Functions](#5-loss-functions)
6. [Training System](#6-training-system)
7. [Inference System](#7-inference-system)
8. [LLM Explanation Layer](#8-llm-explanation-layer)
9. [Configuration Reference](#9-configuration-reference)
10. [API Documentation](#10-api-documentation)
11. [File Reference](#11-file-reference)
12. [Mathematical Formulations](#12-mathematical-formulations)
13. [Performance Benchmarks](#13-performance-benchmarks)
14. [Extension Guide](#14-extension-guide)

---

## 1. System Architecture

### 1.1 High-Level Overview

The system predicts marketing video performance using a modular architecture that separates **temporal perception** (what's in the video) from **contextual conditioning** (external factors).

```
┌─────────────────────────────────────────────────────────────────┐
│                    INPUT LAYER                                   │
├─────────────────────┬───────────────────────────────────────────┤
│   Raw Video File    │         Context Metadata                   │
│   (MP4, AVI, etc)   │   (platform, likes, shares, views)        │
└─────────┬───────────┴──────────────────┬────────────────────────┘
          │                              │
          ▼                              │
┌─────────────────────┐                  │
│  VideoMAE Encoder   │                  │
│  (Feature Extractor)│                  │
└─────────┬───────────┘                  │
          │                              │
          ▼                              ▼
┌─────────────────────┐    ┌─────────────────────┐
│   VISUAL TOWER      │    │   CONTEXT TOWER     │
│ ┌─────────────────┐ │    │ ┌─────────────────┐ │
│ │Linear Projection│ │    │ │ log(1+x) xform  │ │
│ │ 1536-d → 512-d  │ │    │ │                 │ │
│ └────────┬────────┘ │    │ └────────┬────────┘ │
│          ▼          │    │          ▼          │
│ ┌─────────────────┐ │    │ ┌─────────────────┐ │
│ │Positional Encode│ │    │ │   2-Layer MLP   │ │
│ └────────┬────────┘ │    │ │  (Low Capacity) │ │
│          ▼          │    │ └────────┬────────┘ │
│ ┌─────────────────┐ │    │          ▼          │
│ │  Transformer    │ │    │   Context Embed    │
│ │  Encoder (4L)   │ │    │      c ∈ ℝ¹²⁸      │
│ └────────┬────────┘ │    └──────────┬──────────┘
│          ▼          │               │
│ ┌─────────────────┐ │               │
│ │Attention Pooling│ │               │
│ └────────┬────────┘ │               │
│          ▼          │               │
│   Visual Embed     │               │
│     v ∈ ℝ⁵¹²       │               │
└──────────┬──────────┘               │
           │                          │
           └────────────┬─────────────┘
                        ▼
              ┌─────────────────┐
              │   LATE FUSION   │
              │ concat([v, c])  │
              │  640-d → 256-d  │
              └────────┬────────┘
                       ▼
              ┌─────────────────┐
              │  OUTPUT HEADS   │
              ├─────────────────┤
              │ Regression → ŷ  │
              │ Ranking → score │
              │ Bucketing → p() │
              │ View Count → v  │
              │ View Bucket →t  │
              └────────┬────────┘
                       ▼
              ┌─────────────────┐
              │ LLM EXPLAINER   │
              │ (Post-hoc)      │
              └─────────────────┘
```

### 1.2 Design Principles

| Principle | Implementation | Rationale |
|-----------|----------------|-----------|
| **Signal Factorization** | Separate visual and context towers | Improves generalization and interpretability |
| **Late Fusion** | Concatenate after independent encoding | Prevents context from polluting visual learning |
| **Low-Capacity Context** | Simple 2-layer MLP with dropout | Forces model to learn visual quality |
| **Multi-Task Learning** | Three output heads | Different use cases, shared representation |
| **LLM for Explanation** | Post-hoc translation layer | LLMs excel at language, not regression |

### 1.3 Information Flow

1. **Video Input** → VideoMAE extracts 768-d embeddings per 16-frame chunk
2. **Chunk Concatenation** → 2 chunks per second → 1536-d per second
3. **Visual Tower** → Temporal transformer learns hook/decay patterns
4. **Context Tower** → MLP encodes metadata with dropout regularization
5. **Late Fusion** → Concatenation preserves modality separation
6. **Output Heads** → Task-specific predictions
7. **LLM Layer** → Translates numeric outputs to insights

---

## 2. Theoretical Foundation

### 2.1 The Problem: Predicting Video Performance

**Given:**
- A video V (temporal sequence of frames)
- Optional context C (platform, engagement metrics)

**Predict:**
- Performance metric y = f(V, C)
- Examples: engagement rate, reach, virality potential

**Key Challenges:**

1. **Temporal Dynamics**: Performance depends on *when* content appears
   - First 3-5 seconds ("the hook") disproportionately affect engagement
   - Novelty decay: viewer attention drops as visual novelty is lost

2. **Label Noise**: Social media metrics are inherently noisy
   - Same video can perform differently based on timing, audience
   - Platform algorithms create feedback loops

3. **Context Bias**: Metadata correlates with labels
   - High view count often means high engagement (circular)
   - Model might "cheat" by memorizing context-label correlations

### 2.2 Why Static Analysis Fails

Simply averaging frame features destroys critical temporal information:

```
f(V) ≠ mean(xₜ)
```

The hook (first few seconds) matters more than middle content. A video with a weak hook but great middle will underperform.

### 2.3 Why LLMs Are Wrong for Prediction

LLMs are fundamentally weak at:
- Reasoning over dense, high-dimensional numeric tensors
- Capturing subtle temporal signal-to-noise mappings
- Native regression/ranking without extensive fine-tuning

Using LLMs directly leads to:
- Increased variance, lower reproducibility
- Significantly higher computational cost
- Worse performance vs specialized architectures

**Correct Role for LLMs**: Semantic projection - translating structured model outputs into human-understandable language.

### 2.4 The Late Fusion Advantage

**Early Fusion (Wrong)**:
```
[xₜ; c] → temporal model → ŷ
```
Problem: Context available at every timestep pollutes visual representation.

**Late Fusion (Correct)**:
```
xₜ → visual tower → v
c  → context tower → c
[v; c] → fusion → ŷ
```
Advantage: Visual tower must learn meaningful temporal patterns without context shortcuts.

---

## 3. Data Pipeline

### 3.1 Synthetic Data Generator

**File**: `src/data/synthetic_generator.py`

Generates realistic training data with controlled temporal patterns.

#### 3.1.1 Video Feature Generation

```python
def generate_video_features(duration, hook_strength, novelty_decay_rate):
    """
    Generate per-second video features with temporal patterns.

    Hook Region (t < 5s):
        features[t] *= (1 + 0.5 * hook_strength)
        features[t, :100] += hook_strength * 0.5

    Decay Region (t >= 5s):
        decay = exp(-novelty_decay_rate * (t - 5) / 10)
        features[t] *= (0.5 + 0.5 * decay)
    """
```

#### 3.1.2 Label Generation

Labels are computed from visual and context factors:

```python
def compute_label(hook_strength, novelty_decay_rate, context, platform):
    # Visual factors dominate (70%)
    visual_score = 0.5 * hook_strength + 0.2 * (1 - novelty_decay_rate)

    # Context influence (10%)
    context_score = 0.1 * tanh(log1p(views) / 25)

    # Platform effect (5%)
    platform_score = 0.05 * platform_boost

    # Noise (15%)
    noise = normal(0, 0.15)

    return clip(visual_score + context_score + platform_score + noise, 0, 1)
```

#### 3.1.3 Bucket Thresholds

**Performance Buckets:**

| Bucket | Label Range | Description |
|--------|-------------|-------------|
| Low | [0.00, 0.25) | Poor performance |
| Medium | [0.25, 0.50) | Average performance |
| High | [0.50, 0.75) | Good performance |
| Viral | [0.75, 1.00] | Exceptional performance |

**View Count Buckets:**

| Bucket | View Range | Description |
|--------|------------|-------------|
| Tier 0 | <1K | Low visibility |
| Tier 1 | 1K-10K | Growing reach |
| Tier 2 | 10K-100K | Good exposure |
| Tier 3 | 100K-1M | High visibility |
| Tier 4 | 1M+ | Viral reach |

#### 3.1.4 Platform Distributions

```python
platform_configs = {
    "tiktok":    {"multiplier": 1.5, "engagement_boost": 0.2},
    "youtube":   {"multiplier": 1.0, "engagement_boost": 0.0},
    "instagram": {"multiplier": 1.2, "engagement_boost": 0.1},
    "facebook":  {"multiplier": 0.8, "engagement_boost": -0.1},
    "twitter":   {"multiplier": 0.7, "engagement_boost": -0.15},
}
```

### 3.2 Video Feature Extraction

**File**: `src/data/video_processor.py`

#### 3.2.1 VideoMAE Pipeline

```
Video File
    │
    ▼
Load Frames (decord/cv2)
    │
    ▼
Split into 1-second segments
    │
    ▼
Each second → 2 chunks of 16 frames
    │
    ▼
Resize to 224×224
    │
    ▼
VideoMAE Processor (normalize)
    │
    ▼
VideoMAE Model → 768-d per chunk
    │
    ▼
Concatenate 2 chunks → 1536-d per second
    │
    ▼
Output: [duration, 1536] tensor
```

#### 3.2.2 VideoMAE Configuration

```python
VideoFeatureExtractor(
    model_name="MCG-NJU/videomae-base",
    frames_per_chunk=16,        # VideoMAE input requirement
    chunks_per_second=2,        # 2 × 768 = 1536-d
    frame_size=(224, 224),      # ImageNet standard
    use_fp16=True,              # Half precision for speed
)
```

#### 3.2.3 Simple Extractor (Fallback)

When VideoMAE is unavailable, uses basic visual features:

```python
def extract_frame_features(frame):
    features = []

    # Color histograms (256 × 3 = 768)
    for channel in range(3):
        hist = cv2.calcHist([frame], [channel], None, [256], [0, 256])
        features.append(hist.flatten() / hist.sum())

    # Edge histogram (256)
    sobel = compute_sobel(frame)
    edge_hist = cv2.calcHist([sobel], [0], None, [256], [0, 256])
    features.append(edge_hist.flatten())

    return concatenate(features)  # 1024-d, padded to 1536
```

### 3.3 Dataset Classes

#### 3.3.1 Synthetic Dataset

**File**: `src/data/dataset.py`

```python
class VideoPerformanceDataset(Dataset):
    """
    PyTorch Dataset for synthetic or pre-processed data.

    Returns:
        video_features: [max_seq_len, 1536]
        video_mask: [max_seq_len] (True = padded)
        context_continuous: [4]
        context_platform: scalar
        context_time_bucket: scalar
        continuous_label: scalar
        bucket_label: scalar
    """
```

#### 3.3.2 Real Video Dataset

**File**: `src/data/video_dataset.py`

```python
class VideoFileDataset(Dataset):
    """
    Dataset for real video files.

    Supports:
    - Pre-extracted features (.pt files)
    - Raw video files (extracts on-the-fly)
    - Metadata JSON for labels and context

    Caching:
    - Automatically caches extracted features
    - Skips extraction if cache exists
    """
```

#### 3.3.3 Metadata JSON Format

```json
[
  {
    "video_id": "video_001",
    "video_path": "videos/video_001.mp4",
    "features_path": "features/video_001.pt",
    "label": 0.72,
    "context": {
      "platform": "tiktok",
      "likes": 50000,
      "shares": 5000,
      "comments": 2000,
      "views": 1000000,
      "posting_hour": 18
    }
  }
]
```

### 3.4 DataLoader Configuration

```python
def create_dataloaders(
    train_samples=10000,
    val_samples=2000,
    test_samples=2000,
    batch_size=32,
    num_workers=4,
    max_seq_len=60,
    include_pairs=True,  # For ranking loss
    seed=42,
):
    """
    Creates train/val/test DataLoaders with:
    - Proper shuffling (train only)
    - Pin memory for GPU transfer
    - Drop last for consistent batch sizes
    - Custom collate function for variable lengths
    """
```

### 3.5 Ranking Pairs Generation

For margin ranking loss, we need pairs (i, j) with labels indicating which performs better.

```python
def create_intra_batch_pairs(batch, num_pairs_per_sample=3):
    """
    Generate ranking pairs within a batch on-the-fly.

    For each sample i:
        - Sample 3 random partners j
        - Label = 1 if y_i > y_j, else -1

    Returns:
        pair_i: [num_pairs] indices
        pair_j: [num_pairs] indices
        pair_labels: [num_pairs] in {-1, 1}
    """
```

---

## 4. Model Components

### 4.1 Positional Encoding

**File**: `src/models/components/positional_encoding.py`

#### 4.1.1 Learned Positional Encoding (Default)

```python
class LearnedPositionalEncoding(nn.Module):
    """
    Learnable position embeddings.

    Parameters:
        position_embeddings: [max_seq_len, d_model]

    Forward:
        x: [batch, seq_len, d_model]
        positions = arange(seq_len)
        output = x + position_embeddings[positions]
    """
```

#### 4.1.2 Sinusoidal Positional Encoding

```python
class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed sinusoidal encoding from "Attention Is All You Need".

    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Registered as buffer (not trainable).
    """
```

### 4.2 Attention Pooling

**File**: `src/models/components/attention_pooling.py`

#### 4.2.1 Single-Head Attention Pooling

```python
class AttentionPooling(nn.Module):
    """
    Learns which timesteps are most important.

    Components:
        query: [hidden_dim] learnable
        key_proj: Linear(hidden_dim → hidden_dim)
        value_proj: Linear(hidden_dim → hidden_dim)

    Forward:
        keys = key_proj(x)           # [B, T, H]
        values = value_proj(x)       # [B, T, H]
        scores = query · keys / √H   # [B, T]
        attention = softmax(scores)  # [B, T]
        pooled = attention @ values  # [B, H]

    Returns:
        pooled: [batch, hidden_dim]
        attention_weights: [batch, seq_len]
    """
```

Attention weights provide **interpretability**:
- High attention early → strong hook
- Rapid decay → pacing failure
- Spikes → scene changes that recapture attention

#### 4.2.2 Multi-Head Attention Pooling

```python
class MultiHeadAttentionPooling(nn.Module):
    """
    Multiple attention heads capture different aspects.

    Each head has its own query vector.
    Final attention is averaged across heads.
    """
```

### 4.3 Visual Tower

**File**: `src/models/visual_tower.py`

The core temporal transformer for learning creative dynamics.

```python
class VisualTower(nn.Module):
    """
    Temporal Transformer Encoder.

    Architecture:
        Input: X ∈ ℝ[T, 1536]

        1. Linear Projection: 1536 → 512
           h = Linear(x) + LayerNorm + GELU

        2. Positional Encoding
           h = h + PE(positions)

        3. Transformer Encoder (4 layers)
           Each layer:
           - Multi-head self-attention (8 heads)
           - Feed-forward (512 → 2048 → 512)
           - Pre-LN for stability
           - GELU activation

        4. Attention Pooling
           v, attention = AttentionPooling(z)

        5. Output LayerNorm
           v = LayerNorm(v)

    Output: v ∈ ℝ[512], attention ∈ ℝ[T]
    """
```

#### 4.3.1 Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| input_dim | 1536 | VideoMAE output dimension |
| hidden_dim | 512 | Transformer hidden size |
| num_layers | 4 | Transformer layers |
| num_heads | 8 | Attention heads |
| dropout | 0.1 | Dropout probability |
| max_seq_len | 300 | Maximum video length |
| feedforward_dim | 2048 | FFN intermediate size |

#### 4.3.2 What the Visual Tower Learns

The self-attention mechanism captures:
- **Hook Strength**: Attention patterns in first 5 seconds
- **Drop-off Regions**: Where content stagnates
- **Temporal Saliency**: Which moments matter most
- **Pacing Patterns**: Shot frequency, scene transitions

### 4.4 Context Tower

**File**: `src/models/context_tower.py`

Intentionally low-capacity to prevent memorization shortcuts.

```python
class ContextTower(nn.Module):
    """
    Low-Capacity MLP for Context Conditioning.

    Design Constraints:
    1. Low Capacity: Only 2 layers, prevents overfitting to context
    2. Feature Dropout: 30% during training for robustness
    3. Log Transform: Normalizes wide-ranging counts

    Architecture:
        Continuous inputs: [likes, shares, comments, views]
        → log(1 + x) transformation
        → Feature dropout (0.3)

        Categorical inputs: {platform, time_bucket}
        → Embedding layers (16-d each)
        → Feature dropout (0.3)

        Concatenate all
        → Linear(total → 64) + LayerNorm + ReLU
        → Dropout(0.3)
        → Linear(64 → 128)

    Output: c ∈ ℝ[128]
    """
```

#### 4.4.1 Why Low Capacity?

If context tower is too powerful, the model learns shortcuts:
- "High view count → high performance" (circular reasoning)
- "TikTok videos perform well" (platform bias)

The low capacity forces the model to:
1. Learn meaningful visual representations
2. Use context only for minor adjustments
3. Generalize to new contexts

#### 4.4.2 Feature Dropout

```python
# During training:
continuous = log1p(continuous)
continuous = dropout(continuous, p=0.3)  # Randomly zero features

categorical_emb = embed(categorical)
categorical_emb = dropout(categorical_emb, p=0.3)
```

This builds robustness to missing features at inference time.

### 4.5 Late Fusion

**File**: `src/models/fusion.py`

```python
class LateFusion(nn.Module):
    """
    Combines visual and context embeddings AFTER independent encoding.

    Architecture:
        Input: v ∈ ℝ[512], c ∈ ℝ[128]

        combined = concat([v, c])  # [640]

        → Linear(640 → 256) + LayerNorm + GELU + Dropout
        → Linear(256 → 256) + LayerNorm + GELU + Dropout
        → Linear(256 → 256)

    Output: fused ∈ ℝ[256]
    """
```

#### 4.5.1 Alternative: Gated Fusion

```python
class GatedFusion(nn.Module):
    """
    Uses gating to control context influence.

    gate = sigmoid(Linear(c))  # [0, 1] per dimension
    gated_context = c * gate

    Allows model to learn when context matters.
    """
```

### 4.6 Output Heads

**File**: `src/models/output_heads.py`

#### 4.6.1 Regression Head

```python
class RegressionHead(nn.Module):
    """
    Predicts continuous performance value.

    Use Case: Quantitative forecasting
    Example: y = log(engagement_rate)

    Architecture:
        Linear(256 → 64) + ReLU + Dropout + Linear(64 → 1)

    Output: ŷ ∈ ℝ (scalar per sample)
    """
```

#### 4.6.2 Ranking Head

```python
class RankingHead(nn.Module):
    """
    Produces score for pairwise comparisons.

    Use Case: Identifying top creatives from a set
    Example: P(yᵢ > yⱼ | Vᵢ, Vⱼ)

    Architecture:
        Linear(256 → 64) + ReLU + Dropout + Linear(64 → 1)

    Comparison:
        P(i > j) = sigmoid(score_i - score_j)

    Advantage: More robust to label noise than regression.
    """
```

#### 4.6.3 Bucketing Head

```python
class BucketingHead(nn.Module):
    """
    Classifies into performance tiers.

    Use Case: Dashboards, non-technical interfaces
    Buckets: {Low, Medium, High, Viral}

    Architecture:
        Linear(256 → 64) + ReLU + Dropout + Linear(64 → 4)

    Output: logits ∈ ℝ[4]
    Prediction: argmax(logits)
    Probabilities: softmax(logits)
    """
```

#### 4.6.4 View Regression Head

```python
class ViewRegressionHead(nn.Module):
    """
    Predicts view count in log-space.

    Use Case: Popularity forecasting, reach estimation
    Example: Predicted views = exp(output)

    Architecture:
        Linear(256 → 64) + ReLU + Dropout + Linear(64 → 1)

    Output: log(views) ∈ ℝ (scalar per sample)
    Actual views: exp(output)
    """
```

#### 4.6.5 View Bucket Head

```python
class ViewBucketHead(nn.Module):
    """
    Classifies into view count tiers.

    Use Case: Quick view potential assessment
    Buckets: {<1K, 1K-10K, 10K-100K, 100K-1M, 1M+}

    Architecture:
        Linear(256 → 64) + ReLU + Dropout + Linear(64 → 5)

    Output: logits ∈ ℝ[5]
    """
```

### 4.7 Full Model

**File**: `src/models/full_model.py`

```python
class VideoPerformancePredictor(nn.Module):
    """
    Complete end-to-end model.

    Components:
        visual_tower: VisualTower
        context_tower: ContextTower
        fusion: LateFusion
        output_heads: MultiTaskOutputHeads

    Forward(video_features, context_continuous, context_categorical, mask):
        v, attention = visual_tower(video_features, mask)
        c = context_tower(context_continuous, context_categorical)
        fused = fusion(v, c)
        predictions = output_heads(fused)

        return predictions, attention

    Predictions dict:
        regression: [batch]
        ranking_score: [batch]
        bucket_logits: [batch, 4]
        view_count: [batch] (log-space)
        view_bucket_logits: [batch, 5]
    """
```

#### 4.7.1 Parameter Count

| Component | Parameters | Percentage |
|-----------|------------|------------|
| Visual Tower | ~8.5M | 85% |
| Context Tower | ~50K | 0.5% |
| Fusion | ~200K | 2% |
| Output Heads | ~100K | 1% |
| **Total** | ~10M | 100% |

#### 4.7.2 Interpretability Methods

```python
def get_interpretability_signals(self, ...):
    """
    Extract signals for LLM explanation layer.

    Returns:
        predictions: All three task outputs
        attention_weights: [batch, seq_len]
        hook_strength: attention[:, :5].sum()
        engagement_drop_time: where cumsum reaches 50%
        pattern_scores: front_loaded vs back_loaded
    """
```

---

## 5. Loss Functions

**File**: `src/losses/combined_loss.py`

### 5.1 Regression Loss

```python
class RegressionLoss(nn.Module):
    """
    Mean Squared Error for continuous predictions.

    L_reg = (1/N) Σ (ŷᵢ - yᵢ)²
    """
```

### 5.2 Ranking Loss

```python
class RankingLoss(nn.Module):
    """
    Margin Ranking Loss for pairwise comparisons.

    L_rank = (1/P) Σ max(0, -label * (sᵢ - sⱼ) + margin)

    Where:
        label = 1 if yᵢ > yⱼ, else -1
        margin = 0.5 (default)

    Pushes scores apart by at least `margin`.
    """
```

### 5.3 Bucketing Loss

```python
class BucketingLoss(nn.Module):
    """
    Cross-Entropy for classification.

    L_bucket = -(1/N) Σ log(p(y=k))

    Optional:
        label_smoothing: Softens one-hot targets
        class_weights: Handles imbalanced buckets
    """
```

### 5.4 View Count Loss

```python
class ViewCountLoss(nn.Module):
    """
    Smooth L1 loss for view count prediction in log-space.

    L_view = SmoothL1(log(ŷ), log(y))

    Log-space provides stability for large view counts
    and handles the heavy-tailed distribution of viral videos.
    """
```

### 5.5 View Bucket Loss

```python
class ViewBucketLoss(nn.Module):
    """
    Cross-Entropy for view tier classification.

    L_view_bucket = -(1/N) Σ log(p(tier=k))

    5 tiers: <1K, 1K-10K, 10K-100K, 100K-1M, 1M+
    """
```

### 5.6 Combined Loss

```python
class CombinedLoss(nn.Module):
    """
    Multi-task loss combining all five objectives.

    L_total = w_reg * L_reg + w_rank * L_rank + w_bucket * L_bucket
            + w_view_reg * L_view + w_view_bucket * L_view_bucket

    Default weights: 1.0 for main tasks, 0.5 for view tasks

    Returns dict with individual losses and total.
    """
```

### 5.7 Focal Loss (Alternative)

```python
class FocalLoss(nn.Module):
    """
    For handling class imbalance in bucketing.

    L_focal = -α(1 - pₜ)^γ log(pₜ)

    γ = 2: Focus on hard examples
    Useful when 'Viral' bucket is rare.
    """
```

---

## 6. Training System

### 6.1 Trainer

**File**: `src/training/trainer.py`

```python
class Trainer:
    """
    Complete training loop with:

    Optimization:
        - AdamW optimizer
        - Linear warmup + cosine decay schedule
        - Gradient clipping (max_norm=1.0)
        - Mixed precision training (AMP)
        - Gradient accumulation

    Monitoring:
        - TensorBoard logging
        - Progress bars (tqdm)
        - Metric tracking

    Checkpointing:
        - Save best model (by val loss)
        - Save periodic checkpoints
        - Resume from checkpoint

    Early Stopping:
        - Patience-based (default: 10 epochs)
        - Minimum delta for improvement
    """
```

### 6.2 Training Loop

```python
def train(self):
    for epoch in range(max_epochs):
        # Training
        train_loss = self._train_epoch(epoch)

        # Validation
        if epoch % eval_every == 0:
            val_loss, metrics = self._validate(epoch)

            # Early stopping
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                save_checkpoint("best.pt")
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                break

        # Periodic save
        if epoch % save_every == 0:
            save_checkpoint(f"epoch_{epoch}.pt")
```

### 6.3 Training Step

```python
def _train_step(self, batch):
    # Forward pass with mixed precision
    with autocast():
        predictions, _ = model(
            batch["video_features"],
            batch["context_continuous"],
            batch["context_categorical"],
            batch["video_mask"],
        )

        # Create ranking pairs within batch
        pairs = create_intra_batch_pairs(batch)

        # Compute loss
        losses = loss_fn(predictions, targets, pairs)
        loss = losses["total"] / accumulation_steps

    # Backward pass
    scaler.scale(loss).backward()

    # Gradient update (every accumulation_steps)
    if step % accumulation_steps == 0:
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), max_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()
```

### 6.4 Evaluator

**File**: `src/training/evaluator.py`

```python
class Evaluator:
    """
    Computes comprehensive metrics for all tasks.

    Regression Metrics:
        - MSE: Mean Squared Error
        - MAE: Mean Absolute Error
        - R²: Coefficient of determination
        - Correlation: Pearson correlation

    Bucketing Metrics:
        - Accuracy: Overall correct predictions
        - Macro F1: Average F1 across classes
        - Per-class accuracy

    Ranking Metrics:
        - Pairwise Accuracy: % of correct pair orderings
        - Spearman Correlation: Rank correlation
    """
```

### 6.5 Learning Rate Schedule

```python
# Warmup: Linear increase from 0.1x to 1x over warmup_steps
warmup_scheduler = LinearLR(
    optimizer,
    start_factor=0.1,
    end_factor=1.0,
    total_iters=warmup_steps,
)

# Decay: Cosine annealing to 0.1x
decay_scheduler = CosineAnnealingLR(
    optimizer,
    T_max=total_steps - warmup_steps,
    eta_min=lr * 0.1,
)

# Combined
scheduler = SequentialLR(
    optimizer,
    [warmup_scheduler, decay_scheduler],
    milestones=[warmup_steps],
)
```

---

## 7. Inference System

### 7.1 Predictor

**File**: `src/inference/predictor.py`

```python
class Predictor:
    """
    High-level inference API.

    Methods:
        predict(video_features, context) → dict
            Batch prediction with full outputs

        predict_single(video_features, context) → dict
            Single video with human-readable output

        compare_videos(features_a, features_b) → dict
            Pairwise comparison with recommendation

        batch_predict(features_list) → list[dict]
            Multiple videos with padding/masking
    """
```

### 7.2 Single Prediction Output

```python
{
    "regression_score": 0.723,
    "ranking_score": 1.45,
    "predicted_bucket": "High",
    "bucket_probabilities": {
        "Low": 0.05,
        "Medium": 0.15,
        "High": 0.65,
        "Viral": 0.15
    },
    "predicted_views": {
        "raw": 125000,
        "formatted": "125K",
        "bucket": "10K-100K",
        "bucket_confidence": 0.52
    },
    "view_bucket_probabilities": {
        "<1K": 0.05,
        "1K-10K": 0.15,
        "10K-100K": 0.52,
        "100K-1M": 0.22,
        "1M+": 0.06
    },
    "hook_strength": 0.82,
    "engagement_drop_time": 12,
    "attention_weights": [0.15, 0.18, 0.12, ...]
}
```

### 7.3 Video Comparison

```python
comparison = predictor.compare_videos(features_a, features_b)

{
    "video_a": {...},
    "video_b": {...},
    "winner": "A",
    "probability_a_better": 0.73,
    "confidence": 0.73,
    "recommendation": "Video A is predicted to perform better with 73% confidence."
}
```

---

## 8. LLM Explanation Layer

**File**: `src/inference/llm_explainer.py`

### 8.1 Design Philosophy

The LLM is used for **semantic projection**, not prediction:
- Translates numeric outputs to natural language
- Does NOT make performance predictions
- Can be swapped without retraining the core model

### 8.2 Structured Summary

```python
@dataclass
class PredictionSummary:
    """Intermediate representation for LLM."""

    # Predictions
    predicted_score: float
    predicted_bucket: str
    bucket_probabilities: dict

    # Temporal insights
    hook_strength: float
    engagement_drop_time: int
    attention_pattern: str  # front_loaded/distributed/back_loaded

    # Context
    platform: str
    posting_hour: int
    view_count: int
```

### 8.3 Attention Pattern Classification

```python
def _classify_attention_pattern(attention_weights):
    first_half = sum(attention[:len(attention)//2])
    second_half = sum(attention[len(attention)//2:])
    total = first_half + second_half

    if first_half / total > 0.65:
        return "front_loaded"
    elif second_half / total > 0.55:
        return "back_loaded"
    else:
        return "distributed"
```

### 8.4 Explanation Generation

**With LLM API:**
```python
prompt = f"""
You are an expert marketing video analyst.
Given this prediction summary, explain:
1. Why predicted {bucket} performance
2. What attention pattern tells us
3. Significance of hook strength
4. One actionable recommendation

SUMMARY:
{summary.to_json()}
"""

response = llm_client.complete(prompt)
```

**Template-based fallback:**
```python
def _generate_template_based(summary):
    hook_desc = "excellent" if summary.hook_strength > 0.7 else "weak"
    pattern_desc = ATTENTION_PATTERNS[summary.attention_pattern]

    return f"""
    This video is predicted to achieve **{summary.predicted_bucket}** performance.
    {hook_insight}
    The attention pattern shows {pattern_desc}.

    **Recommendation:** {recommendation}
    """
```

### 8.5 Example Output

```
This video is predicted to achieve **High** performance (confidence: 65%).
The opening seconds strongly capture viewer attention with excellent hook strength (0.82).
The attention pattern shows strong hook with rapid decay, with engagement dropping
around second 12.

**Recommendation:** Add visual variety or scene changes after the hook to maintain
engagement beyond the opening.
```

---

## 9. Configuration Reference

### 9.1 ModelConfig

**File**: `configs/model_config.py`

```python
@dataclass
class ModelConfig:
    # Visual Tower
    video_input_dim: int = 1536      # VideoMAE dimension
    visual_hidden_dim: int = 512     # Transformer hidden
    num_transformer_layers: int = 4   # Depth
    num_attention_heads: int = 8      # Heads
    max_seq_len: int = 300            # Max video seconds

    # Context Tower
    num_continuous_features: int = 4  # likes/shares/comments/views
    categorical_dims: dict = {        # Vocabulary sizes
        "platform": 5,
        "time_bucket": 24
    }
    context_embedding_dim: int = 16   # Categorical embedding
    context_hidden_dim: int = 64      # MLP hidden
    context_output_dim: int = 128     # Output dimension

    # Fusion
    fusion_hidden_dim: int = 256
    fusion_output_dim: int = 256

    # Output
    num_buckets: int = 4              # Classification classes

    # Regularization
    dropout: float = 0.1              # General dropout
    feature_dropout: float = 0.3      # Context feature dropout
```

### 9.2 TrainingConfig

```python
@dataclass
class TrainingConfig:
    # Data
    batch_size: int = 32
    num_workers: int = 4
    train_samples: int = 10000
    val_samples: int = 2000

    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_epochs: int = 100

    # Loss weights
    regression_weight: float = 1.0
    ranking_weight: float = 1.0
    bucketing_weight: float = 1.0
    ranking_margin: float = 0.5

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every_n_epochs: int = 5

    # Logging
    log_dir: str = "logs"
    log_every_n_steps: int = 100

    # Early stopping
    patience: int = 10
    min_delta: float = 1e-4
```

---

## 10. API Documentation

### 10.1 Data API

```python
# Synthetic data generation
from src.data import SyntheticDataGenerator

generator = SyntheticDataGenerator(seed=42)
sample = generator.generate_sample()
dataset = generator.generate_dataset(num_samples=1000)
stats = generator.get_statistics(dataset)
```

```python
# Feature extraction
from src.data import create_feature_extractor

extractor = create_feature_extractor(use_videomae=True, device="cuda")
features = extractor.extract_features("video.mp4", end_time=30)
# Returns: torch.Tensor [duration, 1536]
```

```python
# DataLoaders
from src.data import create_dataloaders

train_loader, val_loader, test_loader = create_dataloaders(
    train_samples=10000,
    batch_size=32,
)
```

### 10.2 Model API

```python
# Create model
from src.models import VideoPerformancePredictor

model = VideoPerformancePredictor(
    visual_hidden_dim=512,
    num_transformer_layers=4,
)

# Forward pass
predictions, attention = model(
    video_features,      # [B, T, 1536]
    context_continuous,  # [B, 4]
    context_categorical, # {"platform": [B], "time_bucket": [B]}
    video_mask,          # [B, T]
)

# Get interpretability signals
signals = model.get_interpretability_signals(...)
```

### 10.3 Training API

```python
from src.training import Trainer
from src.losses import CombinedLoss

loss_fn = CombinedLoss(
    regression_weight=1.0,
    ranking_weight=1.0,
    bucketing_weight=1.0,
)

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    loss_fn=loss_fn,
    learning_rate=1e-4,
    max_epochs=100,
)

history = trainer.train()
```

### 10.4 Inference API

```python
from src.inference import Predictor, LLMExplainer

# Prediction
predictor = Predictor(checkpoint_path="checkpoints/best.pt")
result = predictor.predict_single(features)

# Explanation
explainer = LLMExplainer()
summary = explainer.create_summary(result, result["attention_weights"])
explanation = explainer.generate_explanation(summary)
```

---

## 11. File Reference

### 11.1 Source Files

| File | Lines | Purpose |
|------|-------|---------|
| `src/data/synthetic_generator.py` | ~280 | Generate training data |
| `src/data/video_processor.py` | ~350 | VideoMAE extraction |
| `src/data/video_dataset.py` | ~180 | Real video dataset |
| `src/data/dataset.py` | ~150 | PyTorch Dataset |
| `src/data/dataloader.py` | ~120 | DataLoader factory |
| `src/models/visual_tower.py` | ~180 | Temporal transformer |
| `src/models/context_tower.py` | ~130 | Context MLP |
| `src/models/fusion.py` | ~140 | Late fusion |
| `src/models/output_heads.py` | ~200 | Prediction heads |
| `src/models/full_model.py` | ~220 | Complete model |
| `src/models/components/positional_encoding.py` | ~120 | Position encoding |
| `src/models/components/attention_pooling.py` | ~180 | Attention pooling |
| `src/losses/combined_loss.py` | ~180 | Loss functions |
| `src/training/trainer.py` | ~280 | Training loop |
| `src/training/evaluator.py` | ~220 | Evaluation metrics |
| `src/inference/predictor.py` | ~250 | Inference API |
| `src/inference/llm_explainer.py` | ~280 | Explanations |

### 11.2 Script Files

| File | Purpose |
|------|---------|
| `scripts/train.py` | Training entry point |
| `scripts/extract_features.py` | Feature extraction |
| `scripts/predict_video.py` | Video prediction |
| `scripts/demo.py` | Quick demonstration |

### 11.3 Test Files

| File | Tests |
|------|-------|
| `tests/test_models.py` | All model components |
| `tests/test_synthetic_data.py` | Data pipeline |

---

## 12. Mathematical Formulations

### 12.1 Visual Tower

**Input Projection:**
$$h = \text{GELU}(\text{LayerNorm}(W_{\text{proj}} x + b_{\text{proj}}))$$

**Transformer Layer:**
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

$$\text{FFN}(x) = W_2 \cdot \text{GELU}(W_1 x + b_1) + b_2$$

**Attention Pooling:**
$$\alpha_t = \text{softmax}\left(\frac{q \cdot k_t}{\sqrt{d}}\right)$$

$$v = \sum_t \alpha_t \cdot v_t$$

### 12.2 Context Tower

**Log Transform:**
$$\tilde{x} = \log(1 + x)$$

**Feature Dropout (training):**
$$\tilde{x} = \tilde{x} \odot m, \quad m \sim \text{Bernoulli}(1-p)$$

### 12.3 Late Fusion

$$f = \text{MLP}([v; c])$$

### 12.4 Loss Functions

**Regression:**
$$\mathcal{L}_{\text{reg}} = \frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)^2$$

**Ranking:**
$$\mathcal{L}_{\text{rank}} = \frac{1}{P}\sum_{(i,j)} \max(0, -y_{ij}(s_i - s_j) + m)$$

**Bucketing:**
$$\mathcal{L}_{\text{bucket}} = -\frac{1}{N}\sum_{i=1}^N \log p(y = k_i)$$

**Combined:**
$$\mathcal{L} = w_1 \mathcal{L}_{\text{reg}} + w_2 \mathcal{L}_{\text{rank}} + w_3 \mathcal{L}_{\text{bucket}}$$

---

## 13. Performance Benchmarks

### 13.1 Training Speed

| Configuration | GPU | Batch Size | Samples/sec |
|--------------|-----|------------|-------------|
| Default | RTX 3080 | 32 | ~150 |
| Default | RTX 4090 | 64 | ~300 |
| Default | CPU | 16 | ~10 |

### 13.2 Feature Extraction Speed

| Method | GPU | Seconds/video |
|--------|-----|---------------|
| VideoMAE | RTX 3080 | ~5-10 |
| VideoMAE | CPU | ~60-120 |
| Simple | CPU | ~2-5 |

### 13.3 Inference Speed

| Batch Size | GPU | Latency (ms) |
|------------|-----|--------------|
| 1 | RTX 3080 | ~10 |
| 32 | RTX 3080 | ~50 |
| 1 | CPU | ~100 |

### 13.4 Memory Usage

| Configuration | GPU Memory |
|--------------|------------|
| Training (BS=32) | ~6 GB |
| Training (BS=64) | ~10 GB |
| Inference | ~2 GB |
| VideoMAE extraction | ~4 GB |

---

## 14. Extension Guide

### 14.1 Adding New Output Heads

```python
# In src/models/output_heads.py

class NewTaskHead(nn.Module):
    def __init__(self, input_dim: int = 256):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x):
        return self.head(x)

# Add to MultiTaskOutputHeads
class MultiTaskOutputHeads(nn.Module):
    def __init__(self, ...):
        ...
        self.new_task = NewTaskHead(input_dim)
```

### 14.2 Adding New Context Features

```python
# In src/models/context_tower.py

# Add to categorical_dims
categorical_dims = {
    "platform": 5,
    "time_bucket": 24,
    "content_type": 10,  # New feature
}

# Add to continuous features
num_continuous_features = 5  # Add follower_count
```

### 14.3 Custom Feature Extractor

```python
# In src/data/video_processor.py

class CustomFeatureExtractor:
    def __init__(self, output_dim: int = 1536):
        self.output_dim = output_dim
        # Load your custom model

    def extract_features(self, video_path, **kwargs):
        # Your extraction logic
        return features  # [duration, output_dim]
```

### 14.4 Custom Loss Functions

```python
# In src/losses/combined_loss.py

class CustomLoss(nn.Module):
    def forward(self, predictions, targets):
        # Your loss computation
        return loss

# Add to CombinedLoss
class CombinedLoss(nn.Module):
    def __init__(self, ..., custom_weight: float = 1.0):
        self.custom_loss = CustomLoss()
        self.custom_weight = custom_weight
```

### 14.5 Integrating Real LLM API

```python
# In src/inference/llm_explainer.py

class LLMExplainer:
    def __init__(self, api_key: str):
        import openai
        self.client = openai.OpenAI(api_key=api_key)

    def _generate_with_llm(self, summary, style):
        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
```

---

## Appendix A: Glossary

| Term | Definition |
|------|------------|
| Hook | Opening seconds of video that capture attention |
| Novelty Decay | Decrease in viewer engagement as content becomes predictable |
| Late Fusion | Combining modalities after independent encoding |
| Attention Pooling | Weighted aggregation based on learned importance |
| Bucket | Performance tier (Low/Medium/High/Viral) |
| Ranking Loss | Loss based on pairwise comparisons |
| VideoMAE | Video Masked Autoencoder for feature extraction |

## Appendix B: References

1. VideoMAE: MCG-NJU/videomae-base (HuggingFace)
2. Attention Is All You Need (Vaswani et al., 2017)
3. BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018)
4. Learning to Rank (Liu, 2009)
