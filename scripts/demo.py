#!/usr/bin/env python
"""
Demo script showing the complete video performance prediction workflow.

This demonstrates:
1. Feature extraction from a video file
2. Making predictions with the model
3. Generating explanations

Usage:
    python scripts/demo.py path/to/video.mp4
    python scripts/demo.py path/to/video.mp4 --checkpoint checkpoints/best.pt
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch


def demo_synthetic():
    """Demo with synthetic data (no video file required)."""
    print("=" * 60)
    print("DEMO: Video Performance Prediction (Synthetic Data)")
    print("=" * 60)

    from src.data.synthetic_generator import SyntheticDataGenerator
    from src.models.full_model import VideoPerformancePredictor
    from src.inference.predictor import Predictor
    from src.inference.llm_explainer import LLMExplainer

    # Generate synthetic video features
    print("\n1. Generating synthetic video features...")
    generator = SyntheticDataGenerator(seed=42)
    sample = generator.generate_sample()

    print(f"   Video duration: {sample.duration} seconds")
    print(f"   Hook strength: {sample.hook_strength:.2f}")
    print(f"   Platform: {sample.platform}")
    print(f"   True label: {sample.continuous_label:.3f} ({generator.BUCKET_NAMES[sample.bucket_label]})")

    # Create model
    print("\n2. Creating model...")
    model = VideoPerformancePredictor()
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Make prediction
    print("\n3. Making prediction...")
    predictor = Predictor(model=model)

    result = predictor.predict_single(
        sample.video_features,
        sample.context_continuous,
        sample.context_categorical,
    )

    print(f"\n{'='*40}")
    print("PREDICTION RESULTS")
    print(f"{'='*40}")
    print(f"Predicted Bucket: {result['predicted_bucket']}")
    print(f"Regression Score: {result['regression_score']:.3f}")

    print("\nBucket Probabilities:")
    for bucket, prob in result['bucket_probabilities'].items():
        bar = "█" * int(prob * 20)
        print(f"  {bucket:8s}: {prob:5.1%} {bar}")

    print(f"\nTemporal Analysis:")
    print(f"  Hook Strength:        {result['hook_strength']:.3f}")
    print(f"  Engagement Drop Time: {result['engagement_drop_time']}s")

    # Generate explanation
    print(f"\n{'='*40}")
    print("NATURAL LANGUAGE EXPLANATION")
    print(f"{'='*40}")

    explainer = LLMExplainer()
    summary = explainer.create_summary(
        result,
        result['attention_weights'],
    )
    explanation = explainer.generate_explanation(summary)
    print(explanation)

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


def demo_real_video(video_path: str, checkpoint: str = None):
    """Demo with a real video file."""
    print("=" * 60)
    print("DEMO: Video Performance Prediction (Real Video)")
    print("=" * 60)

    from src.data.video_processor import create_feature_extractor
    from src.models.full_model import VideoPerformancePredictor
    from src.inference.predictor import Predictor
    from src.inference.llm_explainer import LLMExplainer

    video_path = Path(video_path)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Extract features
    print(f"\n1. Extracting features from: {video_path.name}")
    print("   (This may take a moment...)")

    try:
        extractor = create_feature_extractor(use_videomae=True, device=device)
    except Exception as e:
        print(f"   VideoMAE not available: {e}")
        print("   Using simple feature extractor instead...")
        extractor = create_feature_extractor(use_videomae=False)

    features = extractor.extract_features(video_path, end_time=30)
    print(f"   Extracted: {features.shape[0]} seconds, {features.shape[1]}-d features")

    # Create and load model
    print("\n2. Loading model...")
    model = VideoPerformancePredictor()

    if checkpoint and Path(checkpoint).exists():
        ckpt = torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"   Loaded checkpoint: {checkpoint}")
    else:
        print("   Using untrained model (train with: python scripts/train.py)")

    model = model.to(device)
    model.eval()

    # Make prediction
    print("\n3. Making prediction...")
    predictor = Predictor(model=model, device=device)
    result = predictor.predict_single(features)

    # Display results
    print(f"\n{'='*40}")
    print("PREDICTION RESULTS")
    print(f"{'='*40}")
    print(f"Video: {video_path.name}")
    print(f"Duration: {features.shape[0]} seconds")
    print(f"\nPredicted Bucket: {result['predicted_bucket']}")
    print(f"Regression Score: {result['regression_score']:.3f}")

    print("\nBucket Probabilities:")
    for bucket, prob in result['bucket_probabilities'].items():
        bar = "█" * int(prob * 20)
        print(f"  {bucket:8s}: {prob:5.1%} {bar}")

    print(f"\nTemporal Analysis:")
    print(f"  Hook Strength:        {result['hook_strength']:.3f}")
    print(f"  Engagement Drop Time: {result['engagement_drop_time']}s")

    # Attention visualization hint
    attention = result['attention_weights']
    peak_second = attention.index(max(attention))
    print(f"  Peak Attention:       Second {peak_second}")

    # Generate explanation
    print(f"\n{'='*40}")
    print("NATURAL LANGUAGE EXPLANATION")
    print(f"{'='*40}")

    explainer = LLMExplainer()
    summary = explainer.create_summary(result, result['attention_weights'])
    explanation = explainer.generate_explanation(summary)
    print(explanation)

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)

    return result


def main():
    parser = argparse.ArgumentParser(description="Demo video performance prediction")
    parser.add_argument("video", nargs="?", help="Path to video file (optional)")
    parser.add_argument("--checkpoint", "-c", help="Model checkpoint path")
    parser.add_argument("--synthetic", "-s", action="store_true",
                        help="Use synthetic data (no video file needed)")

    args = parser.parse_args()

    if args.synthetic or args.video is None:
        demo_synthetic()
    else:
        demo_real_video(args.video, args.checkpoint)


if __name__ == "__main__":
    main()
