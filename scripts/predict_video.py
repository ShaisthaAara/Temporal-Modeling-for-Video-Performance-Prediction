#!/usr/bin/env python
"""
Predict performance for real video files.

Usage:
    python scripts/predict_video.py video.mp4
    python scripts/predict_video.py video.mp4 --checkpoint checkpoints/best.pt
    python scripts/predict_video.py videos/ --batch
    python scripts/predict_video.py video.mp4 --explain
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from src.data.video_processor import create_feature_extractor
from src.models.full_model import VideoPerformancePredictor
from src.inference.predictor import Predictor
from src.inference.llm_explainer import LLMExplainer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict video performance"
    )

    parser.add_argument(
        "input",
        type=str,
        help="Video file or directory"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Model checkpoint path"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process all videos in directory"
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Generate natural language explanation"
    )
    parser.add_argument(
        "--use_videomae",
        action="store_true",
        default=True,
        help="Use VideoMAE for feature extraction"
    )
    parser.add_argument(
        "--simple_extractor",
        action="store_true",
        help="Use simple feature extractor (no GPU required)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (cuda/cpu)"
    )
    parser.add_argument(
        "--max_duration",
        type=int,
        default=60,
        help="Maximum video duration to process (seconds)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for batch results"
    )

    # Context (optional)
    parser.add_argument("--platform", type=str, default="youtube",
                        choices=["tiktok", "youtube", "instagram", "facebook", "twitter"])
    parser.add_argument("--likes", type=int, default=0)
    parser.add_argument("--shares", type=int, default=0)
    parser.add_argument("--comments", type=int, default=0)
    parser.add_argument("--views", type=int, default=0)

    return parser.parse_args()


def detect_model_config(state_dict: dict) -> dict:
    """Auto-detect model configuration from checkpoint state dict.

    This analyzes the shapes of saved weights to determine the model architecture.
    """
    config = {
        "video_input_dim": 1536,
        "visual_hidden_dim": 512,
        "num_transformer_layers": 4,
        "num_attention_heads": 8,
        "max_seq_len": 300,
        "dropout": 0.1,
    }

    # Detect visual_hidden_dim from input projection
    if "visual_tower.input_projection.0.weight" in state_dict:
        config["visual_hidden_dim"] = state_dict["visual_tower.input_projection.0.weight"].shape[0]

    # Detect max_seq_len from positional encoding
    if "visual_tower.positional_encoding.position_embeddings.weight" in state_dict:
        config["max_seq_len"] = state_dict["visual_tower.positional_encoding.position_embeddings.weight"].shape[0]

    # Count transformer layers
    layer_count = 0
    while f"visual_tower.transformer.layers.{layer_count}.self_attn.in_proj_weight" in state_dict:
        layer_count += 1
    if layer_count > 0:
        config["num_transformer_layers"] = layer_count

    # Detect attention heads from in_proj size
    if "visual_tower.transformer.layers.0.self_attn.in_proj_weight" in state_dict:
        in_proj_size = state_dict["visual_tower.transformer.layers.0.self_attn.in_proj_weight"].shape[0]
        # in_proj_weight has shape [3 * hidden_dim, hidden_dim] for Q, K, V
        # Each head has head_dim = hidden_dim / num_heads
        hidden_dim = config["visual_hidden_dim"]
        # Default to 8, but adjust based on common configurations
        if hidden_dim == 256:
            config["num_attention_heads"] = 4
        elif hidden_dim == 384:
            config["num_attention_heads"] = 6
        elif hidden_dim == 512:
            config["num_attention_heads"] = 8

    return config


def load_model(checkpoint_path: str = None, device: str = None):
    """Load the prediction model with auto-detected configuration."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load checkpoint first to detect config
    if checkpoint_path and Path(checkpoint_path).exists():
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Check if config was saved in checkpoint
        if "model_config" in checkpoint:
            config = checkpoint["model_config"]
            print(f"Using saved config: {config['visual_hidden_dim']}d, "
                  f"{config['num_transformer_layers']} layers")
        else:
            # Auto-detect from state dict
            config = detect_model_config(checkpoint["model_state_dict"])
            print(f"Auto-detected config: {config['visual_hidden_dim']}d, "
                  f"{config['num_transformer_layers']} layers, "
                  f"{config['max_seq_len']} max_seq_len")

        # Create model with detected config
        model = VideoPerformancePredictor(**config)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        print("No checkpoint provided - using untrained model")
        print("Train with: python scripts/train.py")
        model = VideoPerformancePredictor()

    model = model.to(device)
    model.eval()

    return model, device


def predict_single_video(
    video_path: str,
    model: VideoPerformancePredictor,
    feature_extractor,
    device: str,
    context: dict = None,
    max_duration: int = 60,
    explain: bool = False,
):
    """Predict performance for a single video."""
    video_path = Path(video_path)
    print(f"\n{'='*60}")
    print(f"Processing: {video_path.name}")
    print(f"{'='*60}")

    # Extract features
    print("Extracting video features...")
    try:
        features = feature_extractor.extract_features(
            video_path,
            end_time=max_duration,
        )
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

    duration = features.shape[0]
    print(f"Video duration: {duration} seconds")

    # Prepare context
    if context is None:
        context = {}

    context_continuous = torch.tensor([
        context.get("likes", 0),
        context.get("shares", 0),
        context.get("comments", 0),
        context.get("views", 0),
    ], dtype=torch.float32)

    platform_map = {"tiktok": 0, "youtube": 1, "instagram": 2, "facebook": 3, "twitter": 4}
    context_categorical = {
        "platform": platform_map.get(context.get("platform", "youtube"), 1),
        "time_bucket": context.get("posting_hour", 12),
    }

    # Create predictor and get predictions
    predictor = Predictor(model=model, device=device)
    result = predictor.predict_single(
        features,
        context_continuous,
        context_categorical,
    )

    # Display results
    print(f"\n{'='*40}")
    print("PREDICTION RESULTS")
    print(f"{'='*40}")
    print(f"Predicted Bucket: {result['predicted_bucket']}")
    print(f"Regression Score: {result['regression_score']:.3f}")
    print(f"Ranking Score:    {result['ranking_score']:.3f}")

    # Display uncertainty-aware prediction interval if available
    if "prediction_interval" in result:
        interval = result["prediction_interval"]

        # Convert to percentages and clamp to valid range (0-100%)
        lower_pct = max(0, min(100, interval['lower'] * 100))
        upper_pct = max(0, min(100, interval['upper'] * 100))
        median_pct = max(0, min(100, interval['median'] * 100))
        conf_pct = int(interval['confidence'] * 100)
        width_pct = upper_pct - lower_pct

        # Determine certainty level
        if width_pct < 20:
            certainty = "High"
            certainty_desc = "Model is confident"
        elif width_pct < 40:
            certainty = "Medium"
            certainty_desc = "Model is moderately confident"
        else:
            certainty = "Low"
            certainty_desc = "Model is uncertain"

        print(f"\n{'='*40}")
        print("PERFORMANCE ESTIMATE")
        print(f"{'='*40}")
        print(f"  Expected Performance: {median_pct:.0f}%")
        print(f"  Likely Range:         {lower_pct:.0f}% - {upper_pct:.0f}%")
        print(f"  Confidence:           {conf_pct}%")
        print(f"  Model Certainty:      {certainty} ({certainty_desc})")

        # Visual bar showing the range
        bar_width = 40
        low_pos = int(lower_pct / 100 * bar_width)
        high_pos = int(upper_pct / 100 * bar_width)
        med_pos = int(median_pct / 100 * bar_width)

        bar = ["-"] * bar_width
        for i in range(low_pos, min(high_pos + 1, bar_width)):
            bar[i] = "█"
        if 0 <= med_pos < bar_width:
            bar[med_pos] = "●"

        print(f"\n  0%|{''.join(bar)}|100%")
        print(f"      {'█'} = likely range, {'●'} = best estimate")

        print(f"\n  What this means:")
        print(f"  Your video is expected to score around {median_pct:.0f}% (out of 100).")
        print(f"  With {conf_pct}% confidence, it will score between {lower_pct:.0f}% and {upper_pct:.0f}%.")

    print(f"\nBucket Probabilities:")
    for bucket, prob in result['bucket_probabilities'].items():
        bar = "█" * int(prob * 20)
        print(f"  {bucket:8s}: {prob:5.1%} {bar}")

    # Display popularity prediction if available
    if "predicted_views" in result:
        views_info = result["predicted_views"]
        raw_views = views_info["raw"]
        formatted = views_info["formatted"]
        bucket = views_info.get("bucket_from_classifier", views_info["bucket"])

        # Compute view range (using log-scale uncertainty)
        import math
        log_views = math.log1p(raw_views) if raw_views > 0 else 0
        uncertainty = 0.7  # ~2x range in each direction
        if log_views > 0:
            lower_views = max(0, math.expm1(log_views - uncertainty))
            upper_views = math.expm1(log_views + uncertainty)
        else:
            # Fallback for zero/invalid predictions
            lower_views = 0
            upper_views = 1000

        # Format range
        def format_views(v):
            if v >= 1_000_000:
                return f"{v / 1_000_000:.1f}M"
            elif v >= 1_000:
                return f"{v / 1_000:.0f}K"
            else:
                return f"{int(v)}"

        print(f"\n{'='*40}")
        print("POPULARITY PREDICTION")
        print(f"{'='*40}")

        # Check for prediction inconsistency
        is_consistent = views_info.get("predictions_consistent", True)
        used_fallback = views_info.get("used_classifier_fallback", False)

        if not is_consistent:
            print(f"  ⚠ WARNING: Regression and classifier disagree!")
            if "_debug" in views_info:
                debug = views_info["_debug"]
                print(f"    - Regression predicted: {debug['regression_bucket']}")
                print(f"    - Classifier predicted: {debug['classifier_bucket']}")
            if used_fallback:
                print(f"    - Using classifier prediction as fallback")
            print()

        print(f"  Predicted Views:  {format_views(lower_views)} - {format_views(upper_views)} (expected: {formatted})")
        print(f"  View Tier:        {bucket}")

        # Show bucket confidence if available
        if "bucket_confidence" in views_info:
            conf_pct = int(views_info["bucket_confidence"] * 100)
            print(f"  Tier Confidence:  {conf_pct}%")

        # Show view tier probabilities if available
        if "view_bucket_probabilities" in result:
            print(f"\n  View Tier Probabilities:")
            for tier, prob in result["view_bucket_probabilities"].items():
                bar = "█" * int(prob * 20)
                print(f"    {tier:10s}: {prob:5.1%} {bar}")

        # Plain language explanation
        print(f"\n  What this means:")
        print(f"  This video is predicted to get around {formatted} views.")
        print(f"  It will likely fall in the {bucket} views tier.")

        if not is_consistent:
            print(f"\n  Note: The model's two prediction methods disagreed.")
            print(f"  This may indicate the model needs more training on view prediction.")

    print(f"\nTemporal Analysis:")
    print(f"  Hook Strength:        {result['hook_strength']:.3f}")
    print(f"  Engagement Drop Time: {result['engagement_drop_time']}s")

    # Generate explanation
    if explain:
        print(f"\n{'='*40}")
        print("EXPLANATION")
        print(f"{'='*40}")

        explainer = LLMExplainer()
        summary = explainer.create_summary(
            result,
            result['attention_weights'],
            {"continuous": context_continuous.tolist(), "categorical": context_categorical},
        )
        explanation = explainer.generate_explanation(summary)
        print(explanation)

    return result


def predict_batch(
    video_dir: str,
    model: VideoPerformancePredictor,
    feature_extractor,
    device: str,
    max_duration: int = 60,
    output_file: str = None,
):
    """Predict performance for all videos in a directory."""
    video_dir = Path(video_dir)

    # Find videos
    video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    video_files = []
    for ext in video_extensions:
        video_files.extend(video_dir.glob(f"*{ext}"))

    if not video_files:
        print(f"No video files found in {video_dir}")
        return

    print(f"Found {len(video_files)} videos")

    results = []
    predictor = Predictor(model=model, device=device)

    for video_path in video_files:
        try:
            print(f"\nProcessing: {video_path.name}")

            features = feature_extractor.extract_features(
                video_path,
                end_time=max_duration,
                show_progress=False,
            )

            result = predictor.predict_single(features)
            result["video_id"] = video_path.stem
            result["video_path"] = str(video_path)
            results.append(result)

            print(f"  Prediction: {result['predicted_bucket']} "
                  f"(score: {result['regression_score']:.3f})")

        except Exception as e:
            print(f"  Error: {e}")

    # Summary
    print(f"\n{'='*60}")
    print("BATCH SUMMARY")
    print(f"{'='*60}")

    bucket_counts = {}
    for r in results:
        bucket = r['predicted_bucket']
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

    print(f"Total processed: {len(results)}")
    print("Distribution:")
    for bucket in ["Low", "Medium", "High", "Viral"]:
        count = bucket_counts.get(bucket, 0)
        pct = count / len(results) * 100 if results else 0
        print(f"  {bucket}: {count} ({pct:.1f}%)")

    # Rank videos
    print("\nTop 5 by ranking score:")
    sorted_results = sorted(results, key=lambda x: x['ranking_score'], reverse=True)
    for i, r in enumerate(sorted_results[:5], 1):
        print(f"  {i}. {r['video_id']}: {r['ranking_score']:.3f} ({r['predicted_bucket']})")

    # Save results
    if output_file:
        import json
        # Convert tensors to lists for JSON
        json_results = []
        for r in results:
            json_r = {k: v.tolist() if isinstance(v, torch.Tensor) else v
                      for k, v in r.items()}
            json_results.append(json_r)

        with open(output_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    return results


def main():
    args = parse_args()

    # Determine device
    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load model
    model, device = load_model(args.checkpoint, device)

    # Create feature extractor
    use_videomae = args.use_videomae and not args.simple_extractor
    print(f"Feature extractor: {'VideoMAE' if use_videomae else 'Simple'}")

    feature_extractor = create_feature_extractor(
        use_videomae=use_videomae,
        device=device,
    )

    # Process input
    input_path = Path(args.input)

    if args.batch or input_path.is_dir():
        # Batch processing
        predict_batch(
            input_path,
            model,
            feature_extractor,
            device,
            max_duration=args.max_duration,
            output_file=args.output,
        )
    else:
        # Single video
        context = {
            "platform": args.platform,
            "likes": args.likes,
            "shares": args.shares,
            "comments": args.comments,
            "views": args.views,
        }

        predict_single_video(
            input_path,
            model,
            feature_extractor,
            device,
            context=context,
            max_duration=args.max_duration,
            explain=args.explain,
        )


if __name__ == "__main__":
    main()
