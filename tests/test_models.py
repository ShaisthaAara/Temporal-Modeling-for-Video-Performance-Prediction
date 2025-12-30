"""
Tests for model components.

Run with: pytest tests/test_models.py -v
"""

import pytest
import torch
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.components.positional_encoding import (
    LearnedPositionalEncoding,
    SinusoidalPositionalEncoding,
)
from src.models.components.attention_pooling import (
    AttentionPooling,
    MultiHeadAttentionPooling,
)
from src.models.visual_tower import VisualTower
from src.models.context_tower import ContextTower
from src.models.fusion import LateFusion, GatedFusion
from src.models.output_heads import (
    RegressionHead,
    RankingHead,
    BucketingHead,
    UncertaintyHead,
    MultiTaskOutputHeads,
)
from src.models.full_model import VideoPerformancePredictor
from src.losses.combined_loss import QuantileLoss, IntervalLoss


class TestPositionalEncoding:
    """Tests for positional encoding modules."""

    def test_learned_encoding_shape(self):
        """Test learned positional encoding output shape."""
        batch_size, seq_len, d_model = 4, 20, 512
        pe = LearnedPositionalEncoding(d_model=d_model, max_seq_len=100)

        x = torch.randn(batch_size, seq_len, d_model)
        output = pe(x)

        assert output.shape == x.shape

    def test_sinusoidal_encoding_shape(self):
        """Test sinusoidal positional encoding output shape."""
        batch_size, seq_len, d_model = 4, 20, 512
        pe = SinusoidalPositionalEncoding(d_model=d_model, max_seq_len=100)

        x = torch.randn(batch_size, seq_len, d_model)
        output = pe(x)

        assert output.shape == x.shape

    def test_encoding_adds_position_info(self):
        """Test that encoding adds different values at different positions."""
        d_model = 512
        pe = LearnedPositionalEncoding(d_model=d_model, max_seq_len=100)

        # Two identical inputs
        x = torch.zeros(1, 10, d_model)
        output = pe(x)

        # Different positions should have different values
        assert not torch.allclose(output[0, 0], output[0, 5])


class TestAttentionPooling:
    """Tests for attention pooling modules."""

    def test_attention_pooling_shape(self):
        """Test attention pooling output shape."""
        batch_size, seq_len, hidden_dim = 4, 20, 512
        pool = AttentionPooling(hidden_dim=hidden_dim)

        x = torch.randn(batch_size, seq_len, hidden_dim)
        pooled, attention = pool(x)

        assert pooled.shape == (batch_size, hidden_dim)
        assert attention.shape == (batch_size, seq_len)

    def test_attention_sums_to_one(self):
        """Test that attention weights sum to 1."""
        batch_size, seq_len, hidden_dim = 4, 20, 512
        pool = AttentionPooling(hidden_dim=hidden_dim)

        x = torch.randn(batch_size, seq_len, hidden_dim)
        _, attention = pool(x)

        sums = attention.sum(dim=1)
        assert torch.allclose(sums, torch.ones(batch_size), atol=1e-5)

    def test_attention_with_mask(self):
        """Test attention pooling with padding mask."""
        batch_size, seq_len, hidden_dim = 2, 20, 512
        pool = AttentionPooling(hidden_dim=hidden_dim)

        x = torch.randn(batch_size, seq_len, hidden_dim)

        # Mask last 5 positions
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        mask[:, -5:] = True

        _, attention = pool(x, mask=mask)

        # Masked positions should have ~0 attention
        assert attention[:, -5:].sum() < 0.01

    def test_multihead_attention_pooling(self):
        """Test multi-head attention pooling."""
        batch_size, seq_len, hidden_dim = 4, 20, 512
        pool = MultiHeadAttentionPooling(hidden_dim=hidden_dim, num_heads=4)

        x = torch.randn(batch_size, seq_len, hidden_dim)
        pooled, attention = pool(x)

        assert pooled.shape == (batch_size, hidden_dim)
        assert attention.shape == (batch_size, seq_len)


class TestVisualTower:
    """Tests for Visual Tower (Temporal Transformer)."""

    def test_visual_tower_shape(self):
        """Test visual tower output shapes."""
        batch_size, seq_len = 4, 30
        input_dim, hidden_dim = 1536, 512

        tower = VisualTower(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            num_heads=4,
        )

        x = torch.randn(batch_size, seq_len, input_dim)
        v, attention = tower(x)

        assert v.shape == (batch_size, hidden_dim)
        assert attention.shape == (batch_size, seq_len)

    def test_visual_tower_with_mask(self):
        """Test visual tower with padding mask."""
        batch_size, seq_len = 2, 30
        input_dim, hidden_dim = 1536, 512

        tower = VisualTower(input_dim=input_dim, hidden_dim=hidden_dim)

        x = torch.randn(batch_size, seq_len, input_dim)
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        mask[0, 20:] = True  # First sample has length 20
        mask[1, 25:] = True  # Second sample has length 25

        v, attention = tower(x, mask=mask)

        assert v.shape == (batch_size, hidden_dim)
        # Masked positions should have low attention
        assert attention[0, 20:].sum() < 0.1

    def test_temporal_features(self):
        """Test getting per-timestep features."""
        batch_size, seq_len = 4, 30
        input_dim, hidden_dim = 1536, 512

        tower = VisualTower(input_dim=input_dim, hidden_dim=hidden_dim)

        x = torch.randn(batch_size, seq_len, input_dim)
        z = tower.get_temporal_features(x)

        assert z.shape == (batch_size, seq_len, hidden_dim)


class TestContextTower:
    """Tests for Context Tower."""

    def test_context_tower_shape(self):
        """Test context tower output shape."""
        batch_size = 4
        tower = ContextTower(
            num_continuous_features=4,
            categorical_dims={"platform": 5, "time_bucket": 24},
            output_dim=128,
        )

        continuous = torch.randn(batch_size, 4)
        categorical = {
            "platform": torch.randint(0, 5, (batch_size,)),
            "time_bucket": torch.randint(0, 24, (batch_size,)),
        }

        c = tower(continuous, categorical)
        assert c.shape == (batch_size, 128)

    def test_log_transform(self):
        """Test log(1+x) transformation."""
        tower = ContextTower()

        x = torch.tensor([0.0, 1.0, 100.0, 10000.0])
        transformed = tower.log_transform(x)

        # log(1+0) = 0
        assert transformed[0].item() == pytest.approx(0.0)
        # log(1+1) = log(2) ≈ 0.693
        assert transformed[1].item() == pytest.approx(0.693, abs=0.01)

    def test_forward_with_missing(self):
        """Test handling missing features."""
        batch_size = 4
        tower = ContextTower()

        # Forward with all features missing
        c = tower.forward_with_missing(batch_size=batch_size)
        assert c.shape == (batch_size, 128)


class TestFusion:
    """Tests for fusion modules."""

    def test_late_fusion_shape(self):
        """Test late fusion output shape."""
        batch_size = 4
        fusion = LateFusion(
            visual_dim=512,
            context_dim=128,
            output_dim=256,
        )

        v = torch.randn(batch_size, 512)
        c = torch.randn(batch_size, 128)

        fused = fusion(v, c)
        assert fused.shape == (batch_size, 256)

    def test_visual_only_forward(self):
        """Test forward with only visual features."""
        batch_size = 4
        fusion = LateFusion(visual_dim=512, context_dim=128, output_dim=256)

        v = torch.randn(batch_size, 512)
        fused = fusion.forward_visual_only(v)

        assert fused.shape == (batch_size, 256)

    def test_gated_fusion(self):
        """Test gated fusion module."""
        batch_size = 4
        fusion = GatedFusion(visual_dim=512, context_dim=128, output_dim=256)

        v = torch.randn(batch_size, 512)
        c = torch.randn(batch_size, 128)

        fused = fusion(v, c)
        assert fused.shape == (batch_size, 256)


class TestOutputHeads:
    """Tests for output heads."""

    def test_regression_head(self):
        """Test regression head output."""
        batch_size = 4
        head = RegressionHead(input_dim=256)

        x = torch.randn(batch_size, 256)
        output = head(x)

        assert output.shape == (batch_size,)

    def test_ranking_head(self):
        """Test ranking head output and comparison."""
        batch_size = 4
        head = RankingHead(input_dim=256)

        x_i = torch.randn(batch_size, 256)
        x_j = torch.randn(batch_size, 256)

        score = head(x_i)
        prob = head.compare(x_i, x_j)

        assert score.shape == (batch_size,)
        assert prob.shape == (batch_size,)
        assert torch.all((prob >= 0) & (prob <= 1))

    def test_bucketing_head(self):
        """Test bucketing head output."""
        batch_size = 4
        num_buckets = 4
        head = BucketingHead(input_dim=256, num_buckets=num_buckets)

        x = torch.randn(batch_size, 256)

        logits = head(x)
        bucket = head.predict_bucket(x)
        probs = head.predict_probs(x)

        assert logits.shape == (batch_size, num_buckets)
        assert bucket.shape == (batch_size,)
        assert probs.shape == (batch_size, num_buckets)
        assert torch.allclose(probs.sum(dim=1), torch.ones(batch_size), atol=1e-5)

    def test_multi_task_heads(self):
        """Test combined multi-task heads."""
        batch_size = 4
        heads = MultiTaskOutputHeads(input_dim=256)

        x = torch.randn(batch_size, 256)
        outputs = heads(x)

        assert "regression" in outputs
        assert "ranking_score" in outputs
        assert "bucket_logits" in outputs
        assert outputs["regression"].shape == (batch_size,)


class TestFullModel:
    """Tests for the complete VideoPerformancePredictor model."""

    @pytest.fixture
    def model(self):
        """Create model for testing."""
        return VideoPerformancePredictor(
            video_input_dim=1536,
            visual_hidden_dim=256,  # Smaller for testing
            num_transformer_layers=2,
            num_attention_heads=4,
            max_seq_len=60,
        )

    def test_forward_pass(self, model):
        """Test forward pass through full model."""
        batch_size, seq_len = 4, 30

        video_features = torch.randn(batch_size, seq_len, 1536)
        context_continuous = torch.randn(batch_size, 4)
        context_categorical = {
            "platform": torch.randint(0, 5, (batch_size,)),
            "time_bucket": torch.randint(0, 24, (batch_size,)),
        }

        predictions, attention = model(
            video_features,
            context_continuous,
            context_categorical,
        )

        assert "regression" in predictions
        assert "ranking_score" in predictions
        assert "bucket_logits" in predictions
        assert attention.shape == (batch_size, seq_len)

    def test_forward_with_mask(self, model):
        """Test forward pass with padding mask."""
        batch_size, seq_len = 2, 30

        video_features = torch.randn(batch_size, seq_len, 1536)
        context_continuous = torch.randn(batch_size, 4)
        context_categorical = {
            "platform": torch.randint(0, 5, (batch_size,)),
            "time_bucket": torch.randint(0, 24, (batch_size,)),
        }
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        mask[0, 20:] = True

        predictions, attention = model(
            video_features,
            context_continuous,
            context_categorical,
            video_mask=mask,
        )

        assert predictions["regression"].shape == (batch_size,)

    def test_visual_only_forward(self, model):
        """Test forward with only visual features."""
        batch_size, seq_len = 4, 30

        video_features = torch.randn(batch_size, seq_len, 1536)

        predictions, attention = model.forward_visual_only(video_features)

        assert "regression" in predictions
        assert attention.shape == (batch_size, seq_len)

    def test_get_embeddings(self, model):
        """Test getting intermediate embeddings."""
        batch_size, seq_len = 4, 30

        video_features = torch.randn(batch_size, seq_len, 1536)
        context_continuous = torch.randn(batch_size, 4)
        context_categorical = {
            "platform": torch.randint(0, 5, (batch_size,)),
            "time_bucket": torch.randint(0, 24, (batch_size,)),
        }

        embeddings = model.get_embeddings(
            video_features,
            context_continuous,
            context_categorical,
        )

        assert "visual" in embeddings
        assert "context" in embeddings
        assert "fused" in embeddings
        assert embeddings["visual"].shape == (batch_size, 256)
        assert embeddings["context"].shape == (batch_size, 128)

    def test_interpretability_signals(self, model):
        """Test getting interpretability signals."""
        batch_size, seq_len = 4, 30

        video_features = torch.randn(batch_size, seq_len, 1536)
        context_continuous = torch.randn(batch_size, 4)
        context_categorical = {
            "platform": torch.randint(0, 5, (batch_size,)),
            "time_bucket": torch.randint(0, 24, (batch_size,)),
        }

        signals = model.get_interpretability_signals(
            video_features,
            context_continuous,
            context_categorical,
        )

        assert "predictions" in signals
        assert "attention_weights" in signals
        assert "hook_strength" in signals
        assert "engagement_drop_time" in signals

    def test_model_is_trainable(self, model):
        """Test that gradients flow through model."""
        batch_size, seq_len = 2, 20

        video_features = torch.randn(batch_size, seq_len, 1536)
        context_continuous = torch.randn(batch_size, 4)
        context_categorical = {
            "platform": torch.randint(0, 5, (batch_size,)),
            "time_bucket": torch.randint(0, 24, (batch_size,)),
        }

        predictions, _ = model(
            video_features,
            context_continuous,
            context_categorical,
        )

        # Compute loss using ALL outputs to ensure gradients flow everywhere
        loss = (
            predictions["regression"].mean()
            + predictions["ranking_score"].mean()
            + predictions["bucket_logits"].mean()
        )
        if "prediction_interval" in predictions:
            loss = loss + predictions["prediction_interval"]["median"].mean()
        loss.backward()

        # Check gradients exist for core model components (not all params)
        # Some output head params may have zero grad if not used in loss
        has_visual_grad = any(
            param.grad is not None and param.grad.abs().sum() > 0
            for name, param in model.visual_tower.named_parameters()
            if param.requires_grad
        )
        has_fusion_grad = any(
            param.grad is not None and param.grad.abs().sum() > 0
            for name, param in model.fusion.named_parameters()
            if param.requires_grad
        )

        assert has_visual_grad, "Visual tower has no gradients"
        assert has_fusion_grad, "Fusion has no gradients"


class TestUncertaintyHead:
    """Tests for UncertaintyHead (prediction intervals)."""

    def test_uncertainty_head_shape(self):
        """Test uncertainty head output shape."""
        batch_size = 4
        head = UncertaintyHead(input_dim=256)

        x = torch.randn(batch_size, 256)
        output = head(x)

        # Should output [batch, 3] for lower, median, upper
        assert output.shape == (batch_size, 3)

    def test_quantile_ordering(self):
        """Test that lower <= median <= upper (monotonicity guarantee)."""
        batch_size = 100
        head = UncertaintyHead(input_dim=256)

        # Test with random inputs
        x = torch.randn(batch_size, 256)
        output = head(x)

        lower = output[:, 0]
        median = output[:, 1]
        upper = output[:, 2]

        # Check ordering
        assert torch.all(lower <= median), "Lower should be <= median"
        assert torch.all(median <= upper), "Median should be <= upper"

    def test_predict_interval(self):
        """Test predict_interval returns named dict."""
        batch_size = 4
        head = UncertaintyHead(input_dim=256)

        x = torch.randn(batch_size, 256)
        interval = head.predict_interval(x)

        assert "lower" in interval
        assert "median" in interval
        assert "upper" in interval
        assert "confidence" in interval
        assert interval["confidence"] == pytest.approx(0.90)

    def test_interval_width(self):
        """Test interval width computation."""
        batch_size = 4
        head = UncertaintyHead(input_dim=256)

        x = torch.randn(batch_size, 256)
        width = head.get_interval_width(x)

        assert width.shape == (batch_size,)
        # Width should be non-negative (upper >= lower)
        assert torch.all(width >= 0)


class TestQuantileLoss:
    """Tests for quantile loss (pinball loss)."""

    def test_loss_shape(self):
        """Test quantile loss output is scalar."""
        loss_fn = QuantileLoss()

        predictions = torch.randn(4, 3)  # [batch, 3 quantiles]
        targets = torch.randn(4)

        loss = loss_fn(predictions, targets)

        assert loss.shape == ()  # Scalar

    def test_loss_non_negative(self):
        """Test that loss is non-negative."""
        loss_fn = QuantileLoss()

        predictions = torch.randn(100, 3)
        targets = torch.randn(100)

        loss = loss_fn(predictions, targets)

        assert loss >= 0

    def test_perfect_prediction(self):
        """Test loss is low when prediction matches target."""
        loss_fn = QuantileLoss(quantiles=[0.5])

        targets = torch.tensor([0.5, 1.0, -0.5])
        predictions = targets.unsqueeze(-1)  # Perfect median prediction

        loss = loss_fn(predictions, targets)

        assert loss < 0.01  # Should be very low

    def test_asymmetric_penalty(self):
        """Test asymmetric penalty for different quantiles."""
        # For 5th percentile, over-prediction (too high) should be penalized more
        loss_fn_lower = QuantileLoss(quantiles=[0.05])
        # For 95th percentile, under-prediction (too low) should be penalized more
        loss_fn_upper = QuantileLoss(quantiles=[0.95])

        targets = torch.tensor([0.0])

        # Over-prediction (prediction > target)
        over_pred = torch.tensor([[1.0]])
        # Under-prediction (prediction < target)
        under_pred = torch.tensor([[-1.0]])

        # For lower quantile (0.05), over-prediction should have higher loss
        loss_lower_over = loss_fn_lower(over_pred, targets)
        loss_lower_under = loss_fn_lower(under_pred, targets)
        assert loss_lower_over > loss_lower_under

        # For upper quantile (0.95), under-prediction should have higher loss
        loss_upper_over = loss_fn_upper(over_pred, targets)
        loss_upper_under = loss_fn_upper(under_pred, targets)
        assert loss_upper_under > loss_upper_over


class TestIntervalLoss:
    """Tests for interval loss."""

    def test_coverage_loss(self):
        """Test coverage penalty when target is outside interval."""
        loss_fn = IntervalLoss()

        # Target outside interval
        lower = torch.tensor([0.0])
        upper = torch.tensor([1.0])
        targets_inside = torch.tensor([0.5])
        targets_outside = torch.tensor([2.0])

        loss_inside = loss_fn(lower, upper, targets_inside)
        loss_outside = loss_fn(lower, upper, targets_outside)

        # Loss should be higher when target is outside
        assert loss_outside["coverage_loss"] > loss_inside["coverage_loss"]

    def test_sharpness_loss(self):
        """Test sharpness penalty for wide intervals."""
        loss_fn = IntervalLoss()

        targets = torch.tensor([0.5])

        # Narrow interval
        narrow_lower = torch.tensor([0.4])
        narrow_upper = torch.tensor([0.6])

        # Wide interval
        wide_lower = torch.tensor([0.0])
        wide_upper = torch.tensor([1.0])

        loss_narrow = loss_fn(narrow_lower, narrow_upper, targets)
        loss_wide = loss_fn(wide_lower, wide_upper, targets)

        # Sharpness loss should be higher for wider interval
        assert loss_wide["sharpness_loss"] > loss_narrow["sharpness_loss"]


class TestFullModelWithUncertainty:
    """Tests for full model with uncertainty outputs."""

    @pytest.fixture
    def model(self):
        """Create model for testing."""
        return VideoPerformancePredictor(
            video_input_dim=1536,
            visual_hidden_dim=256,
            num_transformer_layers=2,
            num_attention_heads=4,
            max_seq_len=60,
        )

    def test_prediction_interval_in_output(self, model):
        """Test that prediction_interval is in forward output."""
        batch_size, seq_len = 4, 30

        video_features = torch.randn(batch_size, seq_len, 1536)
        context_continuous = torch.randn(batch_size, 4)
        context_categorical = {
            "platform": torch.randint(0, 5, (batch_size,)),
            "time_bucket": torch.randint(0, 24, (batch_size,)),
        }

        predictions, _ = model(
            video_features,
            context_continuous,
            context_categorical,
        )

        assert "prediction_interval" in predictions
        assert "lower" in predictions["prediction_interval"]
        assert "median" in predictions["prediction_interval"]
        assert "upper" in predictions["prediction_interval"]

    def test_uncertainty_gradients(self, model):
        """Test gradients flow through uncertainty head."""
        batch_size, seq_len = 2, 20

        video_features = torch.randn(batch_size, seq_len, 1536)
        context_continuous = torch.randn(batch_size, 4)
        context_categorical = {
            "platform": torch.randint(0, 5, (batch_size,)),
            "time_bucket": torch.randint(0, 24, (batch_size,)),
        }

        predictions, _ = model(
            video_features,
            context_continuous,
            context_categorical,
        )

        # Loss on interval median
        loss = predictions["prediction_interval"]["median"].mean()
        loss.backward()

        # Check at least some uncertainty parameters have gradients
        has_gradients = False
        for name, param in model.output_heads.uncertainty.named_parameters():
            if param.requires_grad and param.grad is not None:
                if param.grad.abs().sum() > 0:
                    has_gradients = True
                    break

        assert has_gradients, "No gradients flowing through uncertainty head"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

