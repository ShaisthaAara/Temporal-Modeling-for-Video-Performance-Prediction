"""
LLM Explanation Layer.

Translates model outputs into natural language explanations.
The LLM's role is semantic projection, NOT prediction.

From PDF:
"It translates the structured, numeric outputs of the predictive
model into human-understandable language."
"""

import json
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict, field


@dataclass
class PredictionSummary:
    """
    Structured summary of model predictions for LLM consumption.

    This intermediate representation bridges the numeric model outputs
    and the natural language explanation.
    """

    # Core predictions
    predicted_score: float
    predicted_bucket: str
    bucket_probabilities: Dict[str, float]

    # Temporal insights (from attention)
    hook_strength: float  # 0-1, attention in first 5 seconds
    engagement_drop_time: int  # seconds where attention drops
    attention_pattern: str  # "front_loaded", "distributed", "back_loaded"

    # Context information
    platform: str = "unknown"
    posting_hour: int = 0
    view_count: int = 0
    like_count: int = 0

    # Ranking (optional, for comparisons)
    ranking_score: float = 0.0
    ranking_percentile: Optional[float] = None

    def to_json(self) -> str:
        """Convert to JSON for LLM prompt."""
        return json.dumps(asdict(self), indent=2)


class LLMExplainer:
    """
    Generates natural language explanations from model predictions.

    Design Philosophy:
    - LLM is NOT used for prediction (that's the ML model's job)
    - LLM translates structured diagnostics to human-readable insights
    - Provides actionable recommendations based on model analysis

    The explanation layer is:
    - Independently evaluable (can test without ML model)
    - Replaceable (can swap LLMs without retraining)
    - Auditable (clear information flow)
    """

    BUCKET_NAMES = ["Low", "Medium", "High", "Viral"]
    PLATFORM_NAMES = ["tiktok", "youtube", "instagram", "facebook", "twitter"]

    ATTENTION_PATTERNS = {
        "front_loaded": "strong hook with rapid decay",
        "distributed": "consistent engagement throughout",
        "back_loaded": "slow start building to climax",
    }

    def __init__(
        self,
        llm_client: Any = None,
        model_name: str = "gpt-4",
    ):
        """
        Initialize the explainer.

        Args:
            llm_client: API client for LLM (OpenAI, Anthropic, etc.)
            model_name: Name of the LLM model to use
        """
        self.llm_client = llm_client
        self.model_name = model_name

    def create_summary(
        self,
        predictions: Dict,
        attention_weights: List[float],
        context: Optional[Dict] = None,
    ) -> PredictionSummary:
        """
        Create structured summary from model outputs.

        Args:
            predictions: Dict from Predictor.predict_single()
            attention_weights: Temporal attention weights
            context: Optional context information

        Returns:
            PredictionSummary object
        """
        # Classify attention pattern
        attention_pattern = self._classify_attention_pattern(attention_weights)

        # Get context info
        platform = "unknown"
        posting_hour = 0
        view_count = 0
        like_count = 0

        if context:
            if "categorical" in context and "platform" in context["categorical"]:
                platform_idx = context["categorical"]["platform"]
                if platform_idx < len(self.PLATFORM_NAMES):
                    platform = self.PLATFORM_NAMES[platform_idx]

            if "continuous" in context:
                like_count = int(context["continuous"][0])
                view_count = int(context["continuous"][3])

        return PredictionSummary(
            predicted_score=predictions["regression_score"],
            predicted_bucket=predictions["predicted_bucket"],
            bucket_probabilities=predictions["bucket_probabilities"],
            hook_strength=predictions["hook_strength"],
            engagement_drop_time=predictions["engagement_drop_time"],
            attention_pattern=attention_pattern,
            platform=platform,
            posting_hour=posting_hour,
            view_count=view_count,
            like_count=like_count,
            ranking_score=predictions["ranking_score"],
        )

    def _classify_attention_pattern(
        self,
        attention_weights: List[float],
    ) -> str:
        """Classify the attention pattern from weights."""
        if not attention_weights:
            return "distributed"

        n = len(attention_weights)
        first_half = sum(attention_weights[: n // 2])
        second_half = sum(attention_weights[n // 2:])
        total = first_half + second_half + 1e-8

        first_ratio = first_half / total
        second_ratio = second_half / total

        if first_ratio > 0.65:
            return "front_loaded"
        elif second_ratio > 0.55:
            return "back_loaded"
        else:
            return "distributed"

    def generate_explanation(
        self,
        summary: PredictionSummary,
        style: str = "marketing",
        include_recommendations: bool = True,
    ) -> str:
        """
        Generate natural language explanation.

        Args:
            summary: PredictionSummary object
            style: Explanation style ("marketing", "technical", "casual")
            include_recommendations: Whether to include improvement suggestions

        Returns:
            Natural language explanation string
        """
        if self.llm_client is not None:
            return self._generate_with_llm(summary, style, include_recommendations)
        else:
            return self._generate_template_based(summary, include_recommendations)

    def _generate_with_llm(
        self,
        summary: PredictionSummary,
        style: str,
        include_recommendations: bool,
    ) -> str:
        """Generate explanation using LLM API."""
        style_instructions = {
            "marketing": "Use professional marketing terminology. Be concise and actionable.",
            "technical": "Include technical metrics and detailed analysis.",
            "casual": "Use friendly, accessible language for non-experts.",
        }

        prompt = f"""You are an expert marketing video analyst. Analyze the following
prediction summary and provide insights about the video's predicted performance.

{style_instructions.get(style, style_instructions["marketing"])}

PREDICTION SUMMARY:
{summary.to_json()}

Based on this data, explain:
1. Why the video is predicted to achieve {summary.predicted_bucket} performance
2. What the attention pattern ({summary.attention_pattern}) tells us about viewer engagement
3. The significance of the hook strength ({summary.hook_strength:.2f})
"""
        if include_recommendations:
            prompt += """
4. One specific, actionable recommendation to improve performance
"""

        prompt += """
Keep your response to 3-4 sentences maximum. Be specific and data-driven."""

        # This would call the actual LLM API
        # For now, fall back to template
        # response = self.llm_client.complete(prompt)
        # return response.text

        return self._generate_template_based(summary, include_recommendations)

    def _generate_template_based(
        self,
        summary: PredictionSummary,
        include_recommendations: bool,
    ) -> str:
        """
        Generate explanation using templates when LLM is unavailable.

        This provides a reliable fallback that still offers useful insights.
        """
        # Hook quality assessment
        if summary.hook_strength > 0.7:
            hook_desc = "excellent"
            hook_insight = "The opening seconds strongly capture viewer attention."
        elif summary.hook_strength > 0.4:
            hook_desc = "moderate"
            hook_insight = "The hook captures attention but could be more compelling."
        else:
            hook_desc = "weak"
            hook_insight = "The opening fails to grab immediate attention."

        # Pattern description
        pattern_desc = self.ATTENTION_PATTERNS.get(
            summary.attention_pattern,
            "variable engagement pattern"
        )

        # Build explanation
        explanation = (
            f"This video is predicted to achieve **{summary.predicted_bucket}** performance "
            f"(confidence: {summary.bucket_probabilities.get(summary.predicted_bucket, 0):.0%}). "
            f"{hook_insight} "
            f"The attention pattern shows {pattern_desc}, "
            f"with engagement dropping around second {summary.engagement_drop_time}."
        )

        # Add recommendation
        if include_recommendations:
            recommendation = self._generate_recommendation(summary)
            explanation += f"\n\n**Recommendation:** {recommendation}"

        return explanation

    def _generate_recommendation(self, summary: PredictionSummary) -> str:
        """Generate a specific recommendation based on the analysis."""
        recommendations = []

        # Hook-based recommendations
        if summary.hook_strength < 0.4:
            recommendations.append(
                "Strengthen the first 3-5 seconds with more visually striking content, "
                "movement, or an attention-grabbing element."
            )

        # Pattern-based recommendations
        if summary.attention_pattern == "front_loaded":
            if summary.engagement_drop_time < 10:
                recommendations.append(
                    "Add visual variety or scene changes after the hook to "
                    "maintain engagement beyond the opening."
                )

        elif summary.attention_pattern == "back_loaded":
            recommendations.append(
                "Consider restructuring to move compelling content earlier - "
                "many viewers drop off before reaching the best parts."
            )

        # Bucket-based recommendations
        if summary.predicted_bucket == "Low":
            recommendations.append(
                "Consider testing multiple hook variations to find "
                "what resonates with your target audience."
            )

        # Return most relevant recommendation
        if recommendations:
            return recommendations[0]
        else:
            return (
                "Continue with current approach - the temporal pacing "
                "effectively maintains viewer interest."
            )

    def explain_comparison(
        self,
        summary_a: PredictionSummary,
        summary_b: PredictionSummary,
        probability_a_wins: float,
    ) -> str:
        """
        Generate explanation for a video comparison.

        Args:
            summary_a: Summary for video A
            summary_b: Summary for video B
            probability_a_wins: P(A outperforms B)

        Returns:
            Comparison explanation string
        """
        winner = "A" if probability_a_wins > 0.5 else "B"
        confidence = max(probability_a_wins, 1 - probability_a_wins)

        winner_summary = summary_a if winner == "A" else summary_b
        loser_summary = summary_b if winner == "A" else summary_a

        explanation = (
            f"**Video {winner}** is predicted to outperform "
            f"(confidence: {confidence:.0%}).\n\n"
        )

        # Compare hooks
        if winner_summary.hook_strength > loser_summary.hook_strength + 0.2:
            explanation += (
                f"- Video {winner} has a significantly stronger hook "
                f"({winner_summary.hook_strength:.2f} vs {loser_summary.hook_strength:.2f})\n"
            )

        # Compare patterns
        if winner_summary.attention_pattern != loser_summary.attention_pattern:
            explanation += (
                f"- Video {winner}'s {winner_summary.attention_pattern.replace('_', ' ')} "
                f"pattern better maintains engagement\n"
            )

        # Compare buckets
        explanation += (
            f"- Predicted performance: {winner_summary.predicted_bucket} "
            f"vs {loser_summary.predicted_bucket}"
        )

        return explanation

    def batch_explain(
        self,
        summaries: List[PredictionSummary],
    ) -> List[str]:
        """
        Generate explanations for multiple videos.

        Args:
            summaries: List of PredictionSummary objects

        Returns:
            List of explanation strings
        """
        return [
            self.generate_explanation(summary)
            for summary in summaries
        ]
