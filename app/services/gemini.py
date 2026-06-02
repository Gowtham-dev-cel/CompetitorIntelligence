import json
import logging

from google import genai
from google.genai import types

from app.core.config import settings
from app.models.schemas import CompetitorInsight

logger = logging.getLogger(__name__)

_client = None

INSIGHT_SYSTEM_PROMPT = """You are a competitive intelligence analyst. Analyze the provided ad data and return structured insights.

For each field:
- Identify recurring patterns across ads
- Frequency should reflect how common a pattern is across the dataset (High: appears in >50% of ads, Medium: 20-50%, Low: <20%)
- Be specific and actionable in your analysis
- For landing pages: assess friction level (how many steps/barriers to convert) and personalization (how tailored the experience is)

Return ONLY valid JSON matching the schema. No additional text."""


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


def generate_competitor_insights(intelligence: dict) -> tuple[dict, dict | None]:
    """Generate structured competitor insights from clustered ad intelligence.

    Returns (insights_dict, usage_dict).
    """
    client = _get_client()

    prompt = f"""You are a competitive intelligence analyst.

Based on the following competitor ad intelligence data, produce a structured insight report that maps exactly to the required JSON schema.

Competitor: {intelligence.get('competitor', 'Unknown')}
Total ads analyzed: {intelligence.get('total_ads_analyzed', 0)}
Distinct creative themes: {intelligence.get('distinct_creative_themes', 0)}

Overall format distribution:
{json.dumps(intelligence.get('overall_format_distribution', {}), indent=2, default=str)}

Overall paid-by distribution:
{json.dumps(intelligence.get('overall_paid_by', {}), indent=2, default=str)}

Themes found:
{json.dumps(intelligence.get('themes', []), indent=2, default=str)}

Noise summary:
{json.dumps(intelligence.get('noise_summary', {}), indent=2, default=str)}

Guidelines:
- ad_segmentation: Map themes into offers, personas, locations, industries, ABM targets, pain points, and company tiers. Frequency should be "High" (>50%), "Medium" (20-50%), or "Low" (<20%).
- message_mapping: Extract CTA strategy, headline patterns, tones & emotions from the themes. Primary/secondary value props and premium-tier messaging should each be at most 1 item.
- abm_signals: Rate intent_score 0-10 based on how aggressively the ads target named accounts. persona_density should be a one-sentence summary. Assess each landing page for friction and personalization.
"""

    response_schema = CompetitorInsight.model_json_schema()

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.7,
            response_mime_type="application/json",
            response_schema=response_schema,
        ),
    )

    insights = _parse_structured_response(response.text)

    usage = None
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        usage = {
            "input": response.usage_metadata.prompt_token_count,
            "output": response.usage_metadata.candidates_token_count,
            "total": response.usage_metadata.total_token_count,
        }

    return insights, usage


# ── Google/Facebook: structured output (Zod equivalent) ──

def _build_structured_prompt(ads_data: list[dict], platform: str) -> str:
    """Build the prompt for Gemini structured insight generation."""
    ads_summary = []

    for ad in ads_data[:500]:
        entry = {
            "headline": ad.get("headline", ""),
            "body": (ad.get("body", "") or "")[:300],
            "cta": ad.get("cta", ad.get("ctas", "")),
            "url": ad.get("url", ad.get("clickUrl", "")),
            "format": ad.get("format", ""),
        }

        # Facebook-specific enrichment
        if platform == "facebook":
            entry["caption"] = ad.get("caption", "")
            entry["cta_type"] = ad.get("cta_type", "")
            entry["link_description"] = ad.get("link_description", "")
            entry["page_category"] = ad.get("page_category", "")
            entry["spend_range"] = ad.get("spend_range", "")
            entry["impressions_range"] = ad.get("impressions_range", "")
            entry["gender_audience"] = ad.get("gender_audience", "")
            entry["age_range"] = ad.get("age_range", "")
            entry["countries"] = ad.get("countries", "")
            entry["date_range"] = ad.get("date_range", "")
            entry["is_active"] = ad.get("is_active", False)
        else:
            entry["geo"] = ad.get("geo", ad.get("impressionsPerCountry", ""))

        ads_summary.append(entry)

    prompt = f"""
{INSIGHT_SYSTEM_PROMPT}

Platform: {platform}
Total ads analyzed: {len(ads_data)}
"""

    if platform == "facebook":
        prompt += """
Facebook-specific guidance:
- Use spend_range and impressions_range to assess ad investment levels
- Use gender_audience, age_range, and countries for persona and location analysis
- Use page_category to understand the advertiser's positioning
- Use is_active and date_range to identify current vs historical campaigns
- cta_type reveals conversion strategy (e.g., SHOP_NOW vs LEARN_MORE vs SIGN_UP)
"""

    prompt += f"""
Ads data:
{json.dumps(ads_summary, indent=2, default=str)}
"""
    return prompt


def generate_structured_insights(
    ads_data: list[dict], platform: str
) -> tuple[dict, dict | None]:
    """
    Send raw ad data to Gemini with structured JSON output.
    Mirrors the TypeScript generateCompetitorInsights().
    Returns (insights_dict, usage_dict).
    """
    client = _get_client()
    prompt = _build_structured_prompt(ads_data, platform)

    # Build response schema from Pydantic model
    response_schema = CompetitorInsight.model_json_schema()

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.7,
            response_mime_type="application/json",
            response_schema=response_schema,
        ),
    )

    insights = _parse_structured_response(response.text)

    usage = None
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        usage = {
            "input": response.usage_metadata.prompt_token_count,
            "output": response.usage_metadata.candidates_token_count,
            "total": response.usage_metadata.total_token_count,
        }

    return insights, usage


def _parse_structured_response(text: str) -> dict:
    """Parse and validate Gemini's structured JSON response."""
    sanitized = text.strip()
    sanitized = sanitized.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    parsed = json.loads(sanitized)
    validated = CompetitorInsight.model_validate(parsed)
    return validated.model_dump()
