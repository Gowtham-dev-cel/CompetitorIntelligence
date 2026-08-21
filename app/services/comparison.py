"""Aggregate and diff competitor insights for the comparison endpoint."""

from datetime import datetime, timezone
from typing import Any

from app.models.schemas import CompetitorInsight


def _format_timestamp(value) -> str | None:
    """Format a datetime value as an ISO-like UTC string."""
    if not value:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(value)


def _extract_values(items: list[dict[str, Any]]) -> set[str]:
    """Extract the set of `value` strings from FrequencyValue/SingleValue lists."""
    return {str(item["value"]) for item in items if item.get("value")}


def _extract_with_frequency(items: list[dict[str, Any]]) -> dict[str, str]:
    """Return a dict of value -> frequency for a list of FrequencyValue items."""
    return {
        str(item["value"]): str(item.get("frequency", ""))
        for item in items
        if item.get("value")
    }


def _score_frequency(freq: str) -> int:
    """Convert frequency label to a numeric rank for comparison."""
    return {"High": 3, "Medium": 2, "Low": 1}.get(freq, 0)


def _competitor_value_sets(insight: CompetitorInsight) -> dict[str, set[str]]:
    """Return sets of comparable values across all insight dimensions."""
    data = insight.model_dump()
    seg = data.get("ad_segmentation", {})
    msg = data.get("message_mapping", {})
    abm = data.get("abm_signals", {})

    return {
        "offers": _extract_values(seg.get("offers", [])),
        "personas": _extract_values(seg.get("personas", [])),
        "locations": _extract_values(seg.get("locations", [])),
        "industries": _extract_values(seg.get("industries", [])),
        "abm_targets": _extract_values(seg.get("abm_targets", [])),
        "pain_points": _extract_values(seg.get("pain_points_and_key_messages", [])),
        "company_tiers": _extract_values(seg.get("company_tiers", [])),
        "cta_strategy": _extract_values(msg.get("cta_strategy", [])),
        "headline_patterns": _extract_values(msg.get("headline_patterns", [])),
        "primary_value_props": _extract_values(msg.get("primary_value_props", [])),
        "secondary_value_props": _extract_values(msg.get("secondary_value_props", [])),
        "premium_tier_messaging": _extract_values(msg.get("premium_tier_messaging", [])),
        "patterns": _extract_values(abm.get("patterns", [])),
        "offer_structures": _extract_values(abm.get("offer_structures", [])),
        "target_industries": _extract_values(abm.get("target_industries", [])),
        "account_tiers": _extract_values(abm.get("account_tiers", [])),
    }


def build_comparison(
    rows: list[dict],
    platform: str,
) -> dict[str, Any]:
    """Build a comparison response from competitor_insight rows.

    Args:
        rows: List of dicts from `get_latest_insight()` calls.
        platform: Platform being compared.

    Returns:
        Dict matching `CompetitorComparisonResponse` shape.
    """
    # Build per-competitor summaries
    competitors = []
    name_to_insight: dict[str, CompetitorInsight] = {}
    name_to_values: dict[str, dict[str, set[str]]] = {}
    name_to_freqs: dict[str, dict[str, dict[str, str]]] = {}

    for row in rows:
        name = row["advertiser_name"]
        insights_data = row.get("insights")
        insight = CompetitorInsight.model_validate(insights_data)
        name_to_insight[name] = insight
        name_to_values[name] = _competitor_value_sets(insight)

        data = insight.model_dump()
        seg = data.get("ad_segmentation", {})
        msg = data.get("message_mapping", {})
        abm = data.get("abm_signals", {})
        name_to_freqs[name] = {
            "offers": _extract_with_frequency(seg.get("offers", [])),
            "personas": _extract_with_frequency(seg.get("personas", [])),
            "industries": _extract_with_frequency(seg.get("industries", [])),
            "target_industries": _extract_with_frequency(abm.get("target_industries", [])),
            "offer_structures": _extract_with_frequency(abm.get("offer_structures", [])),
            "account_tiers": _extract_with_frequency(abm.get("account_tiers", [])),
        }

        competitors.append({
            "advertiser_name": name,
            "ad_count": row.get("ad_count") or 0,
            "ai_model": row.get("ai_model"),
            "generated_at": _format_timestamp(row.get("created_at")),
            "insights": insight,
        })

    names = list(name_to_values.keys())
    all_value_sets = list(name_to_values.values())

    # Shared value props: intersection of primary + secondary value props
    shared_primary = set.intersection(*[vs["primary_value_props"] for vs in all_value_sets]) if all_value_sets else set()
    shared_secondary = set.intersection(*[vs["secondary_value_props"] for vs in all_value_sets]) if all_value_sets else set()
    shared_value_props = sorted(shared_primary | shared_secondary)

    # Common themes: intersection across a combined set of theme dimensions
    combined_sets = []
    for vs in all_value_sets:
        combined = set()
        for dim in [
            "offers", "personas", "locations", "industries", "abm_targets",
            "pain_points", "company_tiers", "cta_strategy", "headline_patterns",
            "patterns", "offer_structures", "target_industries", "account_tiers",
        ]:
            combined |= vs.get(dim, set())
        combined_sets.append(combined)

    common_themes = sorted(set.intersection(*combined_sets)) if combined_sets else []

    # Unique themes: values that appear for exactly one competitor
    value_counts: dict[str, int] = {}
    value_owners: dict[str, str] = {}
    for name, vs in name_to_values.items():
        for dim in [
            "offers", "personas", "locations", "industries", "abm_targets",
            "pain_points", "company_tiers", "cta_strategy", "headline_patterns",
            "patterns", "offer_structures", "target_industries", "account_tiers",
        ]:
            for value in vs.get(dim, set()):
                value_counts[value] = value_counts.get(value, 0) + 1
                value_owners[value] = name

    unique_themes: dict[str, list[str]] = {name: [] for name in names}
    for value, count in value_counts.items():
        if count == 1:
            unique_themes[value_owners[value]].append(value)
    for name in unique_themes:
        unique_themes[name] = sorted(unique_themes[name])

    # Competitive gaps: frequency differences for shared dimensions
    competitive_gaps = []
    gap_dimensions = [
        ("offers", "offers"),
        ("personas", "personas"),
        ("industries", "industries"),
        ("target_industries", "target industries"),
        ("offer_structures", "offer structures"),
        ("account_tiers", "account tiers"),
    ]

    for dim_key, dim_label in gap_dimensions:
        # Collect all values mentioned for this dimension across competitors
        all_values = set()
        for freqs in name_to_freqs.values():
            all_values |= set(freqs.get(dim_key, {}).keys())

        for value in all_values:
            scores = []
            for name in names:
                freq = name_to_freqs[name].get(dim_key, {}).get(value, "")
                scores.append((name, _score_frequency(freq), freq))

            # Filter out competitors that did not mention this value
            present_scores = [s for s in scores if s[1] > 0]
            if len(present_scores) >= 2:
                present_scores.sort(key=lambda x: x[1], reverse=True)
                leader_name, leader_score, _ = present_scores[0]
                laggard_name, laggard_score, laggard_freq = present_scores[-1]
                if leader_score > laggard_score:
                    competitive_gaps.append({
                        "dimension": dim_label,
                        "leader": leader_name,
                        "laggard": laggard_name,
                        "note": (
                            f"{leader_name} emphasizes '{value}' more strongly "
                            f"({laggard_name} scores it {laggard_freq or 'absent'})."
                        ),
                    })

    return {
        "platform": platform,
        "competitors_count": len(competitors),
        "competitors": competitors,
        "common_themes": common_themes,
        "unique_themes": unique_themes,
        "shared_value_props": shared_value_props,
        "competitive_gaps": competitive_gaps,
    }
