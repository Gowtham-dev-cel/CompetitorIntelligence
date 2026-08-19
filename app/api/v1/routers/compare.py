"""Compare multiple competitors on the same platform."""

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Path, Query, status

from app.models.schemas import (
    CompetitorComparisonRequest,
    CompetitorComparisonResponse,
)
from app.services.comparison import build_comparison
from app.services.database import fetch_advertisers_with_insights, get_latest_insight

logger = logging.getLogger(__name__)

router = APIRouter()

PlatformLiteral = Literal["linkedin", "google", "facebook"]


@router.post("/", response_model=CompetitorComparisonResponse)
def compare_competitors(request: CompetitorComparisonRequest):
    """Compare 2-5 competitors on the same platform using their latest insights.

    Returns shared themes, unique positioning, shared value props, and
    competitive gaps inferred from frequency labels in the insight data.
    """
    names = request.advertiser_names
    platform = request.platform

    if len(names) != len(set(names)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Duplicate advertiser names are not allowed.",
        )

    # Deduplicate while preserving order
    seen = set()
    unique_names = []
    for name in names:
        if name not in seen:
            seen.add(name)
            unique_names.append(name)

    if len(unique_names) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least 2 distinct advertiser names to compare.",
        )
    if len(unique_names) > 5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Comparison is limited to 5 competitors at a time.",
        )

    rows = []
    missing = []
    invalid = []

    for name in unique_names:
        row = get_latest_insight(name, platform)
        if not row:
            missing.append(name)
            continue
        if not row.get("insights"):
            invalid.append(name)
            continue
        rows.append(row)

    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": f"No completed insight found for {len(missing)} competitor(s).",
                "missing_competitors": missing,
            },
        )

    if invalid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": f"{len(invalid)} competitor(s) have an empty insight record.",
                "invalid_competitors": invalid,
            },
        )

    try:
        comparison = build_comparison(rows, platform)
    except Exception as exc:
        logger.exception("Failed to build comparison for platform=%s", platform)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to build comparison. Please try again later.",
        ) from exc

    return CompetitorComparisonResponse(**comparison)


@router.get("/{advertiser_name}", response_model=CompetitorComparisonResponse)
def compare_against_others(
    advertiser_name: str = Path(..., min_length=1, max_length=255),
    platform: PlatformLiteral = Query(default="linkedin"),
):
    """Compare one advertiser against all other competitors on the same platform.

    Fetches the latest completed insights for the advertiser plus every other
    advertiser with insights on the chosen platform, then runs the comparison.
    """
    primary = get_latest_insight(advertiser_name, platform)
    if not primary:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No completed insight found for {advertiser_name} on {platform}",
        )
    if not primary.get("insights"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Insight record for {advertiser_name}/{platform} is empty",
        )

    all_names = fetch_advertisers_with_insights(platform)
    other_names = [n for n in all_names if n != advertiser_name]

    if len(other_names) < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"No other competitors with insights found on {platform}",
        )

    rows = [primary]
    missing = []
    invalid = []

    for name in other_names:
        row = get_latest_insight(name, platform)
        if not row:
            missing.append(name)
            continue
        if not row.get("insights"):
            invalid.append(name)
            continue
        rows.append(row)

    if len(rows) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not load enough competitor insights to build a comparison.",
        )

    try:
        comparison = build_comparison(rows, platform)
    except Exception as exc:
        logger.exception("Failed to build comparison for platform=%s", platform)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to build comparison. Please try again later.",
        ) from exc

    return CompetitorComparisonResponse(**comparison)
