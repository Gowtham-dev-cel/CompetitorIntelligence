"""Compare multiple competitors on the same platform."""

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, status

from app.models.schemas import (
    CompetitorComparisonRequest,
    CompetitorComparisonResponse,
    CompetitorInsight,
)
from app.services.comparison import build_comparison
from app.services.database import get_latest_insight

logger = logging.getLogger(__name__)

router = APIRouter()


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
    malformed = {}

    for name in unique_names:
        row = get_latest_insight(name, platform)
        if not row:
            missing.append(name)
            continue

        insights_data = row.get("insights")
        if not insights_data:
            invalid.append(name)
            continue

        try:
            CompetitorInsight.model_validate(insights_data)
        except Exception as exc:
            malformed[name] = str(exc)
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

    if malformed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": f"{len(malformed)} competitor(s) have an invalid insight schema.",
                "malformed_competitors": malformed,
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
