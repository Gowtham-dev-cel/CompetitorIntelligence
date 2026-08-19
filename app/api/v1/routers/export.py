"""Export competitor insights as downloadable reports."""

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from app.models.schemas import CompetitorInsight
from app.services.database import get_latest_insight
from app.services.pdf_export import build_competitor_pdf

logger = logging.getLogger(__name__)

router = APIRouter()

PlatformLiteral = Literal["linkedin", "google", "facebook"]


@router.get("/pdf/{advertiser_name}")
def export_pdf(
    advertiser_name: str,
    platform: PlatformLiteral = Query(default="linkedin"),
):
    """Return a PDF report for the latest completed competitor insights."""
    row = get_latest_insight(advertiser_name, platform)
    if not row:
        logger.warning("No insight found for %s/%s", advertiser_name, platform)
        raise HTTPException(
            status_code=404,
            detail=f"No completed insight found for {advertiser_name} on {platform}",
        )

    insights_data = row.get("insights")
    if not insights_data:
        raise HTTPException(
            status_code=404,
            detail=f"Insight record exists but contains no data for {advertiser_name}/{platform}",
        )

    try:
        insights = CompetitorInsight.model_validate(insights_data)
    except Exception as exc:
        logger.exception("Invalid insight schema for %s/%s", advertiser_name, platform)
        raise HTTPException(
            status_code=500,
            detail=f"Stored insight does not match expected schema: {exc}",
        ) from exc

    pdf_bytes = build_competitor_pdf(
        advertiser_name=advertiser_name,
        platform=platform,
        ad_count=row.get("ad_count") or 0,
        ai_model=row.get("ai_model"),
        created_at=row.get("created_at"),
        insights=insights,
    )

    safe_name = "".join(c if c.isalnum() or c in (" ", "-", "_") else "_" for c in advertiser_name)
    filename = f"{safe_name}_{platform}_insights.pdf".replace(" ", "_")

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
