import logging

from fastapi import APIRouter, HTTPException

from app.core.profiling import profile_stage
from app.models.schemas import (
    CompetitorDiscoveryRequest,
    CompetitorDiscoveryResponse,
    CompetitorDiscoveryResult,
    CompetitorInsightMeta,
)
from app.services.embeddings import generate_embeddings
from app.services.database import discover_competitors_by_query, get_competitor_insight_meta

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/", response_model=CompetitorDiscoveryResponse)
def discover_competitors(request: CompetitorDiscoveryRequest):
    """Find competitors running ads that semantically match the user's query.

    Scans all ads on the chosen platform and returns advertisers whose ads
    are above the cosine-similarity threshold, ranked by best match.
    """
    logger.info(
        "Discovery: query='%s' platform=%s limit=%d",
        request.query,
        request.platform,
        request.limit,
    )

    with profile_stage("discovery.embed", {"platform": request.platform}):
        query_embedding = generate_embeddings(
            [request.query],
            prompt="Represent this sentence for searching relevant passages: ",
        )

    with profile_stage("discovery.db", {"platform": request.platform, "limit": request.limit}):
        raw_results = discover_competitors_by_query(
            query_embedding=query_embedding,
            platform=request.platform,
            limit=request.limit,
        )

    competitors = [CompetitorDiscoveryResult(**r) for r in raw_results]

    return CompetitorDiscoveryResponse(
        query=request.query,
        platform=request.platform,
        total_competitors_matched=len(competitors),
        competitors=competitors,
    )


@router.get("/{advertiser_name}", response_model=CompetitorInsightMeta)
def get_competitor_insight(advertiser_name: str, platform: str = "linkedin"):
    """Return stored insight metadata for a specific advertiser, if any."""
    logger.info("Insight lookup: advertiser=%s platform=%s", advertiser_name, platform)

    meta = get_competitor_insight_meta(advertiser_name, platform)
    if meta is None:
        raise HTTPException(status_code=404, detail="Competitor insight not found")

    return CompetitorInsightMeta(**meta)
