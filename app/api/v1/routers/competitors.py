import logging

from fastapi import APIRouter

from app.core.profiling import profile_stage
from app.models.schemas import (
    CompetitorDiscoveryRequest,
    CompetitorDiscoveryResponse,
    CompetitorDiscoveryResult,
)
from app.services.embeddings import generate_embeddings
from app.services.embeddings_store import discover_competitors_by_query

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
