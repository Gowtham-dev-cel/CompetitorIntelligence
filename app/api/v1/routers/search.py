import logging

from fastapi import APIRouter

from app.models.schemas import AdSearchResult, SearchRequest, SearchResponse
from app.services.clustering import generate_embeddings
from app.services.database import semantic_search_ads

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/", response_model=SearchResponse, response_model_exclude_none=True)
def search_ads(request: SearchRequest):
    """Semantic search over a specific competitor's ads using cosine similarity on embeddings.

    Paginated — returns `page_size` ads (default 5) sorted by relevance to the query.
    """
    logger.info(
        "Semantic search: query='%s' platform=%s advertiser=%s page=%d page_size=%d",
        request.query,
        request.platform,
        request.advertiser_name,
        request.page,
        request.page_size,
    )

    # Generate query embedding with BGE retrieval prefix for best search quality
    query_embedding = generate_embeddings(
        [request.query],
        prompt="Represent this sentence for searching relevant passages: ",
    )

    # Search
    raw_results, total = semantic_search_ads(
        query_embedding=query_embedding,
        platform=request.platform,
        advertiser_name=request.advertiser_name,
        page=request.page,
        page_size=request.page_size,
    )

    results = [AdSearchResult(**r) for r in raw_results]

    has_next = (request.page * request.page_size) < total
    has_prev = request.page > 1

    return SearchResponse(
        query=request.query,
        platform=request.platform,
        advertiser_name=request.advertiser_name,
        page=request.page,
        page_size=request.page_size,
        total_results=total,
        total_ads_searched=total,
        has_next=has_next,
        has_prev=has_prev,
        results=results,
    )
