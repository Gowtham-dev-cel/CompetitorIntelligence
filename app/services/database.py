import json
import logging
import os

import numpy as np
from psycopg2.extras import RealDictCursor
from app.core.config import settings
from app.core.database import get_connection

logger = logging.getLogger(__name__)

# Minimum cosine similarity for an ad to be considered a "result"
SIMILARITY_THRESHOLD = float(os.getenv("SEARCH_SIMILARITY_THRESHOLD", "0.5"))

# Raw ad content tables
PLATFORM_TABLES = {
    "linkedin": "linkedin_data.monthly",
    "google": "linkedin_data.google_ads",
    "facebook": "linkedin_data.facebook_ads",
}

# Competitor / advertiser identifier in raw tables
PLATFORM_ID_COLUMN = {
    "linkedin": "advertiserName",
    "google": "advertiser_name",
    "facebook": "page_name",
}

# Separate embedding tables (adid + advertisername + embedding vector)
EMBEDDING_TABLES = {
    "linkedin": "linkedin_data.linkedin_ad_embeddings",
    "google": "linkedin_data.google_ad_embeddings",
    "facebook": "linkedin_data.facebook_ad_embeddings",
}

# Primary key in raw tables that maps to embedding.adid
PLATFORM_AD_ID_COLUMN = {
    "linkedin": "adId",
    "google": "creative_id",
    "facebook": "ad_archive_id",
}


def fetch_competitor_ads(competitor_name: str, platform: str = "linkedin"):
    """Fetch ads with embeddings via JOIN with the platform embedding table."""
    raw_table = PLATFORM_TABLES.get(platform, PLATFORM_TABLES["linkedin"])
    embed_table = EMBEDDING_TABLES.get(platform, EMBEDDING_TABLES["linkedin"])
    id_col = PLATFORM_ID_COLUMN.get(platform, "advertiserName")
    ad_id_col = PLATFORM_AD_ID_COLUMN.get(platform, "adId")

    conn = get_connection()
    try:
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            f"""
            SELECT r."{ad_id_col}" AS ad_id, r."{id_col}" AS advertiser_name,
                   r."headline", r."body", r."clickUrl" AS click_url,
                   r."paidBy" AS paid_by, r."format", r."impressions",
                   e.embedding
            FROM {raw_table} r
            JOIN {embed_table} e ON r."{ad_id_col}" = e.adid
            WHERE r."{id_col}" = %s
            """,
            (competitor_name,),
        )
        return cursor.fetchall()
    finally:
        cursor.close()
        conn.close()


def fetch_facebook_ads(page_name: str) -> list[dict]:
    """Fetch Facebook ads with Meta-specific columns via JOIN with embedding table."""
    conn = get_connection()
    try:
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            """
            SELECT
                a.ad_archive_id, a.page_name, a.page_category,
                a.primary_body, a.primary_title, a.primary_caption,
                a.primary_cta_text, a.primary_cta_type,
                a.primary_link_url, a.primary_link_description,
                a.display_format,
                a.spend_lower, a.spend_upper,
                a.impressions_lower, a.impressions_upper,
                a.aaa_gender_audience, a.aaa_age_min, a.aaa_age_max,
                a.targeted_or_reached_countries,
                a.start_date_formatted, a.end_date_formatted, a.is_active,
                e.embedding
            FROM linkedin_data.facebook_ads a
            JOIN linkedin_data.facebook_ad_embeddings e
                ON a.ad_archive_id = e.adid
            WHERE a.page_name = %s
            """,
            (page_name,),
        )
        return cursor.fetchall()
    finally:
        cursor.close()
        conn.close()


def fetch_google_ads(advertiser_name: str) -> list[dict]:
    """Fetch Google ads via JOIN with the separate embedding table."""
    conn = get_connection()
    try:
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            """
            SELECT
                a.creative_id, a.advertiser_name,
                a.primary_headline, a.primary_description,
                a.primary_click_url, a.format,
                a.first_shown, a.last_shown,
                a.total_impressions_lower, a.total_impressions_upper,
                a.creative_regions,
                e.embedding
            FROM linkedin_data.google_ads a
            JOIN linkedin_data.google_ad_embeddings e
                ON a.creative_id = e.adid
            WHERE a.advertiser_name = %s
            """,
            (advertiser_name,),
        )
        return cursor.fetchall()
    finally:
        cursor.close()
        conn.close()


def get_ads_count(competitor_name: str, platform: str) -> int:
    """Count ads that actually have embeddings (JOIN with embedding table)."""
    raw_table = PLATFORM_TABLES.get(platform, PLATFORM_TABLES["linkedin"])
    embed_table = EMBEDDING_TABLES.get(platform, EMBEDDING_TABLES["linkedin"])
    id_col = PLATFORM_ID_COLUMN.get(platform, "advertiserName")
    ad_id_col = PLATFORM_AD_ID_COLUMN.get(platform, "adId")

    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            f"""
            SELECT COUNT(*)
            FROM {raw_table} r
            JOIN {embed_table} e ON r."{ad_id_col}" = e.adid
            WHERE r."{id_col}" = %s
            """,
            (competitor_name,),
        )
        return cursor.fetchone()[0]
    finally:
        cursor.close()
        conn.close()


def fetch_all_competitors(platform: str = "linkedin"):
    """Return distinct advertiser names that have at least one embedding."""
    embed_table = EMBEDDING_TABLES.get(platform, EMBEDDING_TABLES["linkedin"])
    conn = get_connection()
    try:
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            f"""
            SELECT DISTINCT advertisername
            FROM {embed_table}
            """
        )
        return [row["advertisername"] for row in cursor.fetchall()]
    finally:
        cursor.close()
        conn.close()


def save_competitor_insights(
    advertiser_name: str,
    platform: str,
    ad_count: int,
    insights: dict,
    status: str = "completed",
    model: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
):
    effective_model = model or settings.gemini_model

    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO competitor_insights (
                advertiser_name, platform, ad_count, insights, status,
                ai_model, input_tokens, output_tokens, total_tokens,
                created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
            ON CONFLICT (advertiser_name, platform)
            DO UPDATE SET
                ad_count = EXCLUDED.ad_count,
                insights = EXCLUDED.insights,
                status = EXCLUDED.status,
                ai_model = EXCLUDED.ai_model,
                input_tokens = EXCLUDED.input_tokens,
                output_tokens = EXCLUDED.output_tokens,
                total_tokens = EXCLUDED.total_tokens,
                created_at = NOW()
            RETURNING id
            """,
            (
                advertiser_name,
                platform,
                ad_count,
                json.dumps(insights, default=str),
                status,
                effective_model,
                input_tokens,
                output_tokens,
                total_tokens,
            ),
        )
        result = cursor.fetchone()
        conn.commit()
        logger.info(
            "Saved insights for %s/%s (id=%s)", advertiser_name, platform, result[0]
        )
        return result[0]
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def update_insight_status(advertiser_name: str, platform: str, status: str):
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE competitor_insights
            SET status = %s
            WHERE advertiser_name = %s AND platform = %s
            """,
            (status, advertiser_name, platform),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def get_saved_insight_meta(advertiser_name: str, platform: str) -> tuple[int, str] | None:
    """Return (ad_count, status) from the last saved insight, or None if none exists."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT ad_count, status
            FROM competitor_insights
            WHERE advertiser_name = %s AND platform = %s
            """,
            (advertiser_name, platform),
        )
        row = cursor.fetchone()
        return (row[0], row[1]) if row else None
    finally:
        cursor.close()
        conn.close()


def get_competitor_insight_meta(advertiser_name: str, platform: str) -> dict | None:
    """Return full metadata for a saved insight, or None if none exists."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT
                advertiser_name,
                platform,
                ad_count,
                status,
                ai_model,
                input_tokens,
                output_tokens,
                total_tokens,
                created_at
            FROM competitor_insights
            WHERE advertiser_name = %s AND platform = %s
            """,
            (advertiser_name, platform),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return {
            "advertiser_name": row[0],
            "platform": row[1],
            "ad_count": row[2],
            "status": row[3],
            "ai_model": row[4],
            "input_tokens": row[5],
            "output_tokens": row[6],
            "total_tokens": row[7],
            "created_at": row[8].isoformat() if row[8] else None,
        }
    finally:
        cursor.close()
        conn.close()


def _safe_json(value):
    """Return a dict from a JSONB/JSON value, or None."""
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return None
    return None


def _format_date(value) -> str | None:
    """Normalize timestamps/dates to ISO date string."""
    if not value:
        return None
    if isinstance(value, str):
        return value
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    return str(value)


def _format_impressions(row: dict, platform: str) -> str | None:
    """Unify impression counts to a 'lower-upper' string."""
    if platform == "linkedin":
        return row.get("impressions")
    lower_key = {"facebook": "impressions_lower", "google": "total_impressions_lower"}.get(platform)
    upper_key = {"facebook": "impressions_upper", "google": "total_impressions_upper"}.get(platform)
    lower = row.get(lower_key)
    upper = row.get(upper_key)
    if lower is not None and upper is not None:
        return f"{lower:,}-{upper:,}"
    return None


def _extract_targeting_countries(row: dict, platform: str) -> list[str]:
    """Extract country/region lists from platform-specific columns."""
    if platform == "linkedin":
        targeting = _safe_json(row.get("targeting"))
        if isinstance(targeting, dict):
            # "locations" or "countries" might be a list
            locations = targeting.get("locations") or targeting.get("countries")
            if isinstance(locations, list):
                return locations
            # Fallback: LinkedIn sometimes stores location as a comma-separated string
            location_str = targeting.get("location")
            if isinstance(location_str, str):
                # Split by comma, but some entries have "and" or long descriptions
                parts = [p.strip() for p in location_str.split(",")]
                return parts
        return []
    elif platform == "facebook":
        countries = row.get("targeted_or_reached_countries")
        if isinstance(countries, (list, tuple)):
            return list(countries)
        return []
    elif platform == "google":
        regions = row.get("creative_regions")
        if isinstance(regions, (list, tuple)):
            return list(regions)
        return []
    return []


def _extract_cta(cta_value) -> str | None:
    """Parse a JSON-array CTA string like '\"[\\"Learn more\\"]\"' into plain text."""
    if cta_value is None:
        return None
    if isinstance(cta_value, str):
        cta_value = cta_value.strip()
        if cta_value.startswith("[") and cta_value.endswith("]"):
            try:
                parsed = json.loads(cta_value)
                if isinstance(parsed, list) and parsed:
                    return str(parsed[0])
            except (json.JSONDecodeError, ValueError):
                pass
        return cta_value if cta_value else None
    return str(cta_value) if cta_value else None


def semantic_search_ads(
    query_embedding: np.ndarray,
    platform: str,
    advertiser_name: str,
    page: int = 1,
    page_size: int = 5,
) -> tuple[list[dict], int, int]:
    """Vector search using pgvector <=> operator with cosine similarity.

    Returns (results_list, total_ads_searched, total_results_above_threshold).
    """
    raw_table = PLATFORM_TABLES.get(platform, PLATFORM_TABLES["linkedin"])
    embed_table = EMBEDDING_TABLES.get(platform, EMBEDDING_TABLES["linkedin"])
    id_col = PLATFORM_ID_COLUMN.get(platform, "advertiserName")
    ad_id_col = PLATFORM_AD_ID_COLUMN.get(platform, "adId")

    vector_str = "[" + ",".join(str(float(x)) for x in query_embedding[0]) + "]"

    conn = get_connection()
    try:
        cursor = conn.cursor(cursor_factory=RealDictCursor)

        # Combined counts: total ads + threshold-filtered results in one scan
        cursor.execute(
            f"""
            SELECT
                COUNT(*) AS total_ads_searched,
                COUNT(*) FILTER (
                    WHERE 1 - (e.embedding <=> %s::vector) > %s
                ) AS total_results
            FROM {raw_table} r
            JOIN {embed_table} e ON r."{ad_id_col}" = e.adid
            WHERE r."{id_col}" = %s
            """,
            (vector_str, SIMILARITY_THRESHOLD, advertiser_name),
        )
        counts = cursor.fetchone()
        total_ads_searched = counts["total_ads_searched"]
        total_results = counts["total_results"]

        if total_ads_searched == 0:
            return [], 0, 0

        if total_results == 0:
            return [], total_ads_searched, 0

        offset = (page - 1) * page_size

        if platform == "linkedin":
            cursor.execute(
                f"""
                SELECT
                    r."{ad_id_col}" AS ad_id,
                    r."{id_col}" AS advertiser_name,
                    r.headline,
                    r.body,
                    r."clickUrl" AS click_url,
                    r.format,
                    r."imageUrl" AS image_url,
                    r."videoUrl" AS video_url,
                    r.ctas AS cta,
                    r.impressions,
                    r."paidBy" AS paid_by,
                    r.targeting,
                    1 - (e.embedding <=> %s::vector) AS similarity_score
                FROM {raw_table} r
                JOIN {embed_table} e ON r."{ad_id_col}" = e.adid
                WHERE r."{id_col}" = %s
                  AND 1 - (e.embedding <=> %s::vector) > %s
                ORDER BY e.embedding <=> %s::vector
                LIMIT %s OFFSET %s
                """,
                (vector_str, advertiser_name, vector_str, SIMILARITY_THRESHOLD, vector_str, page_size, offset),
            )
        elif platform == "facebook":
            cursor.execute(
                """
                SELECT
                    r.ad_archive_id AS ad_id,
                    r.page_name AS advertiser_name,
                    r.primary_title AS headline,
                    r.primary_body AS body,
                    r.primary_link_url AS click_url,
                    r.display_format AS format,
                    r.primary_image_url AS image_url,
                    r.primary_video_url AS video_url,
                    r.primary_cta_text AS cta,
                    r.impressions_lower,
                    r.impressions_upper,
                    r.start_date_formatted,
                    r.end_date_formatted,
                    r.is_active,
                    r.targeted_or_reached_countries,
                    r.spend_lower,
                    r.spend_upper,
                    r.aaa_gender_audience,
                    r.aaa_age_min,
                    r.aaa_age_max,
                    r.snapshot,
                    1 - (e.embedding <=> %s::vector) AS similarity_score
                FROM linkedin_data.facebook_ads r
                JOIN linkedin_data.facebook_ad_embeddings e ON r.ad_archive_id = e.adid
                WHERE r.page_name = %s
                  AND 1 - (e.embedding <=> %s::vector) > %s
                ORDER BY e.embedding <=> %s::vector
                LIMIT %s OFFSET %s
                """,
                (vector_str, advertiser_name, vector_str, SIMILARITY_THRESHOLD, vector_str, page_size, offset),
            )
        else:  # google
            cursor.execute(
                """
                SELECT
                    r.creative_id AS ad_id,
                    r.advertiser_name,
                    r.primary_headline AS headline,
                    r.primary_description AS body,
                    r.primary_click_url AS click_url,
                    r.format,
                    r.primary_image_url AS image_url,
                    r.primary_video_url AS video_url,
                    r.total_impressions_lower,
                    r.total_impressions_upper,
                    r.first_shown,
                    r.last_shown,
                    r.preview_url,
                    r.creative_regions,
                    r.variations,
                    1 - (e.embedding <=> %s::vector) AS similarity_score
                FROM linkedin_data.google_ads r
                JOIN linkedin_data.google_ad_embeddings e ON r.creative_id = e.adid
                WHERE r.advertiser_name = %s
                  AND 1 - (e.embedding <=> %s::vector) > %s
                ORDER BY e.embedding <=> %s::vector
                LIMIT %s OFFSET %s
                """,
                (vector_str, advertiser_name, vector_str, SIMILARITY_THRESHOLD, vector_str, page_size, offset),
            )

        rows = cursor.fetchall()
    finally:
        cursor.close()
        conn.close()

    results = []
    for row in rows:
        score = row.get("similarity_score")
        if score is not None:
            score = round(float(score), 4)

        results.append({
            "similarity_score": score,
            "platform": platform,
            "advertiser_name": row.get("advertiser_name"),
            "ad_id": row.get("ad_id") or None,
            "headline": row.get("headline"),
            "body": row.get("body"),
            "click_url": row.get("click_url"),
            "format": row.get("format"),
            "image_url": row.get("image_url"),
            "video_url": row.get("video_url"),
            "cta": row.get("cta"),
            "impressions": _format_impressions(row, platform),
            "start_date": row.get("start_date_formatted") or row.get("first_shown"),
            "end_date": row.get("end_date_formatted") or row.get("last_shown"),
            "is_active": row.get("is_active") if platform == "facebook" else None,
            "targeting_countries": _extract_targeting_countries(row, platform),
            "platform_data": {},
        })

    return results, total_ads_searched, total_results


def discover_competitors_by_query(
    query_embedding: np.ndarray,
    platform: str,
    limit: int = 20,
) -> list[dict]:
    """Find competitors whose ads are semantically similar to the query.

    Uses pgvector's HNSW index for fast approximate nearest-neighbour
    search. The top candidate set is fetched with ORDER BY ... LIMIT
    so the HNSW index is used, then filtered by the similarity threshold.

    Queries the embedding table directly (advertisername is already stored
    there) — no JOIN to the raw ad table is needed.
    """
    embed_table = EMBEDDING_TABLES.get(platform, EMBEDDING_TABLES["linkedin"])

    # Multiplier: scan N× the requested competitor count to get diversity
    # after grouping. Prevents one heavy advertiser from dominating.
    CANDIDATE_MULTIPLIER = 50
    candidate_limit = max(limit * CANDIDATE_MULTIPLIER, 500)

    vector_str = "[" + ",".join(str(float(x)) for x in query_embedding[0]) + "]"

    conn = get_connection()
    try:
        cursor = conn.cursor(cursor_factory=RealDictCursor)

        cursor.execute(
            f"""
            WITH nearest_candidates AS (
                SELECT
                    e.advertisername AS advertiser_name,
                    1 - (e.embedding <=> %s::vector) AS similarity_score
                FROM {embed_table} e
                ORDER BY e.embedding <=> %s::vector
                LIMIT %s
            ),
            matched_ads AS (
                SELECT *
                FROM nearest_candidates
                WHERE similarity_score > %s
            )
            SELECT
                advertiser_name AS name,
                MAX(similarity_score) AS best_similarity_score,
                COUNT(*) AS matched_ads_count
            FROM matched_ads
            GROUP BY advertiser_name
            ORDER BY best_similarity_score DESC
            LIMIT %s
            """,
            (vector_str, vector_str, candidate_limit, SIMILARITY_THRESHOLD, limit),
        )
        rows = cursor.fetchall()
    finally:
        cursor.close()
        conn.close()

    return [
        {
            "name": row["name"],
            "best_similarity_score": round(float(row["best_similarity_score"]), 4),
            "matched_ads_count": int(row["matched_ads_count"]),
        }
        for row in rows
    ]
