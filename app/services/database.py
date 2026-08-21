import json
import logging

import numpy as np
from psycopg2.extras import RealDictCursor
from sklearn.preprocessing import normalize

from app.core.config import settings
from app.core.database import get_connection
from app.services.clustering import parse_embedding

logger = logging.getLogger(__name__)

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


def get_latest_insight(advertiser_name: str, platform: str) -> dict | None:
    """Return the latest completed insight row for a competitor/platform, or None."""
    conn = get_connection()
    try:
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            """
            SELECT id, advertiser_name, platform, ad_count, insights,
                   ai_model, input_tokens, output_tokens, total_tokens,
                   created_at
            FROM competitor_insights
            WHERE advertiser_name = %s AND platform = %s AND status = 'completed'
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (advertiser_name, platform),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return dict(row)
    finally:
        cursor.close()
        conn.close()


def fetch_advertisers_with_insights(platform: str) -> list[str]:
    """Return distinct advertiser names that have a completed insight on a platform."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT DISTINCT advertiser_name
            FROM competitor_insights
            WHERE platform = %s AND status = 'completed'
            ORDER BY advertiser_name
            """,
            (platform,),
        )
        return [row[0] for row in cursor.fetchall()]
    finally:
        cursor.close()
        conn.close()


def semantic_search_ads(
    query_embedding: np.ndarray,
    platform: str,
    advertiser_name: str,
    page: int = 1,
    page_size: int = 5,
) -> tuple[list[dict], int]:
    """Fetch ads for an advertiser and return an offset-paginated slice ranked by cosine similarity.

    Returns (results_list, total_ads_searched).
    """
    raw_table = PLATFORM_TABLES.get(platform, PLATFORM_TABLES["linkedin"])
    embed_table = EMBEDDING_TABLES.get(platform, EMBEDDING_TABLES["linkedin"])
    id_col = PLATFORM_ID_COLUMN.get(platform, "advertiserName")
    ad_id_col = PLATFORM_AD_ID_COLUMN.get(platform, "adId")

    # Platform-specific SELECT aliases so we always get normalized columns back
    if platform == "linkedin":
        select_sql = f"""
            SELECT r."{ad_id_col}" AS ad_id, r."{id_col}" AS advertiser_name,
                   r."headline", r."body",
                   r."clickUrl" AS click_url, r."format",
                   e.embedding
            FROM {raw_table} r
            JOIN {embed_table} e ON r."{ad_id_col}" = e.adid
            WHERE r."{id_col}" = %s
        """
    elif platform == "facebook":
        select_sql = f"""
            SELECT r.ad_archive_id AS ad_id, r.page_name AS advertiser_name,
                   r.primary_title AS headline, r.primary_body AS body,
                   r.primary_link_url AS click_url, r.display_format AS format,
                   e.embedding
            FROM {raw_table} r
            JOIN {embed_table} e ON r.ad_archive_id = e.adid
            WHERE r.page_name = %s
        """
    else:  # google
        select_sql = f"""
            SELECT r.creative_id AS ad_id, r.advertiser_name,
                   r.primary_headline AS headline, r.primary_description AS body,
                   r.primary_click_url AS click_url, r.format,
                   e.embedding
            FROM {raw_table} r
            JOIN {embed_table} e ON r.creative_id = e.adid
            WHERE r.advertiser_name = %s
        """

    conn = get_connection()
    try:
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(select_sql, (advertiser_name,))
        rows = cursor.fetchall()
    finally:
        cursor.close()
        conn.close()

    total = len(rows)
    if total == 0:
        return [], 0

    # Parse embeddings and compute cosine similarity for ALL rows
    embeddings = np.array([parse_embedding(r["embedding"]) for r in rows], dtype=np.float32)
    embeddings_norm = normalize(embeddings, norm="l2")
    query_norm = normalize(query_embedding.reshape(1, -1), norm="l2")
    similarities = np.dot(embeddings_norm, query_norm.T).ravel()

    # Build sortable tuples: (similarity_score DESC, ad_id DESC, row_index)
    scored = []
    for i, row in enumerate(rows):
        scored.append(
            (
                float(similarities[i]),
                str(row["ad_id"]) if row.get("ad_id") is not None else "",
                i,
            )
        )

    # Sort by score desc, then ad_id desc (stable tie-breaker)
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

    # Offset-based slice
    offset = (page - 1) * page_size
    window = scored[offset : offset + page_size]

    results = []
    for score, ad_id, idx in window:
        row = rows[idx]
        results.append(
            {
                "similarity_score": round(score, 4),
                "advertiser_name": row.get("advertiser_name"),
                "headline": row.get("headline"),
                "body": row.get("body"),
                "click_url": row.get("click_url"),
                "format": row.get("format"),
                "platform": platform,
                "ad_id": ad_id if ad_id else None,
            }
        )

    return results, total
