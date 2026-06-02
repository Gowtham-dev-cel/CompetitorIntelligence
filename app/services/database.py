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


def _build_platform_data(row: dict, platform: str) -> dict:
    """Package platform-native intelligence for search results.

    Deliberately excludes massive raw JSON blobs (snapshot, variations,
    linkedin_targeting) to keep token count low when results are fed to an LLM.
    """
    data = {}
    if platform == "linkedin":
        data["paid_by"] = _trunc(row.get("paid_by") or row.get("paidBy"), 60)
        # targeting is a JSONB — only send lightweight scalar fields, not the whole object
        targeting = _safe_json(row.get("targeting"))
        if isinstance(targeting, dict):
            loc = targeting.get("location") or targeting.get("locations")
            if loc:
                data["targeting_location"] = str(loc)[:120]
    elif platform == "facebook":
        data["spend_lower"] = row.get("spend_lower")
        data["spend_upper"] = row.get("spend_upper")
        data["gender_audience"] = row.get("aaa_gender_audience")
        data["age_min"] = row.get("aaa_age_min")
        data["age_max"] = row.get("aaa_age_max")
        # snapshot is intentionally excluded — it is a massive creative metadata blob
    elif platform == "google":
        data["preview_url"] = row.get("preview_url")
        data["creative_regions"] = list(row.get("creative_regions")) if row.get("creative_regions") else []
        # variations is intentionally excluded — it is a massive JSON blob
    return data


def _strip_utm(url: str | None) -> str | None:
    """Remove UTM/query params from a URL to shorten it."""
    if not url:
        return None
    if "?" in url:
        return url.split("?")[0]
    return url


def _trunc(value, max_len: int) -> str | None:
    """Truncate text to max_len characters."""
    if not value:
        return None
    text = str(value)
    return text if len(text) <= max_len else text[:max_len]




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

    # Platform-specific SELECT: fetch every column needed for universal + platform_data fields.
    # Aliases are normalized to snake_case so downstream code is platform-agnostic.
    if platform == "linkedin":
        select_sql = f"""
            SELECT r."{ad_id_col}" AS ad_id, r."{id_col}" AS advertiser_name,
                   r.headline, r.body,
                   r."clickUrl" AS click_url, r.format,
                   r."imageUrl" AS image_url, r."videoUrl" AS video_url,
                   r.ctas AS cta, r.impressions,
                   r."paidBy" AS paid_by, r.targeting,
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
                   r.primary_image_url AS image_url, r.primary_video_url AS video_url,
                   r.primary_cta_text AS cta,
                   r.impressions_lower, r.impressions_upper,
                   r.start_date_formatted, r.end_date_formatted, r.is_active,
                   r.targeted_or_reached_countries,
                   r.spend_lower, r.spend_upper,
                   r.aaa_gender_audience, r.aaa_age_min, r.aaa_age_max,
                   r.snapshot,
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
                   r.primary_image_url AS image_url, r.primary_video_url AS video_url,
                   r.total_impressions_lower, r.total_impressions_upper,
                   r.first_shown, r.last_shown,
                   r.preview_url, r.creative_regions, r.variations,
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
                "platform": platform,
                "advertiser_name": row.get("advertiser_name"),
                "ad_id": ad_id if ad_id else None,
                "headline": _trunc(row.get("headline"), 120),
                "body": _trunc(row.get("body"), 250),
                "click_url": _strip_utm(row.get("click_url")),
                "format": row.get("format"),
                "image_url": row.get("image_url"),
                "video_url": row.get("video_url"),
                "cta": _extract_cta(row.get("cta")),
                "impressions": _format_impressions(row, platform),
                "start_date": _format_date(row.get("start_date_formatted") or row.get("first_shown")),
                "end_date": _format_date(row.get("end_date_formatted") or row.get("last_shown")),
                "is_active": row.get("is_active") if platform == "facebook" else None,
                "targeting_countries": _extract_targeting_countries(row, platform),
                "platform_data": _build_platform_data(row, platform),
            }
        )

    return results, total
