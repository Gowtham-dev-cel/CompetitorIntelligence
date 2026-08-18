import json
import logging

from app.core.config import settings
from app.core.database import get_connection

logger = logging.getLogger(__name__)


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
