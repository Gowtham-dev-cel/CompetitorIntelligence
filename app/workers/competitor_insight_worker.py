import logging
import time

import numpy as np

from app.core.logging import configure_logging
from app.core.database import get_connection

configure_logging()
from app.core.profiling import log_job_summary, profile_stage
from app.services.embeddings import parse_embedding
from app.services.clustering import (
    cluster_embeddings,
    build_intelligence,
)
from app.services.database import (
    fetch_facebook_ads,
    fetch_google_ads,
    get_ads_count,
    get_saved_insight_meta,
    save_competitor_insights,
    update_insight_status,
)
from app.services.gemini import generate_competitor_insights

logger = logging.getLogger("competitor_worker")


def _enrich_intelligence(intelligence: dict, competitor_name: str):
    """One Gemini call for strategic insights."""
    try:
        insights, usage = generate_competitor_insights(intelligence)
        intelligence["strategic_insights"] = insights
        intelligence["_usage"] = usage
    except Exception:
        logger.warning("Gemini strategic insights failed for %s", competitor_name)
        intelligence["strategic_insights"] = None
        intelligence["_usage"] = None


def process_competitor(competitor_name: str, platform: str = "linkedin"):
    """Entry point called by RQ worker. Routes to platform-specific handler."""
    if platform == "linkedin":
        return _process_linkedin(competitor_name)
    if platform == "facebook":
        return _process_facebook(competitor_name)
    return _process_google(competitor_name)


# ── LinkedIn: HDBSCAN clustering + Gemini enrichment ──

def _process_linkedin(competitor_name: str):
    start_time = time.time()
    logger.info("Processing LINKEDIN competitor: %s", competitor_name)

    conn = get_connection()
    try:
        with profile_stage("linkedin.fetch", {"competitor": competitor_name}):
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT r."adId", r."advertiserName", r."headline", r."body",
                       r."clickUrl", r."paidBy", r."format", r."impressions",
                       e.embedding
                FROM linkedin_data.monthly r
                JOIN linkedin_data.linkedin_ad_embeddings e ON r."adId" = e.adid
                WHERE r."advertiserName" = %s
                """,
                (competitor_name,),
            )

            rows = cursor.fetchall()
            n_ads = len(rows)
            logger.info("Advertiser=%s | Platform=linkedin | AdCount=%d", competitor_name, n_ads)

        if n_ads < 3:
            logger.warning("Only %d ads for %s - skipping", n_ads, competitor_name)
            return {"status": "skipped", "reason": f"insufficient ads ({n_ads})"}

        saved = get_saved_insight_meta(competitor_name, "linkedin")
        if saved and saved[0] == n_ads and saved[1] == "completed":
            logger.info(
                "Insights for %s/linkedin are up-to-date (ad_count=%d, status=completed) — skipping",
                competitor_name, n_ads,
            )
            return {"status": "skipped", "reason": "insights already fresh"}

        column_names = [desc[0] for desc in cursor.description]

        row_dicts = []
        embeddings_list = []

        for row in rows:
            row_dict = dict(zip(column_names, row))
            row_dicts.append({
                "adId": row_dict.get("adId"),
                "headline": row_dict.get("headline"),
                "body": row_dict.get("body"),
                "clickUrl": row_dict.get("clickUrl"),
                "paidBy": row_dict.get("paidBy"),
                "format": row_dict.get("format"),
                "impressions": row_dict.get("impressions"),
            })
            embeddings_list.append(parse_embedding(row_dict["embedding"]))

        embeddings = np.array(embeddings_list)
        n_ads = len(row_dicts)

        logger.info("Ads: %d | Embedding dims: %d", n_ads, embeddings.shape[1])

        with profile_stage("linkedin.cluster", {"n_ads": n_ads, "dims": int(embeddings.shape[1])}):
            labels, probabilities = cluster_embeddings(embeddings, n_ads)
            intelligence = build_intelligence(competitor_name, row_dicts, labels, probabilities)

        with profile_stage("linkedin.gemini", {"n_ads": n_ads}):
            _enrich_intelligence(intelligence, competitor_name)

        usage = intelligence.get("_usage") or {}
        with profile_stage("linkedin.save", {"n_ads": n_ads}):
            intelligence_id = save_competitor_insights(
                advertiser_name=competitor_name,
                platform="linkedin",
                ad_count=n_ads,
                insights=intelligence.get("strategic_insights", {}),
                status="completed",
                input_tokens=usage.get("input"),
                output_tokens=usage.get("output"),
                total_tokens=usage.get("total"),
            )

        elapsed = time.time() - start_time
        logger.info(
            "Completed %s in %.1fs | %d themes | %d noise",
            competitor_name, elapsed,
            intelligence["distinct_creative_themes"],
            intelligence["noise_ads"],
        )

        log_job_summary(
            "linkedin",
            competitor=competitor_name,
            n_ads=n_ads,
            themes=intelligence["distinct_creative_themes"],
            noise=intelligence["noise_ads"],
            total_s=round(elapsed, 2),
            gemini_in_tokens=(usage.get("input") or 0),
            gemini_out_tokens=(usage.get("output") or 0),
        )

        return {
            "status": "completed",
            "intelligence_id": intelligence_id,
            "competitor": competitor_name,
            "platform": "linkedin",
            "themes": intelligence["distinct_creative_themes"],
            "ads_processed": intelligence["total_ads_analyzed"],
            "elapsed_seconds": round(elapsed, 1),
        }

    except Exception:
        logger.exception("Failed to process %s", competitor_name)
        try:
            update_insight_status(competitor_name, "linkedin", "failed")
        except Exception:
            pass
        return {"status": "failed", "competitor": competitor_name, "platform": "linkedin"}
    finally:
        conn.close()


# ── Facebook: HDBSCAN clustering + Gemini enrichment ──

def _format_facebook_ad(ad: dict) -> dict:
    """Normalize a Facebook ad row into the same structure LinkedIn uses."""
    return {
        "adId": ad.get("ad_archive_id"),
        "headline": ad.get("primary_title", "") or "",
        "body": ad.get("primary_body", "") or "",
        "clickUrl": ad.get("primary_link_url", "") or "",
        "paidBy": ad.get("page_name", "") or "",
        "format": ad.get("display_format", "") or "",
        "impressions": ad.get("impressions_lower"),
        # extra Facebook fields for intelligence context
        "caption": ad.get("primary_caption", "") or "",
        "cta_text": ad.get("primary_cta_text", "") or "",
        "cta_type": ad.get("primary_cta_type", "") or "",
        "link_description": ad.get("primary_link_description", "") or "",
        "page_category": ad.get("page_category", "") or "",
        "spend_range": f"${ad.get('spend_lower', 0)}-${ad.get('spend_upper', 0)}" if ad.get("spend_lower") else None,
        "impressions_range": f"{ad.get('impressions_lower', 0)}-{ad.get('impressions_upper', 0)}" if ad.get("impressions_lower") else None,
        "gender_audience": ad.get("aaa_gender_audience", "") or "",
        "age_range": f"{ad.get('aaa_age_min', '')}-{ad.get('aaa_age_max', '')}" if ad.get("aaa_age_min") else None,
        "countries": ad.get("targeted_or_reached_countries", "") or "",
        "date_range": f"{ad.get('start_date_formatted', '')} → {ad.get('end_date_formatted', '')}" if ad.get("start_date_formatted") else None,
        "is_active": bool(ad.get("is_active", False)),
    }


def _process_facebook(page_name: str):
    start_time = time.time()
    logger.info("Processing FACEBOOK competitor: %s", page_name)

    try:
        with profile_stage("facebook.count", {"competitor": page_name}):
            ad_count = get_ads_count(page_name, "facebook")
        logger.info("Advertiser=%s | Platform=facebook | AdCount=%d", page_name, ad_count)

        if ad_count == 0:
            logger.warning("No ads found for %s on facebook", page_name)
            return {"status": "skipped", "reason": "no ads found"}

        saved = get_saved_insight_meta(page_name, "facebook")
        if saved and saved[0] == ad_count and saved[1] == "completed":
            logger.info(
                "Insights for %s/facebook are up-to-date (ad_count=%d, status=completed) — skipping",
                page_name, ad_count,
            )
            return {"status": "skipped", "reason": "insights already fresh"}

        with profile_stage("facebook.fetch", {"competitor": page_name, "n_ads": ad_count}):
            raw_ads = fetch_facebook_ads(page_name)
            formatted_ads = [_format_facebook_ad(ad) for ad in raw_ads]

        if len(formatted_ads) < 3:
            logger.warning("Only %d Facebook ads for %s - skipping", len(formatted_ads), page_name)
            return {"status": "skipped", "reason": f"insufficient ads ({len(formatted_ads)})"}

        n_ads = len(formatted_ads)
        logger.info("Fetched %d Facebook ads for %s", n_ads, page_name)

        # Parse stored embeddings (same flow as LinkedIn)
        embeddings_list = []
        for ad in raw_ads:
            embeddings_list.append(parse_embedding(ad["embedding"]))

        embeddings = np.array(embeddings_list)
        logger.info("Embeddings: %d x %d", embeddings.shape[0], embeddings.shape[1])

        with profile_stage("facebook.cluster", {"n_ads": n_ads, "dims": int(embeddings.shape[1])}):
            # HDBSCAN clustering
            labels, probabilities = cluster_embeddings(embeddings, n_ads)

            # Build intelligence
            intelligence = build_intelligence(page_name, formatted_ads, labels, probabilities)

        with profile_stage("facebook.gemini", {"n_ads": n_ads}):
            _enrich_intelligence(intelligence, page_name)

        usage = intelligence.get("_usage") or {}
        with profile_stage("facebook.save", {"n_ads": n_ads}):
            intelligence_id = save_competitor_insights(
                advertiser_name=page_name,
                platform="facebook",
                ad_count=n_ads,
                insights=intelligence.get("strategic_insights", {}),
                status="completed",
                input_tokens=usage.get("input"),
                output_tokens=usage.get("output"),
                total_tokens=usage.get("total"),
            )

        elapsed = time.time() - start_time
        logger.info(
            "Completed %s/facebook in %.1fs | %d themes | %d noise",
            page_name, elapsed,
            intelligence["distinct_creative_themes"],
            intelligence["noise_ads"],
        )

        log_job_summary(
            "facebook",
            competitor=page_name,
            n_ads=n_ads,
            themes=intelligence["distinct_creative_themes"],
            noise=intelligence["noise_ads"],
            total_s=round(elapsed, 2),
            gemini_in_tokens=(usage.get("input") or 0),
            gemini_out_tokens=(usage.get("output") or 0),
        )

        return {
            "status": "completed",
            "intelligence_id": intelligence_id,
            "competitor": page_name,
            "platform": "facebook",
            "themes": intelligence["distinct_creative_themes"],
            "ads_processed": intelligence["total_ads_analyzed"],
            "elapsed_seconds": round(elapsed, 1),
        }

    except Exception:
        logger.exception("Failed to process %s on facebook", page_name)
        try:
            update_insight_status(page_name, "facebook", "failed")
        except Exception:
            pass
        return {"status": "failed", "competitor": page_name, "platform": "facebook"}


# ── Google: HDBSCAN clustering + Gemini enrichment ──

def _format_google_ad(ad: dict) -> dict:
    """Normalize a Google ad row into the same structure LinkedIn uses."""
    return {
        "adId": None,
        "headline": ad.get("primary_headline", "") or "",
        "body": ad.get("primary_description", "") or "",
        "clickUrl": ad.get("primary_click_url", "") or "",
        "paidBy": ad.get("advertiser_name", "") or "",
        "format": ad.get("format", "") or "",
        "impressions": ad.get("total_impressions_lower"),
        # extra Google fields for intelligence context
        "first_shown": str(ad.get("first_shown", "")) if ad.get("first_shown") else None,
        "last_shown": str(ad.get("last_shown", "")) if ad.get("last_shown") else None,
        "impressions_range": f"{ad.get('total_impressions_lower', 0)}-{ad.get('total_impressions_upper', 0)}" if ad.get("total_impressions_lower") else None,
        "creative_regions": ad.get("creative_regions", "") or "",
    }


def _process_google(advertiser_name: str):
    start_time = time.time()
    logger.info("Processing GOOGLE competitor: %s", advertiser_name)

    try:
        with profile_stage("google.count", {"competitor": advertiser_name}):
            ad_count = get_ads_count(advertiser_name, "google")
        logger.info("Advertiser=%s | Platform=google | AdCount=%d", advertiser_name, ad_count)

        if ad_count == 0:
            logger.warning("No ads found for %s on google", advertiser_name)
            return {"status": "skipped", "reason": "no ads found"}

        saved = get_saved_insight_meta(advertiser_name, "google")
        if saved and saved[0] == ad_count and saved[1] == "completed":
            logger.info(
                "Insights for %s/google are up-to-date (ad_count=%d, status=completed) — skipping",
                advertiser_name, ad_count,
            )
            return {"status": "skipped", "reason": "insights already fresh"}

        with profile_stage("google.fetch", {"competitor": advertiser_name, "n_ads": ad_count}):
            raw_ads = fetch_google_ads(advertiser_name)
            formatted_ads = [_format_google_ad(ad) for ad in raw_ads]

        if len(formatted_ads) < 3:
            logger.warning("Only %d Google ads for %s - skipping", len(formatted_ads), advertiser_name)
            return {"status": "skipped", "reason": f"insufficient ads ({len(formatted_ads)})"}

        n_ads = len(formatted_ads)
        logger.info("Fetched %d Google ads for %s", n_ads, advertiser_name)

        # Parse stored embeddings
        embeddings_list = [parse_embedding(ad["embedding"]) for ad in raw_ads]
        embeddings = np.array(embeddings_list)
        logger.info("Embeddings: %d x %d", embeddings.shape[0], embeddings.shape[1])

        with profile_stage("google.cluster", {"n_ads": n_ads, "dims": int(embeddings.shape[1])}):
            # HDBSCAN clustering
            labels, probabilities = cluster_embeddings(embeddings, n_ads)
            intelligence = build_intelligence(advertiser_name, formatted_ads, labels, probabilities)

        with profile_stage("google.gemini", {"n_ads": n_ads}):
            _enrich_intelligence(intelligence, advertiser_name)

        usage = intelligence.get("_usage") or {}
        with profile_stage("google.save", {"n_ads": n_ads}):
            intelligence_id = save_competitor_insights(
                advertiser_name=advertiser_name,
                platform="google",
                ad_count=n_ads,
                insights=intelligence.get("strategic_insights", {}),
                status="completed",
                input_tokens=usage.get("input"),
                output_tokens=usage.get("output"),
                total_tokens=usage.get("total"),
            )

        elapsed = time.time() - start_time
        logger.info(
            "Completed %s/google in %.1fs | %d themes | %d noise",
            advertiser_name, elapsed,
            intelligence["distinct_creative_themes"],
            intelligence["noise_ads"],
        )

        log_job_summary(
            "google",
            competitor=advertiser_name,
            n_ads=n_ads,
            themes=intelligence["distinct_creative_themes"],
            noise=intelligence["noise_ads"],
            total_s=round(elapsed, 2),
            gemini_in_tokens=(usage.get("input") or 0),
            gemini_out_tokens=(usage.get("output") or 0),
        )

        return {
            "status": "completed",
            "intelligence_id": intelligence_id,
            "competitor": advertiser_name,
            "platform": "google",
            "themes": intelligence["distinct_creative_themes"],
            "ads_processed": intelligence["total_ads_analyzed"],
            "elapsed_seconds": round(elapsed, 1),
        }

    except Exception:
        logger.exception("Failed to process %s on google", advertiser_name)
        try:
            update_insight_status(advertiser_name, "google", "failed")
        except Exception:
            pass
        return {"status": "failed", "competitor": advertiser_name, "platform": "google"}
