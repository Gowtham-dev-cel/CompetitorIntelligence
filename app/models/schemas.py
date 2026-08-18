from typing import Literal

from pydantic import BaseModel, Field


class JobRequest(BaseModel):
    competitor_name: str = Field(..., min_length=1, max_length=255)
    platform: Literal["linkedin", "google", "facebook"] = "linkedin"


class JobResponse(BaseModel):
    job_id: str
    status: str
    result: dict | None = None


# ── Semantic Search schemas ──

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    platform: Literal["linkedin", "google", "facebook"] = "linkedin"
    advertiser_name: str = Field(..., min_length=1, max_length=255)
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=5, ge=1, le=20)


class AdSearchResult(BaseModel):
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    platform: str
    advertiser_name: str | None = None
    ad_id: str | None = None
    headline: str | None = None
    body: str | None = None
    click_url: str | None = None
    format: str | None = None
    image_url: str | None = None
    video_url: str | None = None
    cta: str | None = None
    impressions: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    is_active: bool | None = None
    targeting_countries: list[str] = Field(default_factory=list)
    platform_data: dict = Field(default_factory=dict)


class SearchResponse(BaseModel):
    query: str
    platform: str
    advertiser_name: str
    page: int
    page_size: int
    total_results: int
    total_ads_searched: int
    has_next: bool
    has_prev: bool
    results: list[AdSearchResult]


# ── Competitor Discovery schemas ──

class CompetitorDiscoveryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    platform: Literal["linkedin", "google", "facebook"] = "linkedin"
    limit: int = Field(default=20, ge=1, le=100)


class CompetitorDiscoveryResult(BaseModel):
    name: str
    best_similarity_score: float = Field(..., ge=0.0, le=1.0)
    matched_ads_count: int = Field(..., ge=0)


class CompetitorDiscoveryResponse(BaseModel):
    query: str
    platform: str
    total_competitors_matched: int
    competitors: list[CompetitorDiscoveryResult]


class CompetitorInsightMeta(BaseModel):
    advertiser_name: str
    platform: str
    ad_count: int = Field(..., ge=0)
    status: str
    ai_model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    created_at: str | None = None


# ── Gemini structured output schemas (Zod equivalent) ──

class FrequencyValue(BaseModel):
    value: str
    frequency: Literal["High", "Medium", "Low"]


class SingleValue(BaseModel):
    value: str


class ToneEmotion(BaseModel):
    tone: str
    intensity: Literal["High", "Medium", "Low"]


class LandingPage(BaseModel):
    url: str
    cta: str
    incentive: str
    friction: Literal["Low", "Medium", "High"]
    personalization: Literal["Low", "Medium", "High"]


class AdSegmentation(BaseModel):
    summary: str
    offers: list[FrequencyValue] = Field(max_length=5)
    personas: list[FrequencyValue] = Field(max_length=5)
    locations: list[FrequencyValue] = Field(max_length=5)
    industries: list[FrequencyValue] = Field(max_length=5)
    abm_targets: list[FrequencyValue] = Field(max_length=5)
    pain_points_and_key_messages: list[FrequencyValue] = Field(max_length=5)
    company_tiers: list[FrequencyValue] = Field(max_length=5)


class MessageMapping(BaseModel):
    cta_strategy: list[FrequencyValue] = Field(max_length=5)
    headline_patterns: list[FrequencyValue] = Field(max_length=5)
    tones_and_emotions: list[ToneEmotion] = Field(max_length=5)
    primary_value_props: list[SingleValue] = Field(max_length=1)
    secondary_value_props: list[SingleValue] = Field(max_length=1)
    premium_tier_messaging: list[SingleValue] = Field(max_length=1)


class ABMSignals(BaseModel):
    patterns: list[FrequencyValue] = Field(max_length=5)
    persona_density: str
    intent_score: int = Field(ge=0, le=10)
    offer_structures: list[FrequencyValue] = Field(max_length=5)
    target_industries: list[FrequencyValue] = Field(max_length=5)
    landing_pages: list[LandingPage]
    named_accounts_count: int = Field(ge=0)
    account_tiers: list[FrequencyValue] = Field(max_length=5)


class CompetitorInsight(BaseModel):
    ad_segmentation: AdSegmentation
    message_mapping: MessageMapping
    abm_signals: ABMSignals
