-- Sequence and defined type
CREATE SEQUENCE IF NOT EXISTS competitor_insights_id_seq;

-- Table Definition
CREATE TABLE IF NOT EXISTS "public"."competitor_insights" (
    "id"            int4 NOT NULL DEFAULT nextval('competitor_insights_id_seq'::regclass),
    "advertiser_name"   varchar,
    "ad_count"      int8,
    "insights"      jsonb,
    "status"        varchar,
    "platform"      text NOT NULL DEFAULT 'linkedin',
    "created_at"    timestamptz NOT NULL DEFAULT now(),
    "ai_model"      varchar,
    "input_tokens"  int4,
    "output_tokens" int4,
    "total_tokens"  int4
);

-- Indices
CREATE UNIQUE INDEX IF NOT EXISTS ux_comp_insights_adv_platform
    ON public.competitor_insights USING btree (advertiser_name, platform);

CREATE INDEX IF NOT EXISTS idx_competitor_insights_advertiser_platform
    ON public.competitor_insights USING btree (advertiser_name, platform);
