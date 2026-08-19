# Plan: Add competitor comparison endpoint

## Goal
Add a FastAPI endpoint that accepts 2–5 competitor names on the same platform, fetches their latest completed insights from Postgres, and returns a structured comparison report.

## Decisions (confirmed by user)
- **Model:** Compare same-platform competitors via request body (2–5 names).
- **Data source:** Read latest saved insights from `competitor_insights` table (no worker run).

## Files to change
1. `app/models/schemas.py` — add `CompetitorComparisonRequest` and `CompetitorComparisonResponse`
2. `app/services/comparison.py` — new module to merge and diff insights
3. `app/api/v1/routers/compare.py` — new router with `POST /api/v1/compare`
4. `app/main.py` — register `compare` router under `/api/v1/compare`

## API design

### Endpoint
```
POST /api/v1/compare
```

### Request body
```json
{
  "platform": "linkedin",
  "advertiser_names": ["Acme Corp", "BigCo Inc", "Startup X"]
}
```

### Response
```json
{
  "platform": "linkedin",
  "competitors_count": 3,
  "competitors": [
    {
      "advertiser_name": "Acme Corp",
      "ad_count": 42,
      "ai_model": "gemini-2.0-flash",
      "generated_at": "2026-08-19T11:00:00Z",
      "insights": { ...CompetitorInsight... }
    }
  ],
  "common_themes": [...],
  "unique_themes": {
    "Acme Corp": [...],
    "BigCo Inc": [...]
  },
  "shared_value_props": [...],
  "competitive_gaps": [
    {
      "theme": "ABM intent",
      "leader": "BigCo Inc",
      "laggard": "Startup X",
      "note": "BigCo Inc emphasizes named-account targeting more heavily."
    }
  ]
}
```

## Comparison logic
- Fetch latest completed insight per competitor via `get_latest_insight()`.
- If any competitor has no completed insight, return 400 listing missing names.
- Build per-competitor summaries from `CompetitorInsight`.
- Cross-competitor analysis:
  - **Shared value props**: intersection of `primary_value_props` + `secondary_value_props` values across all competitors.
  - **Common themes**: overlap of `offers`, `personas`, `industries`, and `target_industries` values.
  - **Unique themes**: values present for one competitor but not others.
  - **Competitive gaps**: items with frequency/occurrence differences (e.g. one competitor has a theme marked High while others have Low or absent).
- No LLM call required; pure structured-data aggregation for speed and determinism.

## Error handling
- Invalid platform → 422.
- Duplicate names → deduplicate or return 400.
- Less than 2 names or more than 5 names → 400.
- Missing insights → 400 with list of missing competitors.
- Invalid/malformed insight → 500 for that competitor.

## Testing
- Compile all changed modules with `py_compile`.
- FastAPI startup smoke test if venv dependencies are present.

## Deployment
- Create branch `feature/compare-competitors` off current `master`.
- Push and open PR to `master`.
