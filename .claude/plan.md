# Plan: Fix Identified Codebase Gaps

## 1. Add Configurable Logging
**Problem:** Loggers are obtained via `logging.getLogger(__name__)` but no handlers, formatters, or levels are configured anywhere. This means logs are silently swallowed unless the deployment environment happens to configure them.
**Approach:**
- Create `app/core/logging.py` with `configure_logging()` using `logging.config.dictConfig`.
- Use a standard coloured console format with timestamp, level, logger name, and message.
- Add `log_level: str = "INFO"` to `Settings`; override to `DEBUG` when `APP_ENV=development`.
- Call `configure_logging()` in `app/main.py` before `FastAPI(...)` instantiation so uvicorn + app logs share the same config.
- Add `LOG_LEVEL=INFO` to `.env.example`.

## 2. Make DB SSL Mode Configurable
**Problem:** `sslmode="require"` is hard-coded in `database.py`. Local Docker Postgres (as defined in `docker-compose.yml`) does not use TLS by default, so the worker/API will fail to connect in local development unless the user manually hacks the code.
**Approach:**
- Add `db_ssl_mode: str = "require"` to `Settings`.
- Update `get_connection()` in `database.py` to use `sslmode=settings.db_ssl_mode`.
- Add `DB_SSL_MODE=require` to `.env.example` with a comment explaining `disable` or `prefer` for local Docker.
- **Backward compatibility:** default stays `require`, so production behaviour is unchanged.

## 3. Add RQ Retry Logic
**Problem:** If a worker crashes due to a transient error (network blip, Gemini timeout, DB connection reset), the job status is set to `failed` with no automatic retry. The user must manually re-submit.
**Approach:**
- Import `Retry` from `rq` in `app/api/v1/routers/jobs.py`.
- Pass `retry=Retry(max=3)` to `queue.enqueue(...)` when submitting `process_competitor` jobs.
- This retries the whole job up to 3 times with exponential back-off before marking it failed.

## 4. Make Gemini Model Configurable
**Problem:** `gemini-2.0-flash` is hard-coded in two functions in `gemini.py` and as a default argument in `database.py`. Changing the model requires a code edit.
**Approach:**
- Add `gemini_model: str = "gemini-2.0-flash"` to `Settings`.
- Update `generate_competitor_insights()` and `generate_structured_insights()` in `gemini.py` to use `settings.gemini_model`.
- Update `save_competitor_intelligence()` in `database.py` to use `settings.gemini_model` as the default instead of the hard-coded string.
- This makes the model switchable via `.env` without code changes.

## 5. Add Unit & Integration Tests
**Problem:** `tests/unit/` and `tests/integration/` contain only empty `__init__.py` files. There is zero automated test coverage.
**Approach:**
- Add `pytest==8.3.4` to `requirements.txt`.
- `tests/unit/test_schemas.py` — validate `JobRequest` boundary conditions (empty name, bad platform) and `CompetitorInsight` nested model construction.
- `tests/unit/test_clustering.py` — test `parse_embedding` (string vs list), `_min_cluster_size` threshold logic, and `build_metadata` with synthetic DataFrames (no heavy model loading).
- `tests/unit/test_gemini.py` — mock `google.genai.Client` and test `_build_structured_prompt` caps at 500 ads, `_parse_structured_response` strips markdown fences, and `generate_structured_insights` returns correct dict shape.
- `tests/unit/test_database.py` — mock `psycopg2.connect` with `unittest.mock`, test `get_ads_count`, `fetch_competitor_ads`, and `save_competitor_intelligence` upsert SQL.
- `tests/integration/test_api.py` — use `fastapi.testclient.TestClient`, patch `app.core.dependencies.get_queue` with a mock RQ Queue and mock `rq.Job`, assert POST returns `job_id` and GET returns status/result.

## Files to Touch
- `requirements.txt` (add pytest)
- `.env.example` (add LOG_LEVEL, DB_SSL_MODE, GEMINI_MODEL)
- `app/core/config.py` (add log_level, db_ssl_mode, gemini_model)
- `app/core/logging.py` (new file)
- `app/main.py` (call configure_logging)
- `app/core/database.py` (use settings.db_ssl_mode)
- `app/api/v1/routers/jobs.py` (add Retry)
- `app/services/gemini.py` (use settings.gemini_model)
- `app/services/database.py` (use settings.gemini_model as default)
- `tests/unit/test_schemas.py` (new)
- `tests/unit/test_clustering.py` (new)
- `tests/unit/test_gemini.py` (new)
- `tests/unit/test_database.py` (new)
- `tests/integration/test_api.py` (new)
