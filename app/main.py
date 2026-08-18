from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.routers import competitors, jobs, search
from app.core.config import settings
from app.core.logging import configure_logging, set_request_id

configure_logging()

app = FastAPI(
    title="Competitor Insight Generation API",
    version="1.0.0",
    docs_url="/docs" if settings.app_env == "development" else None,
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """Attach a correlation ID to every request and echo it back in the response."""
    request_id = request.headers.get("x-request-id")
    request_id = set_request_id(request_id)
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(jobs.router, prefix="/api/v1/jobs", tags=["jobs"])
app.include_router(search.router, prefix="/api/v1/search", tags=["search"])
app.include_router(competitors.router, prefix="/api/v1/competitors", tags=["competitors"])


@app.get("/health")
def health_check():
    return {"status": "ok", "environment": settings.app_env}
