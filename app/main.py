from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.routers import competitors, jobs, search
from app.core.config import settings
from app.core.logging import configure_logging

configure_logging()

app = FastAPI(
    title="Competitor Insight Generation API",
    version="1.0.0",
    docs_url="/docs" if settings.app_env == "development" else None,
)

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


@app.get("/health/ready")
def readiness_check():
    """Lightweight readiness probe for load balancers."""
    return {"status": "ready"}
