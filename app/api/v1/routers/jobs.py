from fastapi import APIRouter, HTTPException
from rq import Retry
from rq.exceptions import JobNotFoundError

from app.core.dependencies import get_queue
from app.models.schemas import JobRequest, JobResponse
from app.workers.competitor_insight_worker import process_competitor

router = APIRouter()


@router.post("/", response_model=JobResponse)
def submit_job(request: JobRequest):
    queue = get_queue()
    job = queue.enqueue(
        process_competitor,
        request.competitor_name,
        request.platform,
        retry=Retry(max=3),
    )
    return JobResponse(job_id=job.id, status="queued")


@router.get("/{job_id}", response_model=JobResponse)
def get_job_status(job_id: str):
    from rq.job import Job
    from app.core.dependencies import get_redis

    try:
        job = Job.fetch(job_id, connection=get_redis())
    except JobNotFoundError:
        raise HTTPException(status_code=404, detail="Job not found")

    return JobResponse(
        job_id=job.id,
        status=job.get_status(),
        result=job.result if job.get_status() == "finished" else None,
    )
