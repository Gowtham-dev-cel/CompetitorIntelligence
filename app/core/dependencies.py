import redis
from rq import Queue

from app.core.config import settings

_redis_conn = None
_job_queue = None


def get_redis():
    global _redis_conn
    if _redis_conn is None:
        _redis_conn = redis.from_url(settings.redis_url)
    return _redis_conn


def get_queue() -> Queue:
    global _job_queue
    if _job_queue is None:
        _job_queue = Queue(connection=get_redis())
    return _job_queue
