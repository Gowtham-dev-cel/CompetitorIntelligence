"""Lightweight resource profiling for the worker and search API.

Tracks peak RSS memory, CPU time, and wall-clock elapsed per stage using psutil.
Drop a `with profile_stage("name") as s:` around any block, then call
`summary()` or rely on the auto-emitted `PROFILE` log line.

Output format is structured so a downstream parser / awk can build a table.
"""

import logging
import os
import time
from contextlib import contextmanager

import psutil

logger = logging.getLogger("profiling")

# Reuse the same process handle — psutil.Process(pid) is cheap but caching it
# is friendlier when many stages run back-to-back.
_proc = psutil.Process(os.getpid())


def _mb(bytes_value: int) -> float:
    return round(bytes_value / (1024 * 1024), 1)


@contextmanager
def profile_stage(name: str, extra: dict | None = None):
    """Context manager that times a stage and reports peak RSS + CPU.

    Usage:
        with profile_stage("cluster", {"n_ads": 3200}) as stage:
            ... do work ...
        # stage.peak_rss_mb, stage.elapsed_s, stage.cpu_s populated after exit
    """
    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    start_rss = _proc.memory_info().rss

    peak_rss = start_rss
    cpu_s = 0.0
    elapsed_s = 0.0
    err = None

    class _Stage:
        peak_rss_mb: float = 0.0
        elapsed_s: float = 0.0
        cpu_s: float = 0.0

    stage = _Stage()
    try:
        yield stage
    except Exception as e:
        err = e
        raise
    finally:
        elapsed_s = time.perf_counter() - start_wall
        cpu_s = time.process_time() - start_cpu
        peak_rss = max(peak_rss, _proc.memory_info().rss)
        stage.peak_rss_mb = _mb(peak_rss)
        stage.elapsed_s = round(elapsed_s, 3)
        stage.cpu_s = round(cpu_s, 3)

        # Build a stable, parseable log line
        parts = [
            f"PROFILE",
            f"stage={name}",
            f"elapsed_s={stage.elapsed_s}",
            f"cpu_s={stage.cpu_s}",
            f"peak_rss_mb={stage.peak_rss_mb}",
        ]
        if extra:
            for k, v in extra.items():
                parts.append(f"{k}={v}")
        if err is not None:
            parts.append("status=error")
        else:
            parts.append("status=ok")

        logger.info(" ".join(parts))


def log_job_summary(label: str, **fields) -> None:
    """Emit a single PROFILE line summarizing an entire job.

    Example:
        log_job_summary("linkedin", competitor="Acme", n_ads=3200,
                        cluster_s=4.2, gemini_s=3.1, peak_rss_mb=620)
    """
    peak_rss = _mb(_proc.memory_info().rss)
    parts = ["PROFILE", f"summary={label}", f"peak_rss_mb={peak_rss}"]
    for k, v in fields.items():
        parts.append(f"{k}={v}")
    logger.info(" ".join(parts))
