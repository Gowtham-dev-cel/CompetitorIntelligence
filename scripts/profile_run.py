"""Run a list of competitors through the worker and print a sizing table.

Usage:
    python -m scripts.profile_run "Acme Corp" "BigCo Inc" --platform linkedin
    python -m scripts.profile_run "Acme" --platform facebook
    python -m scripts.profile_run --all-competitors --platform google

Reads the same PROFILE log lines the worker emits and aggregates them into
a table showing peak RSS, cluster time, gemini time, and total time per job.
"""

import argparse
import logging
import re
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

from app.services.database import fetch_all_competitors  # noqa: E402
from app.workers.competitor_insight_worker import process_competitor  # noqa: E402

# Regex for the per-stage lines we emit
STAGE_RE = re.compile(
    r"PROFILE\s+stage=(?P<stage>\S+)\s+elapsed_s=(?P<elapsed>\S+)\s+"
    r"cpu_s=(?P<cpu>\S+)\s+peak_rss_mb=(?P<rss>\S+)"
)
SUMMARY_RE = re.compile(
    r"PROFILE\s+summary=(?P<label>\S+)\s+peak_rss_mb=(?P<rss>\S+)\s+(?P<rest>.*)"
)


class _Capture(logging.Handler):
    """Capture PROFILE log lines from the profiling logger in-memory."""

    def __init__(self):
        super().__init__()
        self.stages: list[dict] = []
        self.summaries: list[dict] = []

    def emit(self, record: logging.LogRecord):
        msg = record.getMessage()
        m = STAGE_RE.search(msg)
        if m:
            self.stages.append(m.groupdict())
            return
        m = SUMMARY_RE.search(msg)
        if m:
            d = {"label": m.group("label"), "rss": m.group("rss")}
            for kv in m.group("rest").split():
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    d[k] = v
            self.summaries.append(d)


def _attach_capture() -> _Capture:
    cap = _Capture()
    prof_logger = logging.getLogger("profiling")
    prof_logger.addHandler(cap)
    prof_logger.setLevel(logging.INFO)
    prof_logger.propagate = False
    return cap


def _print_table(rows: list[dict]):
    if not rows:
        print("No profile summaries captured.")
        return
    cols = [
        ("competitor", 28),
        ("platform", 9),
        ("n_ads", 7),
        ("peak_rss_mb", 11),
        ("total_s", 8),
        ("themes", 6),
        ("gemini_in", 9),
        ("gemini_out", 10),
    ]
    header = "  ".join(f"{name:<{w}}" for name, w in cols)
    print()
    print(header)
    print("-" * len(header))
    for r in rows:
        line = "  ".join(f"{str(r.get(name, '')):<{w}}" for name, w in cols)
        print(line)
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("competitors", nargs="*", help="Competitor names to run")
    ap.add_argument("--platform", default="linkedin", choices=["linkedin", "facebook", "google"])
    ap.add_argument("--all-competitors", action="store_true", help="Run every competitor in the embedding table")
    args = ap.parse_args()

    if args.all_competitors:
        competitors = fetch_all_competitors(args.platform)
    else:
        competitors = args.competitors

    if not competitors:
        print("No competitors to run. Pass names as args or use --all-competitors.")
        sys.exit(1)

    print(f"Profiling {len(competitors)} competitor(s) on platform={args.platform}")
    cap = _attach_capture()

    rows = []
    for name in competitors:
        print(f"\n--- {name} ({args.platform}) ---")
        # Force a fresh summary capture per job
        cap.summaries.clear()
        cap.stages.clear()
        t0 = time.time()
        result = process_competitor(name, platform=args.platform)
        wall = round(time.time() - t0, 2)
        print(f"Result: {result}  | wall={wall}s")

        if cap.summaries:
            # The most recent summary for this job
            rows.append(cap.summaries[-1])

    if rows:
        _print_table(rows)


if __name__ == "__main__":
    main()
