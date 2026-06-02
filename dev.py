"""Start the FastAPI app and RQ worker together in one terminal.

The API (Uvicorn) auto-reloads on Python file changes.
The RQ worker is watched by a lightweight file watcher and restarted automatically."""

import os
import subprocess
import sys
import threading
import time

REQUIRED_MAJOR = 3
REQUIRED_MINOR = 10  # matches Dockerfile and hdbscan compatibility


def _fail(msg):
    print(f"\n❌ {msg}")
    sys.exit(1)


def _ok(msg):
    print(f"✅ {msg}")


def check_python():
    current = f"{sys.version_info.major}.{sys.version_info.minor}"
    required = f"{REQUIRED_MAJOR}.{REQUIRED_MINOR}"
    if sys.version_info.major != REQUIRED_MAJOR or sys.version_info.minor != REQUIRED_MINOR:
        _fail(
            f"Wrong Python version: {current}\n"
            f"   This project requires Python {required}\n"
            f"   Install it from https://www.python.org/downloads/release/python-31011/\n"
            f"   Then recreate your venv: py -{required} -m venv venv"
        )


def stream_output(proc, prefix, color):
    """Read lines from a process and print with a colored prefix."""
    colors = {
        "green": "\033[92m",
        "blue": "\033[94m",
        "red": "\033[91m",
        "reset": "\033[0m",
    }
    c = colors.get(color, "")
    reset = colors["reset"]
    for line in proc.stdout:
        print(f"{c}[{prefix}]{reset} {line}", end="")
    proc.wait()


def get_redis_url():
    """Read REDIS_URL from the app's config so we respect .env."""
    try:
        from app.core.config import settings
        return settings.redis_url
    except Exception:
        return "redis://localhost:6379/0"


def _get_py_files():
    """Collect all .py files under app/ with their last-modified times."""
    files = {}
    for root, _dirs, filenames in os.walk("app"):
        for name in filenames:
            if name.endswith(".py"):
                path = os.path.join(root, name)
                files[path] = os.path.getmtime(path)
    return files


def _watch_files(stop_event, restart_event):
    """Background thread: watch .py files and signal when something changes."""
    snapshots = _get_py_files()
    while not stop_event.is_set():
        time.sleep(0.5)
        current = _get_py_files()
        # added, removed, or modified
        if current != snapshots:
            snapshots = current
            restart_event.set()


def _start_worker(redis_url):
    """Spawn the RQ worker process."""
    return subprocess.Popen(
        [sys.executable, "-m", "rq", "worker", "--url", redis_url],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=".",
    )


def main():
    check_python()
    redis_url = get_redis_url()

    print("🚀 Starting local development server...\n")
    _ok("API   → http://localhost:8000")
    _ok("Docs  → http://localhost:8000/docs")
    _ok(f"Worker→ {redis_url}\n")
    print("Press Ctrl+C to stop both.\n")

    # 1. Start Uvicorn (it handles its own reload)
    uvicorn = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn",
            "app.main:app",
            "--reload",
            "--host", "0.0.0.0",
            "--port", "8000",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=".",
    )

    # 2. Start first RQ Worker
    worker = _start_worker(redis_url)
    worker_stream_thread = threading.Thread(
        target=stream_output, args=(worker, "WRK", "blue"), daemon=True
    )
    worker_stream_thread.start()

    # 3. Start file watcher for worker restart
    stop_event = threading.Event()
    restart_event = threading.Event()
    watcher_thread = threading.Thread(
        target=_watch_files, args=(stop_event, restart_event), daemon=True
    )
    watcher_thread.start()

    # 4. Stream Uvicorn output
    uvicorn_stream_thread = threading.Thread(
        target=stream_output, args=(uvicorn, "API", "green"), daemon=True
    )
    uvicorn_stream_thread.start()

    try:
        while True:
            # Check if worker needs a restart (code changed)
            if restart_event.is_set():
                restart_event.clear()
                print("\n🔄 [WRK] Code changed — restarting worker...\n")
                worker.terminate()
                worker.wait(timeout=5)
                worker_stream_thread.join(timeout=5)

                worker = _start_worker(redis_url)
                worker_stream_thread = threading.Thread(
                    target=stream_output, args=(worker, "WRK", "blue"), daemon=True
                )
                worker_stream_thread.start()

            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down...")
        stop_event.set()
        uvicorn.terminate()
        worker.terminate()
        uvicorn.wait(timeout=5)
        worker.wait(timeout=5)
        print("👋 Done.")


if __name__ == "__main__":
    main()
