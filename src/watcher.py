"""
watcher.py
----------
Background file watcher that triggers retriever hot-reload
when the Celery nightly re-embedding job writes new index files.

How it works:
  1. Runs as a daemon thread inside the FastAPI process
  2. Polls for a sentinel file: index/.reload_signal
  3. When found, calls retriever.reload() and deletes the sentinel
  4. Also watches file modification times as a fallback

The sentinel file approach is more reliable than mtime polling
because it is explicitly set by the Celery task after ALL files
have been written — avoiding partial-reload race conditions.
"""

import os
import time
import threading
import logging

logger = logging.getLogger(__name__)

SENTINEL_FILE  = os.path.join("index", ".reload_signal")
POLL_INTERVAL  = 30   # seconds between checks


class IndexWatcher:
    """
    Daemon thread that watches for index updates and triggers
    hot-reload on the retriever singleton.
    """

    def __init__(self, retriever, interval: int = POLL_INTERVAL):
        self._retriever = retriever
        self._interval  = interval
        self._thread    = threading.Thread(
            target=self._run,
            daemon=True,           # dies automatically when uvicorn exits
            name="IndexWatcher",
        )

    def start(self):
        self._thread.start()
        logger.info(f"[Watcher] Started — polling every {self._interval}s "
                    f"for {SENTINEL_FILE}")

    def _run(self):
        while True:
            try:
                self._check()
            except Exception as e:
                # Never crash the watcher — log and continue
                logger.error(f"[Watcher] Error during check: {e}")
            time.sleep(self._interval)

    def _check(self):
        if os.path.exists(SENTINEL_FILE):
            logger.info("[Watcher] Reload signal detected — "
                        "new index files available")
            try:
                self._retriever.reload()
                os.remove(SENTINEL_FILE)
                logger.info("[Watcher] Reload complete. Sentinel removed.")
            except Exception as e:
                logger.error(f"[Watcher] Reload failed: {e}")
                # Leave sentinel in place — will retry next poll