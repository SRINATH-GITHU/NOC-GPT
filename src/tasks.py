"""
tasks.py
--------
Celery tasks for scheduled and on-demand operations.

Nightly re-embedding schedule:
  Runs at 02:00 every night (configurable).
  Embeds all current incidents, writes new indexes to disk,
  then writes a sentinel file so the IndexWatcher triggers reload.

Start the worker:
    celery -A src.tasks worker --loglevel=info

Start the scheduler (beat):
    celery -A src.tasks beat --loglevel=info

Or both together:
    celery -A src.tasks worker --beat --loglevel=info
"""

import os
import sys
import logging
from datetime import datetime
from celery import Celery
from celery.schedules import crontab
from dotenv import load_dotenv

load_dotenv()

# Add src/ to path so internal imports work
sys.path.insert(0, os.path.dirname(__file__))

logger = logging.getLogger(__name__)

# ── Celery app ────────────────────────────────────────────────────────
# Redis is the message broker — it queues and delivers tasks
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

app = Celery("nocgpt", broker=REDIS_URL, backend=REDIS_URL)

app.conf.update(
    timezone="Asia/Kolkata",
    enable_utc=False,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
)

# ── Schedule ─────────────────────────────────────────────────────────
app.conf.beat_schedule = {
    "nightly-reembedding": {
        "task":     "src.tasks.run_nightly_reembedding",
        "schedule": crontab(hour=2, minute=0),  # 2:00 AM IST every night
    },
}

# ── Sentinel path ─────────────────────────────────────────────────────
INDEX_DIR     = "index"
SENTINEL_FILE = os.path.join(INDEX_DIR, ".reload_signal")
DATA_PATH     = "data/TP_NOC_Incidents_2000.csv"


@app.task(name="src.tasks.run_nightly_reembedding", bind=True, max_retries=3)
def run_nightly_reembedding(self):
    """
    Full nightly re-embedding pipeline.

    Steps:
      1. Load and preprocess all incidents
      2. Embed with sentence-transformers
      3. Build dual FAISS indexes
      4. Save all files to disk
      5. Write sentinel file to trigger hot-reload in the API

    If any step fails, Celery retries up to 3 times with
    exponential backoff before marking the task as failed.
    """
    start = datetime.now()
    logger.info(f"[Task] Nightly re-embedding started at {start}")

    try:
        # Import here to avoid loading heavy models at module import time
        from preprocessing import load_and_preprocess
        from embeddings    import (
            get_embedding_model, encode, build_index,
            save_metadata, EMBED_DIM
        )
        import faiss
        import numpy as np

        # ── Step 1: Load data ─────────────────────────────────────
        logger.info("[Task] Loading and preprocessing incidents...")
        df = load_and_preprocess(DATA_PATH)
        logger.info(f"[Task] {len(df)} incidents loaded")

        # ── Step 2: Embed ─────────────────────────────────────────
        logger.info("[Task] Loading embedding model...")
        model = get_embedding_model()

        combined_emb = encode(model, df["combined_text"].tolist(), "combined_text")
        problem_emb  = encode(model, df["clean_problem"].tolist(),  "clean_problem")

        # ── Step 3: Build indexes ─────────────────────────────────
        combined_idx = build_index(combined_emb, "combined")
        problem_idx  = build_index(problem_emb,  "problem")

        # ── Step 4: Write files ───────────────────────────────────
        # Write to temp files first, then rename atomically.
        # This prevents the watcher from loading half-written files.
        logger.info("[Task] Writing index files to disk...")

        tmp = lambda name: os.path.join(INDEX_DIR, f"_{name}")
        fin = lambda name: os.path.join(INDEX_DIR, name)

        faiss.write_index(combined_idx, tmp("faiss_index.bin"))
        faiss.write_index(problem_idx,  tmp("faiss_problem_index.bin"))
        np.save(tmp("embeddings.npy"),         combined_emb)
        np.save(tmp("problem_embeddings.npy"), problem_emb)

        # Save metadata to temp file
        import json
        metadata = []
        for _, row in df.iterrows():
            metadata.append({
                "incident_id":        str(row["Incident_ID"]),
                "problem_statement":  str(row["Problem_Statement"]),
                "location":           str(row["Location"]),
                "process":            str(row["Process"]),
                "client":             str(row["Client"]),
                "severity":           str(row["Severity"]),
                "noc_category":       str(row["NOC_Category"]),
                "root_cause":         str(row["Root_Cause"]),
                "remediation_steps":  str(row["Remediation_Steps"]),
                "technical_symptoms": str(row["Technical_Symptoms"]),
            })
        with open(tmp("metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        # Atomic rename — all files swap at once
        os.replace(tmp("faiss_index.bin"),         fin("faiss_index.bin"))
        os.replace(tmp("faiss_problem_index.bin"), fin("faiss_problem_index.bin"))
        os.replace(tmp("embeddings.npy"),          fin("embeddings.npy"))
        os.replace(tmp("problem_embeddings.npy"),  fin("problem_embeddings.npy"))
        os.replace(tmp("metadata.json"),           fin("metadata.json"))

        logger.info("[Task] Index files written successfully")

        # ── Step 5: Signal the API to reload ─────────────────────
        # Writing this file is the last thing we do — only after
        # ALL index files are safely on disk.
        with open(SENTINEL_FILE, "w") as f:
            f.write(datetime.now().isoformat())

        elapsed = (datetime.now() - start).total_seconds()
        logger.info(f"[Task] Nightly re-embedding complete in {elapsed:.1f}s. "
                    f"{len(df)} incidents indexed. Reload signal written.")

        return {
            "status":   "success",
            "incidents": len(df),
            "elapsed_s": elapsed,
        }

    except Exception as exc:
        logger.error(f"[Task] Re-embedding failed: {exc}")
        # Retry with exponential backoff: 60s, 120s, 240s
        raise self.retry(exc=exc, countdown=60 * (2 ** self.request.retries))