import multiprocessing
import os

workers = int(os.getenv("GUNICORN_WORKERS", multiprocessing.cpu_count() * 2 + 1))
worker_class = "uvicorn.workers.UvicornWorker"
bind = "0.0.0.0:8000"
timeout = 120
max_requests = 1000
max_requests_jitter = 100
loglevel = "info"
preload_app = True   # Load models once at startup (important for your heavy pipeline)