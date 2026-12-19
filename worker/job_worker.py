"""
Worker dedicato per l'esecuzione disaccoppiata dei job asincroni dalla coda SQLite (jobs.db).
Isola i picchi di memoria di Polars/Playwright dal processo HTTP Uvicorn.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from worker.api import JobRepository, JobStatus, _execute_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("data_factory.job_worker")


def process_next_pending_job(repo: JobRepository) -> Optional[JobStatus]:
    """Acquisisce ed esegue un singolo job pendente, restituendo il JobStatus aggiornato."""
    job = repo.claim_next_pending_job()
    if job is None:
        return None
    logger.info(f"Avvio elaborazione job disaccoppiato: {job.job_id} ({job.csv_path})")
    overrides = {
        "api_key": None,
        "model": job.llm_model,
        "base_url": job.llm_base_url,
    }
    completed = _execute_pipeline(job, llm_overrides=overrides)
    logger.info(f"Job {completed.job_id} terminato con stato: {completed.status}")
    return completed


def run_worker_loop(
    repo: Optional[JobRepository] = None,
    poll_interval_seconds: float = 1.0,
) -> None:
    active_repo = repo or JobRepository()
    recovered = active_repo.recover_interrupted_jobs(include_pending=False)
    if recovered:
        logger.warning(f"Ripristinati {recovered} job 'running' interrotti al riavvio del worker.")

    stopping = False

    def _handle_stop(signum, _frame):
        nonlocal stopping
        logger.info(f"Segnale {signum} ricevuto: arresto controllato del worker...")
        stopping = True

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)

    logger.info("Job worker disaccoppiato avviato in ascolto su jobs.db.")
    while not stopping:
        processed = process_next_pending_job(active_repo)
        if processed is None:
            time.sleep(poll_interval_seconds)


if __name__ == "__main__":
    interval = float(os.getenv("DATA_FACTORY_WORKER_POLL_SECONDS", "1.0"))
    run_worker_loop(poll_interval_seconds=interval)
