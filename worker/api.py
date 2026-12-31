"""
FastAPI HTTP Micro-Wrapper — Data Factory OS (Fase 1C)
Espone l'Autonomous Analyst e l'Executive Reporter a trigger esterni (es. macro-orchestratore n8n).
"""

import os
import sys
import time
import uuid
import json
import sqlite3
import threading
from pathlib import Path
from typing import Optional, Dict, Any, List, Literal, Iterator

import httpx
from contextlib import asynccontextmanager, contextmanager
from fastapi import FastAPI, BackgroundTasks, Depends, File, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Inseriamo esplicitamente la root del progetto nel sys.path per
# garantire l'import dei moduli interni (worker.sandbox, worker.reporter) sia che
# l'app venga avviata via CLI, Uvicorn diretto o importata da test runner.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from worker.autonomous_analyst import AutonomousAnalyst
from worker.license_guard import (
    LicenseError,
    activate_license,
    is_demo_dataset,
    is_demo_deliverable,
    require_valid_license,
    set_runtime_license_key,
    validate_license,
)
from worker.i18n import get_default_author, get_default_author_role
from worker.reporter import ExecutiveReporter
from worker.run_analyst import run_mock_simulation
from worker.security import (
    is_api_key_authorized,
    redact_secrets,
    resolve_allowed_dataset_path,
    validate_outbound_url,
)
from worker.ui import render_dashboard_html


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    job_repo.recover_interrupted_jobs()
    yield


app = FastAPI(
    title="Data Factory Worker API",
    description="Micro-wrapper HTTP per l'orchestrazione analitica autonoma e il reporting esecutivo.",
    version="1.0.0",
    lifespan=_app_lifespan,
)

_cors_raw = os.getenv("DATA_FACTORY_CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_api_auth(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    if not is_api_key_authorized(authorization, x_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Autenticazione richiesta: chiave API mancante o non valida.",
            headers={"WWW-Authenticate": "Bearer"},
        )

RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Contratti di frontiera per il micro-wrapper HTTP

class AnalyzeRequest(BaseModel):
    # Manteniamo il contratto HTTP compatto sui soli parametri di business
    # (dataset, obiettivo, autore, webhook). Non esponiamo iperparametri di inferenza (temperature, top_p)
    # per preservare la riproducibilità metodologica e prevenire derive arbitrarie dall'esterno.
    csv_path: str = Field(
        ...,
        description="Percorso relativo (rispetto alla root del workspace) o assoluto al dataset (.csv, .parquet, .dta, .xlsx, .feather)",
        examples=["data/sample_sales.csv", "data/sample_sales.parquet"]
    )
    objective: str = Field(
        default="Identify margin drivers, high-risk churn segments, and revenue anomalies",
        description="Analytical directive for the Senior Quantitative Advisor"
    )
    author: Optional[str] = Field(
        default=None,
        description="Firma direzionale apposta in calce al deliverable esecutivo (default da DATA_FACTORY_AUTHOR)"
    )
    author_role: Optional[str] = Field(
        default=None,
        description="Titolo o qualifica professionale dell'autore (es. ML Engineer, Data Analyst, Senior Quantitative Advisor)",
        examples=["Senior ML Engineer", "Quantitative Data Analyst"]
    )
    dry_run: bool = Field(
        default=False,
        description="Se True, esegue una simulazione deterministica locale senza invocare le API LLM"
    )
    async_mode: bool = Field(
        default=False,
        description="Se True, avvia l'analisi in background e restituisce immediatamente 202 Accepted con job_id"
    )
    callback_url: Optional[str] = Field(
        default=None,
        description="URL webhook opzionale per notifica push (es. n8n). Se impostato, attiva automaticamente la modalità asincrona.",
        examples=["http://localhost:5678/webhook/analysis-completed"]
    )
    lang: Optional[str] = Field(
        default="en",
        description="Executive deliverable language ('en' or 'it'). Default: 'en'",
        examples=["en", "it"]
    )
    mode: Literal["decoupled", "react"] = Field(
        default="decoupled",
        description="Modality of analysis: 'decoupled' (deterministic engine + 1-shot LLM) or 'react' (legacy sandbox loop)."
    )
    audience_profile: Literal["executive", "academic", "technical_operative", "custom"] = Field(
        default="executive",
        description="Dominio editoriale e analitico del report ('executive', 'academic', 'technical_operative', 'custom')."
    )
    custom_domain: Optional[str] = Field(
        default=None,
        description="Etichetta e contesto del dominio personalizzato quando audience_profile='custom'."
    )
    llm_provider: Optional[str] = Field(
        default=None,
        description="Provider LLM opzionale ('gemini', 'openai', 'deepseek', 'mistral', 'ollama', 'custom')."
    )
    llm_model: Optional[str] = Field(
        default=None,
        description="Modello LLM specifico (es. 'gemini-2.5-flash', 'gpt-4o-mini', 'deepseek-chat', 'llama3.1:8b')."
    )
    llm_base_url: Optional[str] = Field(
        default=None,
        description="Endpoint OpenAI-compatible personalizzato per provider custom o locali."
    )
    llm_api_key: Optional[str] = Field(
        default=None,
        description="Chiave API fornita dinamicamente per la singola esecuzione (mai salvata su disco o database)."
    )


class JobStatus(BaseModel):
    job_id: str
    status: str  # "pending", "running", "completed", "failed"
    created_at: float
    completed_at: Optional[float] = None
    duration_seconds: Optional[float] = None
    csv_path: str
    objective: str
    dry_run: bool
    callback_url: Optional[str] = None
    callback_status: Optional[str] = None  # "delivered (200)", "failed (...)", None
    pdf_path: Optional[str] = None
    audit_path: Optional[str] = None
    pdf_url: Optional[str] = None
    audit_url: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    lang: Optional[str] = None
    author: Optional[str] = None
    author_role: Optional[str] = None
    mode: str = "decoupled"
    audience_profile: str = "executive"
    custom_domain: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_base_url: Optional[str] = None


DB_PATH = RESULTS_DIR / "jobs.db"


class JobRepository:
    """
    Persistenza transazionale ACID leggera per lo stato dei Job tramite SQLite.
    Sopravvive a riavvii del worker o crash del processo Uvicorn senza agent-bloat o dipendenze esterne.
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _get_conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._lock, self._get_conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    completed_at REAL,
                    duration_seconds REAL,
                    csv_path TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    dry_run INTEGER NOT NULL,
                    callback_url TEXT,
                    callback_status TEXT,
                    pdf_path TEXT,
                    audit_path TEXT,
                    pdf_url TEXT,
                    audit_url TEXT,
                    metrics TEXT,
                    error TEXT,
                    lang TEXT,
                    author TEXT,
                    author_role TEXT,
                    mode TEXT,
                    audience_profile TEXT,
                    custom_domain TEXT,
                    llm_provider TEXT,
                    llm_model TEXT,
                    llm_base_url TEXT
                )
            """)
            for col in ("lang", "author", "author_role", "mode", "audience_profile", "custom_domain", "llm_provider", "llm_model", "llm_base_url"):
                try:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} TEXT")
                except sqlite3.OperationalError:
                    pass
            conn.commit()

    def save(self, job: JobStatus) -> JobStatus:
        with self._lock, self._get_conn() as conn:
            conn.execute("""
                INSERT INTO jobs (
                    job_id, status, created_at, completed_at, duration_seconds,
                    csv_path, objective, dry_run, callback_url, callback_status,
                    pdf_path, audit_path, pdf_url, audit_url, metrics, error, lang, author, author_role, mode,
                    audience_profile, custom_domain, llm_provider, llm_model, llm_base_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status=excluded.status,
                    completed_at=excluded.completed_at,
                    duration_seconds=excluded.duration_seconds,
                    callback_status=excluded.callback_status,
                    pdf_path=excluded.pdf_path,
                    audit_path=excluded.audit_path,
                    pdf_url=excluded.pdf_url,
                    audit_url=excluded.audit_url,
                    metrics=excluded.metrics,
                    error=excluded.error,
                    lang=excluded.lang,
                    author=excluded.author,
                    author_role=excluded.author_role,
                    mode=excluded.mode,
                    audience_profile=excluded.audience_profile,
                    custom_domain=excluded.custom_domain,
                    llm_provider=excluded.llm_provider,
                    llm_model=excluded.llm_model,
                    llm_base_url=excluded.llm_base_url
            """, (
                job.job_id,
                job.status,
                job.created_at,
                job.completed_at,
                job.duration_seconds,
                job.csv_path,
                job.objective,
                1 if job.dry_run else 0,
                job.callback_url,
                job.callback_status,
                job.pdf_path,
                job.audit_path,
                job.pdf_url,
                job.audit_url,
                json.dumps(job.metrics) if job.metrics else None,
                job.error,
                job.lang,
                job.author,
                job.author_role,
                job.mode,
                job.audience_profile,
                job.custom_domain,
                job.llm_provider,
                job.llm_model,
                job.llm_base_url,
            ))
            conn.commit()
        return job

    def get(self, job_id: str) -> Optional[JobStatus]:
        with self._lock, self._get_conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            return self._row_to_job(row)

    def list(self, limit: int = 20) -> List[JobStatus]:
        with self._lock, self._get_conn() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._row_to_job(r) for r in rows]

    def claim_next_pending_job(self) -> Optional[JobStatus]:
        """Acquisisce in modo atomico il prossimo job in stato 'pending' marcandolo 'running'."""
        with self._lock, self._get_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM jobs WHERE status = 'pending' ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
            if not row:
                conn.commit()
                return None
            conn.execute(
                "UPDATE jobs SET status = 'running' WHERE job_id = ? AND status = 'pending'",
                (row["job_id"],),
            )
            claimed = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (row["job_id"],)).fetchone()
            conn.commit()
            return self._row_to_job(claimed) if claimed else None

    def recover_interrupted_jobs(self, include_pending: Optional[bool] = None) -> int:
        """Marca come falliti eventuali job interrotti da riavvio o crash precedente del worker."""
        now_ts = time.time()
        if include_pending is None:
            include_pending = os.getenv("DATA_FACTORY_EXTERNAL_WORKER", "0").strip() != "1"
        target_statuses = "('pending', 'running')" if include_pending else "('running')"
        with self._lock, self._get_conn() as conn:
            cur = conn.execute(
                f"""
                UPDATE jobs
                SET status = 'failed',
                    completed_at = COALESCE(completed_at, ?),
                    error = COALESCE(error, 'Worker restarted before job completion')
                WHERE status IN {target_statuses}
                """,
                (now_ts,),
            )
            conn.commit()
            return int(cur.rowcount or 0)

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobStatus:
        metrics_raw = row["metrics"]
        metrics = None
        if metrics_raw:
            try:
                metrics = json.loads(metrics_raw)
            except (json.JSONDecodeError, TypeError):
                metrics = None
        keys = set(row.keys())
        return JobStatus(
            job_id=row["job_id"],
            status=row["status"],
            created_at=row["created_at"],
            completed_at=row["completed_at"],
            duration_seconds=row["duration_seconds"],
            csv_path=row["csv_path"],
            objective=row["objective"],
            dry_run=bool(row["dry_run"]),
            callback_url=row["callback_url"],
            callback_status=row["callback_status"],
            pdf_path=row["pdf_path"],
            audit_path=row["audit_path"],
            pdf_url=row["pdf_url"],
            audit_url=row["audit_url"],
            metrics=metrics,
            error=row["error"],
            lang=row["lang"] if "lang" in keys else None,
            author=row["author"] if "author" in keys else None,
            author_role=row["author_role"] if "author_role" in keys else None,
            mode=(row["mode"] if "mode" in keys and row["mode"] else "decoupled"),
            audience_profile=(row["audience_profile"] if "audience_profile" in keys and row["audience_profile"] else "executive"),
            custom_domain=row["custom_domain"] if "custom_domain" in keys else None,
            llm_provider=row["llm_provider"] if "llm_provider" in keys else None,
            llm_model=row["llm_model"] if "llm_model" in keys else None,
            llm_base_url=row["llm_base_url"] if "llm_base_url" in keys else None,
        )


job_repo = JobRepository()


class _JobsProxy(dict):
    """Proxy retrocompatibile per mapping di test e chiamate legacy che accedono a worker.api.JOBS."""
    def __getitem__(self, key: str):
        j = job_repo.get(key)
        if j is None:
            raise KeyError(key)
        return j

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return job_repo.get(key) is not None

    def values(self):
        return job_repo.list(limit=100)

    def __setitem__(self, key: str, value: JobStatus):
        job_repo.save(value)


JOBS = _JobsProxy()


# Helper di esecuzione analitica e normalizzazione percorsi

# Normalizzazione dei percorsi relativi/assoluti ancorata alla root del workspace.
# Disaccoppia la working directory del chiamante (CLI locale, test runner pytest o container)
# dalla posizione fisica effettiva dei dataset su disco.
def _resolve_csv_path(raw_path: str) -> Path:
    try:
        return resolve_allowed_dataset_path(raw_path, ROOT_DIR, ALLOWED_DATASET_EXTENSIONS)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


_EXECUTION_SEMAPHORE = threading.BoundedSemaphore(
    max(1, int(os.getenv("DATA_FACTORY_MAX_CONCURRENT_JOBS", "2")))
)


PROVIDER_PRESETS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "mistral": ("https://api.mistral.ai/v1", "mistral-small-latest"),
    "ollama": ("http://host.docker.internal:11434/v1", "llama3.1:8b"),
}


def _resolve_llm_overrides(request: AnalyzeRequest) -> Dict[str, Optional[str]]:
    provider = (request.llm_provider or "").strip().lower()
    preset_url, preset_model = PROVIDER_PRESETS.get(provider, (None, None))
    raw_base_url = (request.llm_base_url or "").strip()
    if raw_base_url:
        url_ok, url_reason = validate_outbound_url(raw_base_url)
        if not url_ok:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=url_reason or "URL endpoint LLM non consentito dalla policy SSRF.",
            )
    base_url = raw_base_url or preset_url
    model = (request.llm_model or "").strip() or preset_model
    api_key = (request.llm_api_key or "").strip() or None
    return {"api_key": api_key, "model": model, "base_url": base_url}


# Pipeline unificata per esecuzioni sincrone e asincrone (BackgroundTasks).
# Separa nettamente il trasporto HTTP dalla computazione numerica e dalla compilazione tipografica.
# Riutilizza 'run_mock_simulation' per i dry-run, consentendo collaudi offline a costo token zero.
def _execute_pipeline(job: JobStatus, llm_overrides: Optional[Dict[str, Optional[str]]] = None) -> JobStatus:
    csv_file = Path(job.csv_path)
    job.status = "running"
    job_repo.save(job)
    start_time = time.time()

    resolved_author = (job.author or "").strip() or get_default_author()
    resolved_author_role = (job.author_role or "").strip() or get_default_author_role()
    try:
        with _EXECUTION_SEMAPHORE:
            if job.dry_run:
                report_files = run_mock_simulation(
                    csv_path=csv_file,
                    objective=job.objective,
                    author=resolved_author,
                    lang=job.lang,
                    author_role=resolved_author_role,
                )
                job.metrics = {
                    "mode": "dry-run",
                    "iterations": 3,
                    "code_executions": 3,
                    "api_calls": 0
                }
            else:
                overrides = llm_overrides or {}
                analyst = AutonomousAnalyst(
                    api_key=overrides.get("api_key"),
                    model=overrides.get("model"),
                    base_url=overrides.get("base_url"),
                )
                result = analyst.analyze_dataset(
                    csv_file,
                    job.objective,
                    mode=job.mode,
                    lang=job.lang,
                    audience_profile=job.audience_profile,
                    custom_domain=job.custom_domain,
                )
                reporter = ExecutiveReporter()
                report_files = reporter.generate_report(
                    csv_path=csv_file,
                    analyst_result=result,
                    author=resolved_author,
                    lang=job.lang,
                    audience_profile=job.audience_profile,
                    custom_domain=job.custom_domain,
                    author_role=resolved_author_role,
                )
                job.metrics = {
                    "mode": job.mode,
                    "iterations": result.get("iterations", 0),
                    "code_executions": result.get("code_executions", 0),
                    "api_calls": result.get("api_calls", 0)
                }

        pdf_path = report_files.get("pdf")
        audit_path = report_files.get("audit")

        job.pdf_path = str(pdf_path) if pdf_path else None
        job.audit_path = str(audit_path) if audit_path else None

        if pdf_path:
            job.pdf_url = f"/api/v1/deliverables/{Path(pdf_path).name}"
        if audit_path:
            job.audit_url = f"/api/v1/deliverables/{Path(audit_path).name}"

        job.status = "completed"

    except Exception as e:
        job.status = "failed"
        job.error = redact_secrets(str(e))

    finally:
        end_time = time.time()
        job.completed_at = end_time
        job.duration_seconds = round(end_time - start_time, 2)

        # Persistenza transazionale ACID dell'esito finale
        job_repo.save(job)

        # Push-First Webhook Notification con protezione SSRF e fallback deterministico su polling
        if job.callback_url:
            url_ok, url_reason = validate_outbound_url(job.callback_url)
            if not url_ok:
                job.callback_status = f"failed ({url_reason})"
            else:
                try:
                    callback_payload = job.model_dump()
                    resp = httpx.post(job.callback_url, json=callback_payload, timeout=10.0)
                    if resp.is_success:
                        job.callback_status = f"delivered ({resp.status_code})"
                    else:
                        job.callback_status = f"failed (HTTP {resp.status_code})"
                except Exception as cb_err:
                    job.callback_status = f"failed (Network error: {str(cb_err)})"
            job_repo.save(job)

    return job


ALLOWED_DATASET_EXTENSIONS = {".csv", ".tsv", ".parquet", ".pq", ".xlsx", ".xls", ".dta", ".feather", ".arrow"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024


class LicenseActivateRequest(BaseModel):
    license_key: str = Field(..., min_length=4, description="Chiave di licenza opzionale")


def _enforce_license_http() -> None:
    try:
        require_valid_license()
    except LicenseError as exc:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=str(exc),
        )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard_ui():
    """Interfaccia web semplificata per caricare dataset e scaricare report PDF."""
    return HTMLResponse(content=render_dashboard_html())


@app.get("/health", summary="Health Check")
def health_check():
    """Conferma la disponibilità operativa del micro-wrapper e del runtime."""
    lic = validate_license()
    return {
        "status": "healthy",
        "service": "Data Factory Worker API",
        "version": "1.0.0",
        "timestamp": time.time(),
        "workspace_root": str(ROOT_DIR),
        "license_valid": lic.valid,
        "license_mode": lic.mode,
    }


@app.get("/api/v1/license/status", summary="Stato della licenza", dependencies=[Depends(require_api_auth)])
def license_status_endpoint():
    return validate_license().to_dict()


@app.post("/api/v1/license/activate", summary="Attiva una chiave di licenza", dependencies=[Depends(require_api_auth)])
def license_activate_endpoint(request: LicenseActivateRequest):
    lic = activate_license(request.license_key)
    if not lic.valid:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=lic.message,
        )
    set_runtime_license_key(request.license_key)
    return lic.to_dict()


@app.get("/api/v1/datasets", summary="Elenca i dataset disponibili in data/ e inbox/", dependencies=[Depends(require_api_auth)])
def list_datasets_endpoint():
    lic = validate_license()
    if lic.enforced and not lic.valid:
        demo_file = ROOT_DIR / "data" / "sample_sales.csv"
        return ["data/sample_sales.csv"] if demo_file.exists() else []
    discovered: List[str] = []
    for folder_name in ("data", "inbox"):
        folder = ROOT_DIR / folder_name
        if not folder.exists():
            continue
        for item in sorted(folder.iterdir()):
            if item.is_file() and item.suffix.lower() in ALLOWED_DATASET_EXTENSIONS:
                discovered.append(f"{folder_name}/{item.name}")
    return discovered


@app.post("/api/v1/upload", summary="Carica un dataset nella dropzone inbox/", dependencies=[Depends(require_api_auth)])
async def upload_dataset_endpoint(file: UploadFile = File(...)):
    _enforce_license_http()
    raw_name = (file.filename or "").replace("\\", "/")
    safe_name = Path(raw_name).name
    if not safe_name or Path(safe_name).suffix.lower() not in ALLOWED_DATASET_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Formato dataset non supportato. Usa .csv, .parquet, .xlsx, .dta o .feather.",
        )

    inbox_dir = (ROOT_DIR / "inbox").resolve()
    inbox_dir.mkdir(parents=True, exist_ok=True)
    target_path = (inbox_dir / safe_name).resolve()
    if not target_path.is_relative_to(inbox_dir):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Percorso file non valido.")

    total_bytes = 0
    try:
        with open(target_path, "wb") as out_file:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="Dimensione massima upload superata (200 MB).",
                    )
                out_file.write(chunk)
    except Exception:
        target_path.unlink(missing_ok=True)
        raise

    return {"path": f"inbox/{safe_name}", "size_bytes": total_bytes}


def _handle_analyze_request(
    request: AnalyzeRequest,
    background_tasks: BackgroundTasks,
    force_sync: bool = False,
):
    is_async = (not force_sync) and (request.async_mode or (request.callback_url is not None))

    csv_file = _resolve_csv_path(request.csv_path)
    if not is_demo_dataset(csv_file):
        _enforce_license_http()
    if not csv_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File CSV non trovato al percorso specificato: '{request.csv_path}' (risolto in: '{csv_file}')"
        )

    resolved_author = (request.author or "").strip() or get_default_author()
    resolved_author_role = (request.author_role or "").strip() or get_default_author_role()
    llm_overrides = _resolve_llm_overrides(request)
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    job = JobStatus(
        job_id=job_id,
        status="pending",
        created_at=time.time(),
        csv_path=str(csv_file),
        objective=request.objective,
        dry_run=request.dry_run,
        callback_url=None if force_sync else request.callback_url,
        lang=request.lang,
        author=resolved_author,
        author_role=resolved_author_role,
        mode=request.mode,
        audience_profile=request.audience_profile,
        custom_domain=request.custom_domain,
        llm_provider=request.llm_provider,
        llm_model=llm_overrides.get("model"),
        llm_base_url=llm_overrides.get("base_url"),
    )
    job_repo.save(job)

    if is_async:
        external_worker = os.getenv("DATA_FACTORY_EXTERNAL_WORKER", "0").strip() == "1"
        if external_worker and not llm_overrides.get("api_key"):
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content=job.model_dump()
            )
        background_tasks.add_task(_execute_pipeline, job, llm_overrides)
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=job.model_dump()
        )

    completed_job = _execute_pipeline(job, llm_overrides)
    if completed_job.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Errore durante l'esecuzione dell'analisi: {redact_secrets(completed_job.error or '')}"
        )
    return completed_job


@app.post(
    "/api/v1/analyze",
    response_model=JobStatus,
    summary="Avvia analisi autonoma e compilazione report",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_auth)],
)
def analyze_dataset_endpoint(
    request: AnalyzeRequest,
    background_tasks: BackgroundTasks
):
    return _handle_analyze_request(request, background_tasks, force_sync=False)


@app.post(
    "/api/v1/analyze-sync",
    response_model=JobStatus,
    summary="Esecuzione sincrona garantita della pipeline analitica",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_auth)],
)
def analyze_dataset_sync_endpoint(
    request: AnalyzeRequest,
    background_tasks: BackgroundTasks
):
    return _handle_analyze_request(request, background_tasks, force_sync=True)


@app.get(
    "/api/v1/jobs/{job_id}",
    response_model=JobStatus,
    summary="Interroga lo stato di un'analisi asincrona",
    dependencies=[Depends(require_api_auth)],
)
def get_job_status(job_id: str):
    """Permette al macro-orchestratore n8n di fare polling dello stato del job."""
    job = job_repo.get(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' non trovato nel registry."
        )
    return job


@app.get(
    "/api/v1/jobs",
    response_model=List[JobStatus],
    summary="Elenco di tutti i job registrati",
    dependencies=[Depends(require_api_auth)],
)
def list_jobs(limit: int = Query(default=20, ge=1, le=100)):
    """Restituisce la cronologia recente dei job eseguiti."""
    return job_repo.list(limit=limit)


@app.get(
    "/api/v1/deliverables/{filename}",
    summary="Download del PDF vettoriale o dell'audit JSON",
    dependencies=[Depends(require_api_auth)],
)
def download_deliverable(filename: str):
    if not is_demo_deliverable(filename):
        _enforce_license_http()
    # Difesa attiva contro attacchi di Path Traversal (CWE-22) e Arbitrary File Read.
    # 1. 'Path(filename).name' isola tassativamente il solo basename, neutralizzando sequenze '../../'.
    # 2. 'is_relative_to(RESULTS_DIR)' garantisce che la risorsa risieda fisicamente dentro results/.
    # 3. Whitelist sui formati (.pdf, .json) per impedire l'esfiltrazione di sorgenti o credenziali.
    safe_name = Path(filename).name
    target_file = (RESULTS_DIR / safe_name).resolve()

    if not target_file.is_relative_to(RESULTS_DIR):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Accesso non autorizzato: percorso file esterno a results/."
        )

    if not target_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Deliverable '{safe_name}' non trovato nella directory results/."
        )

    if safe_name.endswith(".pdf"):
        return FileResponse(
            path=target_file,
            media_type="application/pdf",
            filename=safe_name
        )
    elif safe_name.endswith(".json"):
        return FileResponse(
            path=target_file,
            media_type="application/json",
            filename=safe_name
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Formato file non supportato. Disponibili unicamente .pdf e .json."
        )
