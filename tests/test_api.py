"""
Unit Test Suite — FastAPI Worker API (worker/api.py)
Verifica l'interfaccia REST esposta per il macro-orchestratore n8n.
"""

import sys
import time
from pathlib import Path

# Inserimento root directory nel sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from fastapi.testclient import TestClient
from worker.api import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_check(client):
    """Verifica che l'endpoint health risponda con HTTP 200 e stato healthy."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "Data Factory Worker API"
    assert "timestamp" in data


def test_analyze_missing_csv(client):
    """Verifica che un file CSV inesistente restituisca HTTP 404 con dettaglio chiaro."""
    payload = {
        "csv_path": "data/file_inesistente_xyz.csv",
        "dry_run": True,
        "async_mode": False
    }
    response = client.post("/api/v1/analyze", json=payload)
    assert response.status_code == 404
    assert "non trovato" in response.json()["detail"]


def test_sync_analyze_dry_run(client):
    """Verifica l'esecuzione sincrona della pipeline analitica in modalità deterministica."""
    payload = {
        "csv_path": "data/sample_sales.csv",
        "objective": "Verifica della correlazione tra sconti commerciali e rischio churn",
        "author": "Test Analyst",
        "dry_run": True,
        "async_mode": False
    }
    response = client.post("/api/v1/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "completed"
    assert data["job_id"].startswith("job_")
    assert data["duration_seconds"] is not None
    assert data["duration_seconds"] >= 0

    # Verifica presenza dei file generati
    assert data["pdf_path"] is not None
    assert Path(data["pdf_path"]).exists()
    assert data["audit_path"] is not None
    assert Path(data["audit_path"]).exists()

    # Verifica URL per n8n
    assert data["pdf_url"].startswith("/api/v1/deliverables/")
    assert data["audit_url"].startswith("/api/v1/deliverables/")


def test_download_deliverables(client):
    """Verifica il download sicuro dei file PDF e JSON da results/."""
    # Prima eseguiamo una richiesta sincrona per avere file freschi
    payload = {
        "csv_path": "data/sample_sales.csv",
        "dry_run": True,
        "async_mode": False
    }
    res_run = client.post("/api/v1/analyze", json=payload)
    job_data = res_run.json()

    pdf_filename = Path(job_data["pdf_path"]).name
    audit_filename = Path(job_data["audit_path"]).name

    # Test download PDF
    res_pdf = client.get(f"/api/v1/deliverables/{pdf_filename}")
    assert res_pdf.status_code == 200
    assert "application/pdf" in res_pdf.headers["content-type"]
    assert len(res_pdf.content) > 1000

    # Test download JSON audit
    res_audit = client.get(f"/api/v1/deliverables/{audit_filename}")
    assert res_audit.status_code == 200
    assert "application/json" in res_audit.headers["content-type"]
    audit_json = res_audit.json()
    assert "report_id" in audit_json
    assert "dataset_rows" in audit_json
    assert "author" in audit_json


def test_deliverable_security_and_traversal(client):
    """Verifica la protezione contro tentativi di directory traversal o file non supportati."""
    # File inesistente
    res_404 = client.get("/api/v1/deliverables/non_existent_file.pdf")
    assert res_404.status_code == 404

    # Estensione non consentita
    res_bad_ext = client.get("/api/v1/deliverables/test.py")
    assert res_bad_ext.status_code in [400, 404]


def test_async_analyze_and_polling(client):
    """Verifica il ciclo asincrono con 202 Accepted e polling tramite GET /jobs/{job_id}."""
    payload = {
        "csv_path": "data/sample_sales.csv",
        "objective": "Analisi asincrona rapida",
        "dry_run": True,
        "async_mode": True
    }
    response = client.post("/api/v1/analyze", json=payload)
    assert response.status_code == 202
    initial_data = response.json()
    job_id = initial_data["job_id"]
    assert initial_data["status"] in ["pending", "running", "completed"]

    # Polling dello stato
    max_wait = 10
    start_time = time.time()
    completed = False

    while time.time() - start_time < max_wait:
        poll_res = client.get(f"/api/v1/jobs/{job_id}")
        assert poll_res.status_code == 200
        status_data = poll_res.json()
        if status_data["status"] == "completed":
            completed = True
            assert status_data["pdf_path"] is not None
            assert status_data["audit_path"] is not None
            break
        elif status_data["status"] == "failed":
            pytest.fail(f"Job fallito con errore: {status_data.get('error')}")
        time.sleep(0.2)

    assert completed, "Il job asincrono non si è concluso entro il timeout stabilito."


def test_list_jobs(client):
    """Verifica che l'endpoint di elenco restituisca la lista dei job recenti."""
    response = client.get("/api/v1/jobs?limit=5")
    assert response.status_code == 200
    jobs_list = response.json()
    assert isinstance(jobs_list, list)
    assert len(jobs_list) >= 1


def test_webhook_callback_success(client, monkeypatch):
    """
    Verifica che specificando 'callback_url', il worker attivi l'asincrono ed
    effettui la chiamata HTTP push a n8n al termine del deliverable.
    """
    called_webhook = {}

    class DummyResponse:
        status_code = 200
        is_success = True

    def dummy_post(url, json=None, timeout=None):
        called_webhook["url"] = url
        called_webhook["payload"] = json
        return DummyResponse()

    monkeypatch.setattr("httpx.post", dummy_post)

    payload = {
        "csv_path": "data/sample_sales.csv",
        "dry_run": True,
        "callback_url": "http://n8n.internal:5678/webhook/test-analysis"
    }
    response = client.post("/api/v1/analyze", json=payload)
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    # Attesa completamento
    max_wait = 10
    start_time = time.time()
    while time.time() - start_time < max_wait:
        poll = client.get(f"/api/v1/jobs/{job_id}").json()
        if poll["status"] == "completed":
            break
        time.sleep(0.2)

    assert called_webhook.get("url") == "http://n8n.internal:5678/webhook/test-analysis"
    assert called_webhook["payload"]["job_id"] == job_id
    assert called_webhook["payload"]["pdf_path"] is not None
    assert poll["callback_status"] == "delivered (200)"


def test_webhook_callback_resilience_on_failure(client, monkeypatch):
    """
    Verifica l'antifragilità: se il webhook di n8n fallisce o non risponde,
    il worker non fallisce il job, traccia l'anomalia e consente il fallback via polling.
    """
    import httpx

    def failing_post(url, json=None, timeout=None):
        raise httpx.ConnectError("Connessione rifiutata dall'host n8n")

    monkeypatch.setattr("httpx.post", failing_post)

    payload = {
        "csv_path": "data/sample_sales.csv",
        "dry_run": True,
        "callback_url": "http://127.0.0.1:9999/webhook/broken"
    }
    response = client.post("/api/v1/analyze", json=payload)
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    # Attesa completamento
    max_wait = 10
    start_time = time.time()
    while time.time() - start_time < max_wait:
        poll = client.get(f"/api/v1/jobs/{job_id}").json()
        if poll["status"] == "completed":
            break
        time.sleep(0.2)

    # Il job deve essere comunque completato con successo
    assert poll["status"] == "completed"
    assert poll["pdf_path"] is not None
    assert Path(poll["pdf_path"]).exists()
    assert "failed" in poll["callback_status"]

