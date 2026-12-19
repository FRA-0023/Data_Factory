"""Test di sicurezza, recovery architetturale e hardening funzionale per Data Factory OS."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from worker.api import JobRepository, JobStatus, app
from worker.data_acquisition import WebDataAcquisition
from worker.sandbox import CodeSandbox
from worker.security import validate_outbound_url


def test_api_rejects_arbitrary_file_read_and_invalid_extensions():
    client = TestClient(app)

    res_outside = client.post(
        "/api/v1/analyze-sync",
        json={"csv_path": "../.env", "dry_run": True},
    )
    assert res_outside.status_code == 403

    res_worker = client.post(
        "/api/v1/analyze-sync",
        json={"csv_path": "worker/api.py", "dry_run": True},
    )
    assert res_worker.status_code == 403

    res_bad_ext = client.post(
        "/api/v1/analyze-sync",
        json={"csv_path": "data/not_a_dataset.py", "dry_run": True},
    )
    assert res_bad_ext.status_code == 400


def test_api_ssrf_blocks_metadata_without_making_http_call(monkeypatch):
    called = {"count": 0}

    def unexpected_post(*args, **kwargs):
        called["count"] += 1
        raise AssertionError("httpx.post non deve essere invocato su URL bloccati")

    monkeypatch.setattr("httpx.post", unexpected_post)

    client = TestClient(app)
    res = client.post(
        "/api/v1/analyze",
        json={
            "csv_path": "data/sample_sales.csv",
            "dry_run": True,
            "callback_url": "http://169.254.169.254/latest/meta-data/",
        },
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]

    deadline = time.time() + 10
    status_payload = {}
    while time.time() < deadline:
        status_payload = client.get(f"/api/v1/jobs/{job_id}").json()
        if status_payload["status"] == "completed":
            break
        time.sleep(0.15)

    assert status_payload["status"] == "completed"
    assert "SSRF protection" in (status_payload.get("callback_status") or "")
    assert called["count"] == 0


def test_outbound_url_and_scraper_block_ssrf():
    for bad_url in (
        "http://127.0.0.1:8000/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/admin",
        "file:///etc/passwd",
    ):
        ok, reason = validate_outbound_url(bad_url, allow_private=False)
        assert ok is False and reason

    acq = WebDataAcquisition()
    with pytest.raises(ValueError, match="SSRF protection"):
        acq.scrape_tables("http://127.0.0.1:8000/health")


def test_api_key_authentication_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("DATA_FACTORY_API_KEY", "test-secret-token-xyz")
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/api/v1/jobs").status_code == 401
    assert client.get("/api/v1/jobs", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/v1/jobs", headers={"X-API-Key": "test-secret-token-xyz"}).status_code == 200
    assert client.get("/api/v1/jobs", headers={"Authorization": "Bearer test-secret-token-xyz"}).status_code == 200


def test_job_repository_recovers_interrupted_jobs(tmp_path: Path):
    repo = JobRepository(db_path=tmp_path / "jobs.db")
    repo.save(
        JobStatus(
            job_id="job_orphan_1",
            status="running",
            created_at=time.time() - 30,
            csv_path="data/sample_sales.csv",
            objective="Test recovery",
            dry_run=True,
        )
    )
    recovered = repo.recover_interrupted_jobs()
    assert recovered == 1
    job = repo.get("job_orphan_1")
    assert job is not None
    assert job.status == "failed"
    assert "restarted" in (job.error or "").lower()


def test_sandbox_blocks_dynamic_reflection_and_network_modules():
    sandbox = CodeSandbox(default_timeout=3, max_output_chars=200)
    malicious_snippets = [
        "getattr(__import__('os'), 'system')('echo hi')",
        "eval('1 + 1')",
        "import socket\nsocket.socket()",
        "print(().__class__.__bases__[0].__subclasses__())",
    ]
    for code in malicious_snippets:
        res = sandbox.execute(code)
        assert res.success is False
        assert "SecurityError" in res.stderr


def test_sandbox_blocks_import_alias_bypass():
    sandbox = CodeSandbox(default_timeout=3, max_output_chars=200)
    aliased_snippets = [
        "import os as o\no.system('echo hi')",
        "import shutil as sh\nsh.rmtree('dummy')",
        "import os as o\no.rename('a', 'b')",
    ]
    for code in aliased_snippets:
        res = sandbox.execute(code)
        assert res.success is False
        assert "SecurityError" in res.stderr


def test_api_ssrf_blocks_llm_base_url():
    client = TestClient(app)
    res = client.post(
        "/api/v1/analyze-sync",
        json={
            "csv_path": "data/sample_sales.csv",
            "dry_run": True,
            "llm_base_url": "http://169.254.169.254/latest/meta-data/",
        },
    )
    assert res.status_code == 400
    assert "SSRF protection" in res.json()["detail"]


def test_table_layout_handles_empty_rows():
    from worker.table_layout import limit_table_columns

    assert limit_table_columns([]) == []


def test_job_repository_handles_corrupt_metrics_json(tmp_path: Path):
    import sqlite3

    db_file = tmp_path / "jobs_corrupt.db"
    repo = JobRepository(db_path=db_file)
    repo.save(
        JobStatus(
            job_id="job_corrupt_1",
            status="completed",
            created_at=time.time(),
            csv_path="data/sample_sales.csv",
            objective="Test corrupt metrics",
            dry_run=True,
        )
    )
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute("UPDATE jobs SET metrics = '{not-valid-json' WHERE job_id = 'job_corrupt_1'")
        conn.commit()

    loaded = repo.get("job_corrupt_1")
    assert loaded is not None
    assert loaded.metrics is None


def test_llm_client_blocks_ssrf_endpoint():
    from worker.llm_client import LLMClient, resolve_llm_config

    cfg = resolve_llm_config(api_key="dummy", base_url="http://169.254.169.254/latest/meta-data", model="x")
    client = LLMClient(cfg)
    with pytest.raises(ValueError, match="SSRF protection"):
        client.chat_completion([{"role": "user", "content": "hi"}])


def test_external_worker_claims_and_processes_pending_job(tmp_path: Path):
    from worker.job_worker import process_next_pending_job

    repo = JobRepository(db_path=tmp_path / "jobs_worker.db")
    repo.save(
        JobStatus(
            job_id="job_ext_1",
            status="pending",
            created_at=time.time(),
            csv_path="data/sample_sales.csv",
            objective="Test external worker",
            dry_run=True,
        )
    )
    processed = process_next_pending_job(repo)
    assert processed is not None
    assert processed.job_id == "job_ext_1"
    assert processed.status == "completed"
    assert processed.pdf_path is not None and Path(processed.pdf_path).exists()
    assert repo.claim_next_pending_job() is None


def test_license_runtime_key_does_not_mutate_environ(monkeypatch):
    import os
    from worker.license_guard import get_runtime_license_key, set_runtime_license_key

    monkeypatch.delenv("DATA_FACTORY_LICENSE_KEY", raising=False)
    set_runtime_license_key("runtime-only-key-123")
    assert get_runtime_license_key() == "runtime-only-key-123"
    assert "DATA_FACTORY_LICENSE_KEY" not in os.environ


def test_redact_secrets_masks_tokens_and_keys():
    from worker.security import redact_secrets

    raw = "Authorization: Bearer abc.def.ghi api_key=my_super_secret_123456 password=s3cr3tvalue"
    sanitized = redact_secrets(raw)
    assert "abc.def.ghi" not in sanitized
    assert "my_super_secret_123456" not in sanitized
    assert "s3cr3tvalue" not in sanitized
    assert "[REDACTED]" in sanitized
