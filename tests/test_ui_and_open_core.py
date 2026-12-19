"""
Suite di test per il runtime open-core su main: contratto opzionale license_guard,
Web UI, upload protetto e domini personalizzabili.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from fastapi.testclient import TestClient

from worker import license_guard
from worker.api import app
from worker.factory_cli import main as cli_main


@pytest.fixture
def client():
    return TestClient(app)


def test_open_core_license_guard_fallback():
    status = license_guard.require_valid_license()
    assert status.valid is True
    assert status.enforced is False
    assert status.mode == "open_core"
    assert license_guard.is_demo_dataset(ROOT_DIR / "data" / "sp500.parquet") is True


def test_web_ui_multi_provider_and_custom_domain(client):
    res_home = client.get("/")
    assert res_home.status_code == 200
    assert "Data Factory OS" in res_home.text
    assert "llmProviderSelect" in res_home.text
    assert "deepseek" in res_home.text
    assert "customDomainInput" in res_home.text

    res_ds = client.get("/api/v1/datasets")
    assert res_ds.status_code == 200
    assert "data/sample_sales.csv" in res_ds.json()

    # Upload sicurezza: estensione non ammessa
    res_bad = client.post("/api/v1/upload", files={"file": ("evil.py", b"print(1)", "text/plain")})
    assert res_bad.status_code == 400

    # Upload valido con cleanup immediato
    uploaded_target = ROOT_DIR / "inbox" / "_pytest_open_core_upload.csv"
    try:
        res_ok = client.post(
            "/api/v1/upload",
            files={"file": ("_pytest_open_core_upload.csv", b"a,b\n1,2\n", "text/csv")},
        )
        assert res_ok.status_code == 200
        assert res_ok.json()["path"] == "inbox/_pytest_open_core_upload.csv"
        assert uploaded_target.exists()
    finally:
        uploaded_target.unlink(missing_ok=True)

    # Esecuzione dry-run con dominio personalizzato
    res_analyze = client.post(
        "/api/v1/analyze",
        json={
            "csv_path": "data/sample_sales.csv",
            "objective": "Identify discount threshold effects",
            "audience_profile": "custom",
            "custom_domain": "Retail SaaS Pricing",
            "dry_run": True,
        },
    )
    assert res_analyze.status_code == 200
    payload = res_analyze.json()
    assert payload["audience_profile"] == "custom"
    assert payload["custom_domain"] == "Retail SaaS Pricing"

    rc = cli_main(["inspect", "data/sample_sales.csv"])
    assert rc == 0
