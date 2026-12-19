"""
Test unitari e di integrazione per la chiusura dei gap metodologici, funzionali e architetturali:
1. RobustScaler in clustering non supervisionato su code pesanti.
2. Campionamento a grappolo (cluster-preserving) su panel longitudinali.
3. Rilevamento rango carente / multicollinearità in OLS e warning piccoli campioni HC3.
4. Stimatore Callaway & Sant'Anna staggered cohort-time ATT(g, t) ed event-study.
5. Quality Gate consapevole della negazione epistemica e identificatori backtick in profilo tecnico.
6. Cache deterministica SHA-256 dei dossier econometrici via CLI.
7. Endpoint API /api/v1/analyze-sync e fallback Playwright nel compilatore PDF.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from worker import factory_cli
from worker.api import app
from worker.cache import build_dossier_cache_key, load_cached_dossier, save_cached_dossier
from worker.contracts import (
    AnalysisObjective,
    AudienceProfile,
    DeliverableSection,
    DeliverableSpec,
)
from worker.econometric_advanced import compute_cohort_did, compute_ols_robust
from worker.ml_engine import compute_unsupervised_clustering
from worker.quality_gate import verify_deliverable_spec, verify_markdown_text
from worker.reader import cluster_downsample_pandas, load_dataset_memory_safe
from worker.reporting import pdf_compiler


def test_ml_clustering_uses_robust_scaler_on_heavy_outliers():
    rng = np.random.default_rng(10)
    # Due cluster netti attorno a (10, 10) e (50, 50) più un outlier estremo che distorcerebbe StandardScaler
    c1 = np.column_stack([rng.normal(10, 1.0, 40), rng.normal(10, 1.0, 40)])
    c2 = np.column_stack([rng.normal(50, 1.0, 40), rng.normal(50, 1.0, 40)])
    outlier = np.array([[5000.0, 5000.0]])
    data = np.vstack([c1, c2, outlier])
    df = pd.DataFrame(data, columns=["revenue", "volume"])

    res = compute_unsupervised_clustering(df, feature_cols=["revenue", "volume"], k_range=(2, 4), lang="en")
    assert res.optimal_k == 2
    assert res.silhouette_score > 0.75


def test_cluster_downsample_preserves_complete_entity_panels(tmp_path: Path):
    rows = []
    for ent in range(50):
        for t in range(10):
            rows.append({"firm_id": f"FIRM_{ent:03d}", "period": t, "val": ent * 10.0 + t})
    df = pd.DataFrame(rows)

    sampled_df = cluster_downsample_pandas(df, entity_col="firm_id", sample_rows=100, seed=42)
    counts_per_firm = sampled_df.groupby("firm_id")["period"].count()
    assert (counts_per_firm == 10).all()
    assert len(sampled_df) == 100

    parquet_path = tmp_path / "panel.parquet"
    df.to_parquet(parquet_path, index=False)
    loaded_df, is_sampled, total_rows = load_dataset_memory_safe(
        parquet_path, sample_rows=120, entity_col="firm_id", seed=42
    )
    assert is_sampled is True
    assert total_rows == 500
    assert (loaded_df.groupby("firm_id")["period"].count() == 10).all()


def test_ols_detects_rank_deficiency_and_collinearity():
    rng = np.random.default_rng(7)
    x1 = rng.normal(0, 1, size=80)
    x2 = 2.0 * x1
    y = 3.0 + 1.5 * x1 + rng.normal(0, 0.2, size=80)
    df_collinear = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    res_bad = compute_ols_robust(df_collinear, "y", ["x1", "x2"])
    assert res_bad is not None
    assert res_bad.rank_deficient is True
    assert res_bad.collinearity_warning is not None

    df_clean = pd.DataFrame({"y": y, "x1": x1, "z": rng.normal(0, 1, size=80)})
    res_ok = compute_ols_robust(df_clean, "y", ["x1", "z"])
    assert res_ok is not None
    assert res_ok.rank_deficient is False
    assert res_ok.collinearity_warning is None


def test_staggered_callaway_santanna_did_and_event_study():
    rng = np.random.default_rng(99)
    rows = []
    # Coorte g=3 (20 unità, effetto +2.0), Coorte g=5 (20 unità, effetto +5.0), Controllo (20 unità)
    for u in range(60):
        unit_fe = rng.normal(0, 1.0)
        cohort_g = 3 if u < 20 else (5 if u < 40 else None)
        eff_size = 2.0 if cohort_g == 3 else (5.0 if cohort_g == 5 else 0.0)
        for t in range(1, 8):
            treated_now = int(cohort_g is not None and t >= cohort_g)
            y = 10.0 + unit_fe + 0.4 * t + (eff_size if treated_now else 0.0) + rng.normal(0, 0.2)
            rows.append({"u": u, "t": t, "d": treated_now, "y": y})

    res = compute_cohort_did(pd.DataFrame(rows), "y", "u", "t", "d")
    assert res is not None
    assert res.estimator_variant == "callaway_santanna_staggered"
    assert res.parallel_trends_plausible is True
    assert res.cohort_att_details is not None and len(res.cohort_att_details) > 2
    assert res.event_study is not None and len(res.event_study) >= 5

    # Media ponderata attesa su 5*20 celle con +2.0 e 3*20 celle con +5.0 => (100*2 + 60*5)/160 = 3.125
    assert res.att_estimate == pytest.approx(3.125, abs=0.35)
    # Effetti dinamici post-trattamento e >= 0 devono risultare positivi, pre-trattamento e < -1 prossimi a 0
    post_es = [e for e in res.event_study if e["event_time"] >= 0]
    pre_es = [e for e in res.event_study if e["event_time"] < -1]
    assert all(e["att"] > 1.0 for e in post_es)
    assert all(abs(e["att"]) < 0.5 for e in pre_es)


def test_quality_gate_negation_awareness_and_technical_backticks():
    issues_neg = verify_markdown_text(
        "L'associazione osservata non dimostra che lo sconto causi direttamente la riduzione di margine.",
        where="summary",
    )
    assert not any(i["rule"] == "causal_overclaim" for i in issues_neg)

    # Profilo tecnico ammette nomi colonna in snake_case dentro backtick, executive li blocca
    spec_tech = DeliverableSpec(
        title="Audit integrità schema",
        audience_profile=AudienceProfile.TECHNICAL_OPERATIVE,
        analysis_objective=AnalysisObjective.DESCRIPTIVE,
        sections=[
            DeliverableSection(
                heading="Verifica copertura colonne",
                paragraphs=[
                    "La metrica `discount_rate` non stima alcun effetto causale e presenta 0% valori mancanti."
                ],
            )
        ],
    )
    gate_tech = verify_deliverable_spec(spec_tech)
    assert gate_tech["passed"] is True, gate_tech["issues"]

    spec_exec = DeliverableSpec(
        title="Audit margini operativi",
        audience_profile=AudienceProfile.EXECUTIVE,
        sections=[
            DeliverableSection(
                heading="Verifica copertura",
                paragraphs=["La colonna `discount_rate` mostra variazione contenuta."],
            )
        ],
    )
    gate_exec = verify_deliverable_spec(spec_exec)
    assert gate_exec["passed"] is False
    assert any(i["rule"] == "raw_identifier" for i in gate_exec["issues"])


def test_dossier_sha256_cache_roundtrip_and_cli_cache_hit(tmp_path: Path, monkeypatch, capsys):
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr("worker.cache.DEFAULT_CACHE_DIR", cache_dir)

    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame({
        "segment": ["A", "B", "A", "B"] * 10,
        "revenue": np.linspace(100.0, 500.0, 40),
        "discount": np.linspace(0.05, 0.25, 40),
    })
    df.to_csv(csv_path, index=False)

    out1 = tmp_path / "d1.json"
    out2 = tmp_path / "d2.json"

    ret1 = factory_cli.main(["compute", str(csv_path), "--module", "none", "--use-cache", "--out", str(out1)])
    assert ret1 == 0
    payload1 = json.loads(capsys.readouterr().out)
    assert payload1["cache_hit"] is False

    ret2 = factory_cli.main(["compute", str(csv_path), "--module", "none", "--use-cache", "--out", str(out2)])
    assert ret2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["cache_hit"] is True
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")

    key = build_dossier_cache_key(csv_path, {"test": 1})
    loaded = load_cached_dossier(key, cache_dir=cache_dir)
    assert loaded is None
    from worker.contracts import EconometricDossier
    dossier_obj = EconometricDossier.model_validate_json(out1.read_text(encoding="utf-8"))
    save_cached_dossier(dossier_obj, key, cache_dir=cache_dir)
    assert load_cached_dossier(key, cache_dir=cache_dir) is not None


def test_api_analyze_sync_endpoint():
    client = TestClient(app)
    resp = client.post(
        "/api/v1/analyze-sync",
        json={
            "csv_path": "data/sample_sales.csv",
            "objective": "Verify margin drivers in sync mode",
            "dry_run": True,
            "async_mode": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["pdf_path"] is not None
    assert Path(data["pdf_path"]).exists()


def test_pdf_compiler_playwright_fallback_invoked_when_no_binary(tmp_path: Path, monkeypatch):
    html_file = tmp_path / "report.html"
    pdf_file = tmp_path / "report.pdf"
    html_file.write_text("<html><body><h1>Test</h1></body></html>", encoding="utf-8")

    called = {"playwright": False}

    def fake_pw(h_path: Path, p_path: Path) -> bool:
        called["playwright"] = True
        p_path.write_bytes(b"%PDF-1.4 dummy content")
        return True

    monkeypatch.setattr(pdf_compiler, "find_headless_browser", lambda: None)
    monkeypatch.setattr(pdf_compiler, "_compile_pdf_playwright", fake_pw)

    ok = pdf_compiler.compile_pdf(html_file, pdf_file)
    assert ok is True
    assert called["playwright"] is True
    assert pdf_file.exists()


def test_pdf_compiler_injects_container_flags_when_in_docker(tmp_path: Path, monkeypatch):
    html_file = tmp_path / "report.html"
    pdf_file = tmp_path / "report.pdf"
    html_file.write_text("<html><body><h1>Container</h1></body></html>", encoding="utf-8")

    monkeypatch.setenv("DATA_FACTORY_CONTAINER", "1")
    captured_cmds = []

    def fake_run(cmd, **kwargs):
        captured_cmds.append(cmd)
        pdf_file.write_bytes(b"%PDF-1.4 mock")
        class Result:
            returncode = 0
            stderr = ""
        return Result()

    monkeypatch.setattr(pdf_compiler, "find_headless_browser", lambda: Path("/usr/bin/chromium"))
    monkeypatch.setattr(pdf_compiler.subprocess, "run", fake_run)

    ok = pdf_compiler.compile_pdf(html_file, pdf_file)
    assert ok is True
    assert len(captured_cmds) == 1
    assert "--no-sandbox" in captured_cmds[0]
    assert "--disable-dev-shm-usage" in captured_cmds[0]

