"""
# Test suite for multi-format tabular ingestion and bilingual (IT/EN) infrastructure
# Valida la resilienza a schemi inattesi, downsampling per file voluminosi e output bilingue.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from starlette.testclient import TestClient

# Inserimento root nel path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from worker.reader import (
    load_dataset_memory_safe,
    inspect_schema_fast,
    get_dataset_loader_snippet,
    get_supported_extensions,
    is_supported_dataset
)
from worker.i18n import (
    get_locale,
    detect_language,
    load_prompt,
    format_number
)
from worker.contracts import EconomicRole
from worker.taxonomy import SemanticSchemaMapper
from worker.econometric_engine import EconometricEngine
from worker.charts import ChartToolkit
from worker.run_analyst import run_mock_simulation
from worker.api import app


def test_supported_extensions():
    # Verify supported tabular format extensions
    exts = get_supported_extensions()
    assert ".csv" in exts
    assert ".parquet" in exts
    assert ".dta" in exts
    assert ".xlsx" in exts
    assert ".feather" in exts
    assert is_supported_dataset("file.parquet")
    assert is_supported_dataset("file.dta")
    assert is_supported_dataset("file.xlsx")
    assert not is_supported_dataset("file.pdf")


def test_universal_reader_and_schema(tmp_path):
    # Synthetic multi-format dataset generation
    df_orig = pd.DataFrame({
        "id_code": [f"ID_{i:04d}" for i in range(100)],
        "metric_x": np.random.normal(50, 10, 100),
        "category_k": np.random.choice(["GroupA", "GroupB", "GroupC"], 100)
    })

    # 1. CSV & TSV
    csv_file = tmp_path / "test_data.csv"
    tsv_file = tmp_path / "test_data.tsv"
    df_orig.to_csv(csv_file, index=False)
    df_orig.to_csv(tsv_file, sep="\t", index=False)

    df_csv, sampled_c, tot_c = load_dataset_memory_safe(csv_file)
    assert len(df_csv) == 100
    assert not sampled_c

    meta_csv = inspect_schema_fast(csv_file)
    assert meta_csv["format"] == "csv"
    assert "metric_x" in meta_csv["columns"]

    # 2. Parquet
    pq_file = tmp_path / "test_data.parquet"
    df_orig.to_parquet(pq_file, index=False)
    df_pq, sampled_p, tot_p = load_dataset_memory_safe(pq_file)
    assert len(df_pq) == 100
    meta_pq = inspect_schema_fast(pq_file)
    assert meta_pq["format"] == "parquet"
    assert "id_code" in meta_pq["columns"]

    # 3. Feather
    feather_file = tmp_path / "test_data.feather"
    df_orig.to_feather(feather_file)
    df_fea, _, _ = load_dataset_memory_safe(feather_file)
    assert len(df_fea) == 100
    meta_fea = inspect_schema_fast(feather_file)
    assert meta_fea["format"] == "arrow_feather"

    # 4. Excel
    xlsx_file = tmp_path / "test_data.xlsx"
    df_orig.to_excel(xlsx_file, index=False)
    df_xl, _, _ = load_dataset_memory_safe(xlsx_file)
    assert len(df_xl) == 100
    meta_xl = inspect_schema_fast(xlsx_file)
    assert meta_xl["format"] == "excel"

    # 5. Stata (.dta) tramite pyreadstat
    dta_file = tmp_path / "test_data.dta"
    import pyreadstat
    pyreadstat.write_dta(df_orig, dta_file)
    df_dta, _, tot_dta = load_dataset_memory_safe(dta_file)
    assert len(df_dta) == 100
    meta_dta = inspect_schema_fast(dta_file)
    assert meta_dta["format"] == "stata_dta"


def test_loader_snippets():
    # Deterministic code snippets for sandbox execution
    snip_pq = get_dataset_loader_snippet("data/sample.parquet", "df")
    assert "read_parquet" in snip_pq

    snip_dta = get_dataset_loader_snippet("data/panel.dta", "df")
    assert "read_stata" in snip_dta

    snip_xl = get_dataset_loader_snippet("data/sales.xlsx", "df")
    assert "read_excel" in snip_xl

    snip_csv = get_dataset_loader_snippet("data/report.csv", "df")
    assert "read_csv" in snip_csv


def test_i18n_engine():
    # LINGUA: Test vocabolari e detection
    loc_it = get_locale("it")
    loc_en = get_locale("en")
    assert "memo_preheader" in loc_it
    assert "memo_preheader" in loc_en
    assert loc_it["memo_preheader"] == "Memorandum strategico direzionale"
    assert loc_en["memo_preheader"] == "Strategic Executive Memorandum"

    # Detection automatica
    assert detect_language("Quantifica il rischio di churn e perdita margine") == "it"
    assert detect_language("Analyze revenue attrition and optimize customer lifetime value") == "en"
    assert detect_language("Dataset sconosciuto", explicit_lang="en") == "en"
    assert detect_language("Unknown dataset", explicit_lang="it") == "it"

    # Caricamento prompt esternalizzati
    prompt_it = load_prompt("strategic_economist", "it")
    prompt_en = load_prompt("strategic_economist", "en")
    assert "Senior Quantitative Advisor" in prompt_it
    assert "Senior Quantitative Advisor" in prompt_en
    assert "Dossier Econometrico" in prompt_it
    assert "Econometric Dossier" in prompt_en

    # Formattazione numerica
    assert format_number(1250000.5, decimals=2, lang="it") == "1.250.000,50"
    assert format_number(1250000.5, decimals=2, lang="en") == "1,250,000.50"


def test_taxonomy_unexpected_variables():
    # STATISTICA: Resilienza a nomi colonna esotici e non censiti da keyword rules
    df_unmapped = pd.DataFrame({
        "var_hash": [f"hash_{np.random.randint(1000, 9999)}_{i}" for i in range(200)],
        "alpha_cont": np.random.exponential(1.5, 200),
        "binary_flag": np.random.choice([0, 1], 200),
        "free_text": ["This is a descriptive free text comment entry for test" for _ in range(200)],
        "discrete_k": np.random.randint(1, 6, 200)
    })

    mapper = SemanticSchemaMapper()
    mapping = mapper.map_dataframe(df_unmapped, enable_ledger=False)

    assert mapping.assignments["var_hash"].role == EconomicRole.ENTITY_ID
    assert mapping.assignments["alpha_cont"].role in [EconomicRole.MONETARY_FLOW, EconomicRole.ECONOMIC_RATIO]
    assert mapping.assignments["binary_flag"].role == EconomicRole.RISK_TARGET
    assert mapping.assignments["free_text"].role == EconomicRole.METADATA_OR_NOISE


def test_econometric_engine_fallback():
    # Fallback econometric KPI computation on non-standard schemas
    df_generic = pd.DataFrame({
        "metric_alpha": np.random.normal(100, 25, 300),
        "metric_beta": np.random.exponential(10, 300),
        "group_z": np.random.choice(["X", "Y", "Z"], 300)
    })
    mapper = SemanticSchemaMapper()
    mapping = mapper.map_dataframe(df_generic, enable_ledger=False)
    dossier = EconometricEngine.compute_dossier(df_generic, mapping)

    assert len(dossier.kpis) >= 4
    for kpi in dossier.kpis:
        assert kpi.label is not None
        assert kpi.value is not None


def test_charts_subsampling_guard():
    # Guard for scatter and regression plots on large datasets (>50k rows)
    df_large = pd.DataFrame({
        "metric_1": np.random.normal(10, 2, 60_000),
        "metric_2": np.random.normal(50, 15, 60_000)
    })
    toolkit = ChartToolkit()
    # Esegue senza crash e senza memory thrashing
    chart_res = toolkit.plot_bivariate_scatter_regression(
        df_large,
        x_col="metric_1",
        y_col="metric_2",
        title="Test Regression Subsampled"
    )
    assert "chart" in chart_res
    assert len(chart_res["chart"]) > 100


def test_mock_simulation_english_execution(tmp_path):
    # E2E: Validazione simulazione e generazione deliverable in lingua inglese
    df_sales = pd.DataFrame({
        "account_id": [f"ACC_{i}" for i in range(500)],
        "predicted_class": np.random.choice([0, 1], 500, p=[0.7, 0.3]),
        "monthly_spend": np.random.uniform(20, 200, 500),
        "last_campaign_days": np.random.randint(1, 150, 500),
        "support_tickets": np.random.choice([0, 1, 2, 3, 4], 500, p=[0.5, 0.25, 0.15, 0.07, 0.03])
    })
    dataset_file = tmp_path / "mock_churn.parquet"
    df_sales.to_parquet(dataset_file, index=False)

    report_files = run_mock_simulation(
        csv_path=dataset_file,
        objective="Analyze churn risk and customer retention drivers",
        author="Test Analyst",
        lang="en"
    )

    pdf_path = report_files.get("pdf")
    audit_path = report_files.get("audit")

    assert pdf_path is not None
    assert Path(pdf_path).exists()
    assert audit_path is not None
    assert Path(audit_path).exists()


def test_api_multiformat_and_i18n(tmp_path, monkeypatch):
    # API: Test chiamata HTTP con dataset Parquet e opzione lingua
    monkeypatch.setenv("DATA_FACTORY_ALLOWED_DATA_DIRS", str(tmp_path))
    df_sample = pd.DataFrame({
        "customer_id": [f"C_{i}" for i in range(100)],
        "predicted_class": np.random.choice([0, 1], 100),
        "monthly_spend": np.random.uniform(50, 150, 100),
        "last_campaign_days": np.random.randint(10, 80, 100),
        "support_tickets": np.random.choice([0, 1, 2], 100)
    })
    pq_path = tmp_path / "api_test.parquet"
    df_sample.to_parquet(pq_path, index=False)

    client = TestClient(app)
    response = client.post(
        "/api/v1/analyze",
        json={
            "csv_path": str(pq_path),
            "objective": "Identify high-risk accounts and revenue attrition drivers",
            "dry_run": True,
            "lang": "en"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert data["lang"] == "en"
    assert data["pdf_path"] is not None
    assert Path(data["pdf_path"]).exists()
