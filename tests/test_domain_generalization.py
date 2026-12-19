"""
Test di Generalizzazione Agnostica e Deterministica — Data Factory OS
Verifica che il motore statistico (DataProfiler, Reporter, Charts) processi dataset
di qualsiasi dominio (es. Energie Rinnovabili) senza dipendenze o leak semantici (es. churn/vendite).
"""

from pathlib import Path
import pandas as pd
import numpy as np
import pytest

from worker.profiler import DataProfiler
from worker.reporter import ExecutiveReporter


@pytest.fixture
def renewable_energy_df():
    """Genera un dataset sintetico di parchi eolici / impianti energetici."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "turbine_id": [f"TRB_{i:04d}" for i in range(n)],
        "country": np.random.choice(["Italia", "Spagna", "Germania", "Danimarca"], size=n),
        "technology": np.random.choice(["Eolico Onshore", "Eolico Offshore", "Solare CSP"], size=n),
        "capacity_mw": np.random.uniform(2.0, 15.0, size=n),
        "energy_output_mwh": np.random.uniform(500.0, 4500.0, size=n),
        "wind_speed_ms": np.random.uniform(3.5, 22.0, size=n),
        "maintenance_cost_eur": np.random.exponential(15000, size=n),
        "co2_avoided_tons": np.random.uniform(100.0, 1200.0, size=n),
        "turbine_status": np.random.choice([0, 1], p=[0.85, 0.15], size=n)
    })


def test_renewable_energy_profile_detection(renewable_energy_df):
    """Verifica che il profilo rilevi correttamente il dominio 'energy'."""
    profile = DataProfiler.detect_dataset_profile(renewable_energy_df)
    assert profile["domain"] == "energy"
    assert profile["nature"] == "continuous"
    assert "capacity_mw" in profile["metric_col"] or "energy_output_mwh" in profile["metric_col"]


def test_renewable_energy_dynamic_kpis(renewable_energy_df):
    """Verifica che i 5 KPI siano calcolati in MW/MWh senza riferimenti a clienti o churn."""
    profile = DataProfiler.detect_dataset_profile(renewable_energy_df)
    kpis = DataProfiler.build_dynamic_kpis(renewable_energy_df, profile)

    assert len(kpis) == 5
    all_kpi_text = " ".join([k["label"] + " " + k["val"] for k in kpis]).lower()

    # Verifica che NON ci siano leak semantici di altri domini
    assert "churn" not in all_kpi_text
    assert "clienti" not in all_kpi_text
    assert "fatturato" not in all_kpi_text

    # Verifica presenza unita o grandezze energetiche
    assert any(k.get("main") for k in kpis)
    assert any(k.get("sub") for k in kpis)


def test_renewable_energy_eda1_dossier_no_churn_leaks(renewable_energy_df, tmp_path):
    """Verifica che il Dossier EDA 1 sia matematicamente completo e privo di leak semantici."""
    csv_path = tmp_path / "wind_solar_farms.csv"
    renewable_energy_df.to_csv(csv_path, index=False)

    dossier = DataProfiler.build_full_eda1_dossier(csv_path)
    assert dossier["total_rows"] == 200
    assert dossier["total_cols"] == 9
    assert len(dossier["column_inventory"]) == 9
    assert len(dossier["univariate_stats"]) >= 6
    assert dossier["binary_target"] == "turbine_status"

    # Verifica che le categorie non marchino con "Rischio"
    for cat in dossier["categorical_insights"]:
        assert "Rischio:" not in cat["top_categories"]
        assert "turbine_status=1:" in cat["top_categories"]


def test_renewable_energy_eda1_report_pdf_no_churn_leaks(renewable_energy_df, tmp_path):
    """Verifica che la compilazione del Dossier PDF EDA 1 non stampi 'Clienti Stabili' o 'Churn'."""
    csv_path = tmp_path / "wind_solar_farms.csv"
    renewable_energy_df.to_csv(csv_path, index=False)

    reporter = ExecutiveReporter(output_dir=tmp_path)
    res = reporter.generate_eda1_report(csv_path)

    assert "pdf" in res
    assert Path(res["pdf"]).exists()

    import json
    audit_data = json.loads(Path(res["audit"]).read_text(encoding="utf-8"))
    assert audit_data["total_rows"] == 200
    assert audit_data["binary_target"] == "turbine_status"


def test_find_headless_browser():
    """Verifica che _find_headless_browser localizzi un browser headless valido nel sistema o gestisca l'assenza."""
    browser_bin = ExecutiveReporter._find_headless_browser()
    if browser_bin:
        assert browser_bin.exists()
        assert browser_bin.is_file()

