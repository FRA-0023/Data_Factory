"""
Unit Tests for DataProfiler (worker/profiler.py) — Data Factory OS
Verifica deterministica di:
1. inspect_hygiene (EDA 1 Pre-Pulizia e anomalie).
2. classify_columns (ruoli funzionali, protezione anti-false positive per lettere brevi).
3. detect_dataset_profile (riconoscimento domini: predictive_risk, sales, energy, panel, multiclass, binary, audit).
4. build_dynamic_kpis (calcolo metriche esecutive ed igiene econometrica).
"""

import pandas as pd
import numpy as np

from worker.profiler import DataProfiler


def test_classify_columns_roles():
    df = pd.DataFrame({
        "customer_id": [1, 2, 3],
        "created_at": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "churn_risk": [0, 1, 0],
        "predicted_probability": [0.12, 0.85, 0.23],
        "monthly_spend": [45.5, 120.0, 60.0],
        "support_tickets": [0, 3, 1],
        "age": [25, 45, 32],
        "notes": ["ok", "call", "none"]
    })

    roles = DataProfiler.classify_columns(df)
    assert "customer_id" in roles["temporal_and_index"]
    assert "created_at" in roles["temporal_and_index"]
    assert "churn_risk" in roles["target_and_risk"]
    assert "predicted_probability" in roles["target_and_risk"]
    assert "monthly_spend" in roles["financial_value"]
    assert "support_tickets" in roles["operational_friction"]
    assert "age" in roles["demographic_population"]
    assert "notes" in roles["other"]

    # Verifica anti-false positive: 'monthly_spend' non deve finire in target_and_risk solo per la lettera 'y'
    assert "monthly_spend" not in roles["target_and_risk"]


def test_inspect_hygiene_clean_dataset():
    df = pd.DataFrame({
        "account_id": [101, 102, 103],
        "revenue": [100.0, 250.0, 400.0],
        "region": ["Nord", "Centro", "Sud"]
    })
    hygiene = DataProfiler.inspect_hygiene(df)
    assert hygiene["success"] is True
    assert hygiene["is_pre_cleaned"] is True
    assert len(hygiene["column_issues"]) == 0
    assert len(hygiene["type_anomalies"]) == 0
    assert len(hygiene["sentinel_issues"]) == 0
    assert "VERIFICATO PULITO" in hygiene["eda1_summary"]


def test_inspect_hygiene_dirty_dataset():
    df = pd.DataFrame({
        " customer_id ": ["1", "2", "3"],
        "date_str": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "amount_dirty": ["€ 100,50", "€ 200,00", "-999"]
    })
    hygiene = DataProfiler.inspect_hygiene(df)
    assert hygiene["success"] is True
    assert hygiene["is_pre_cleaned"] is False
    assert any("Spazi bianchi" in issue for issue in hygiene["column_issues"])
    assert any("DATA" in anomaly for anomaly in hygiene["type_anomalies"])
    assert any("-999" in issue for issue in hygiene["sentinel_issues"])
    assert "ATTENZIONE: Anomalie rilevate" in hygiene["eda1_summary"]


def test_detect_dataset_profile_predictive_risk():
    df = pd.DataFrame({
        "id": range(100),
        "predicted_probability": np.random.uniform(0, 1, 100),
        "predicted_class": np.random.choice([0, 1], 100),
        "monthly_spend": np.random.uniform(20, 200, 100),
        "support_tickets": np.random.randint(0, 5, 100),
        "campaign_type": np.random.choice(["Email", "Social", "Display"], 100)
    })
    profile = DataProfiler.detect_dataset_profile(df)
    assert profile["domain"] == "predictive_risk"
    assert profile["risk_metric"] == "predicted_probability"
    assert profile["risk_class"] == "predicted_class"
    assert profile["metric_col"] == "monthly_spend"
    assert profile["friction_metric"] == "support_tickets"
    assert profile["group_col"] == "campaign_type"


def test_build_dynamic_kpis_predictive_risk():
    df = pd.DataFrame({
        "predicted_class": [1, 1, 0, 0],
        "predicted_probability": [0.8, 0.9, 0.1, 0.2],
        "monthly_spend": [100.0, 200.0, 50.0, 50.0],
        "support_tickets": [4, 2, 0, 1]
    })
    profile = DataProfiler.detect_dataset_profile(df)
    kpis = DataProfiler.build_dynamic_kpis(df, profile)

    kpi_dict = {k["label"]: k["val"] for k in kpis}
    assert "Account monitorati" in kpi_dict
    assert kpi_dict["Account monitorati"] == "4"
    assert "50,0%" in kpi_dict["Tasso di churn stimato"]
    assert "300,0" in kpi_dict["Spesa mensile a rischio"]
    assert "150,0" in kpi_dict["Spesa media account a rischio"]  # (100+200)/2
    assert "3,0 medi" in kpi_dict["Driver support tickets"]      # (4+2)/2


def test_detect_dataset_profile_sales():
    df = pd.DataFrame({
        "revenue": [100.0, 200.0, 300.0],
        "customer_segment": ["Enterprise", "SMB", "Consumer"]
    })
    profile = DataProfiler.detect_dataset_profile(df)
    assert profile["domain"] == "sales"
    assert profile["metric_col"] == "revenue"
    assert profile["group_col"] == "customer_segment"


def test_detect_dataset_profile_multiclass():
    df = pd.DataFrame({
        "category": ["A", "A", "B", "C", "A", "B"]
    })
    profile = DataProfiler.detect_dataset_profile(df)
    assert profile["domain"] == "multiclass"
    kpis = DataProfiler.build_dynamic_kpis(df, profile)
    labels = [k["label"] for k in kpis]
    assert "Indice concentrazione (HHI)" in labels
    assert "Classe modale" in labels


def test_detect_dataset_profile_binary():
    df = pd.DataFrame({
        "status": [1, 0, 1, 1, 0]
    })
    profile = DataProfiler.detect_dataset_profile(df)
    assert profile["domain"] == "binary"
    kpis = DataProfiler.build_dynamic_kpis(df, profile)
    labels = [k["label"] for k in kpis]
    assert "Sbilanciamento classi" in labels


def test_build_full_eda1_dossier():
    df = pd.DataFrame({
        "customer_id": [1, 2, 3, 4],
        "age": [20, 30, 40, 50],
        "monthly_spend": [50.0, 100.0, 150.0, 200.0],
        "campaign_type": ["Email", "Social", "Email", "Social"],
        "predicted_class": [0, 0, 1, 1],
        "predicted_probability": [0.1, 0.2, 0.8, 0.9]
    })
    dossier = DataProfiler.build_full_eda1_dossier(df)
    assert dossier["total_rows"] == 4
    assert dossier["total_cols"] == 6
    assert len(dossier["column_inventory"]) == 6
    assert any(c["name"] == "predicted_probability" and c["role"] == "Target / Rischio" for c in dossier["column_inventory"])
    assert any(c["name"] == "monthly_spend" and c["role"] == "Finanziario / Valore" for c in dossier["column_inventory"])
    assert any(c["name"] == "customer_id" and c["role"] == "Temporale / ID" for c in dossier["column_inventory"])

    # Statistiche univariate
    assert len(dossier["univariate_stats"]) >= 4
    spend_stat = next(s for s in dossier["univariate_stats"] if s["column"] == "monthly_spend")
    assert spend_stat["mean"] == 125.0
    assert spend_stat["median"] == 125.0

    # Correlazioni
    assert len(dossier["target_correlations"]) > 0

    # Due popolazioni
    assert len(dossier["two_population_comparison"]) > 0
    spend_comp = next(p for p in dossier["two_population_comparison"] if p["feature"] == "monthly_spend")
    assert spend_comp["class_0_mean"] == 75.0
    assert spend_comp["class_1_mean"] == 175.0
    assert spend_comp["delta_mean_pct"] > 0

    # Prescrizioni
    assert len(dossier["prescriptions"]) > 0


def test_generate_eda1_report(tmp_path):
    from worker.reporter import ExecutiveReporter
    df = pd.DataFrame({
        "id": range(20),
        "spend": np.random.uniform(10, 100, 20),
        "target": np.random.choice([0, 1], 20)
    })
    csv_path = tmp_path / "test_eda1.csv"
    df.to_csv(csv_path, index=False)

    reporter = ExecutiveReporter(output_dir=tmp_path)
    res = reporter.generate_eda1_report(csv_path)
    assert res["audit"].exists()
    assert "column_inventory" in res["dossier"]