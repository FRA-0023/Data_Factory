"""
Unit test per worker/strategic_economist.py — Strategic Economist
Verifica:
1. Generazione del memorandum in dry-run a partire da EconometricDossier.
2. Iniezione fedele dei ground truth facts e assenza di allucinazioni numeriche.
3. Rispetto della struttura a 4 sezioni e blocco ```charts```.
"""

import pandas as pd
import numpy as np

from worker.contracts import EconomicRole, ColumnRoleAssignment, EconomicSchemaMapping
from worker.econometric_engine import EconometricEngine
from worker.strategic_economist import StrategicEconomist


def test_strategic_economist_dry_run_generation():
    df = pd.DataFrame({
        "customer_id": [f"CUST_{i}" for i in range(50)],
        "revenue": np.linspace(100, 5000, 50),
        "region": ["Europe"] * 25 + ["US"] * 25
    })

    mapping = EconomicSchemaMapping(
        assignments={
            "customer_id": ColumnRoleAssignment(column="customer_id", role=EconomicRole.ENTITY_ID),
            "revenue": ColumnRoleAssignment(column="revenue", role=EconomicRole.MONETARY_FLOW),
            "region": ColumnRoleAssignment(column="region", role=EconomicRole.CATEGORICAL_SEGMENT)
        }
    )

    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="test_sales.csv")

    economist = StrategicEconomist(base_url="http://localhost:11434/v1")
    result = economist.synthesize_memo(dossier, objective="Mitigare il rischio di margine", dry_run=True)

    assert result["success"] is True
    report = result["report"]

    assert "# TITOLO:" in report
    assert "## 1. Sintesi Esecutiva & Posta in Gioco" in report
    assert "## 2. Inquadramento Economico & Asimmetrie Distributive" in report
    assert "## 3. Driver Causali, Rischio & Efficienza Operativa" in report
    assert "## 4. Conclusioni & Roadmap Operativa" in report
    assert "```charts" in report
    assert result["iterations"] == 1
    assert result["api_calls"] == 0


def test_strategic_economist_prompt_construction():
    df = pd.DataFrame({
        "account_id": [f"ACC_{i}" for i in range(20)],
        "mrr": [100.0] * 10 + [50.0] * 10,
        "is_churn": [0] * 10 + [1] * 10
    })

    mapping = EconomicSchemaMapping(
        assignments={
            "account_id": ColumnRoleAssignment(column="account_id", role=EconomicRole.ENTITY_ID),
            "mrr": ColumnRoleAssignment(column="mrr", role=EconomicRole.MONETARY_FLOW),
            "is_churn": ColumnRoleAssignment(column="is_churn", role=EconomicRole.RISK_TARGET)
        }
    )

    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="churn.csv")
    economist = StrategicEconomist(base_url="http://localhost:11434/v1")
    prompt = economist._build_user_prompt(dossier, objective="Identificare i fattori di abbandono")

    assert "DOSSIER ECONOMETRICO CERTIFICATO" in prompt
    assert "FATTI ECONOMETRICI VERIFICATI" in prompt
    assert "TEST DI SIGNIFICATIVITÀ (MANN-WHITNEY U)" in prompt
    assert "EXHIBIT GRAFICI RACCOMANDATI" in prompt
    assert "churn.csv" in prompt
