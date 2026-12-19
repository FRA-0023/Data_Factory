"""
Unit test per worker/taxonomy.py — Tassonomia Economica & Semantic Schema Mapper
Verifica:
1. Riconoscimento temporale eterogeneo (YEAR, Time, 04/09/2026, 2026-09-04).
2. Riconoscimento flussi monetari e volumi.
3. Riconoscimento target di rischio binari e multiclasse.
4. Funzionamento corretto di SemanticLedger (store, retrieve, persistenza).
"""

import tempfile
from pathlib import Path
import pandas as pd

from worker.contracts import EconomicRole
from worker.taxonomy import SemanticLedger, SemanticSchemaMapper


def test_semantic_ledger_lifecycle():
    with tempfile.TemporaryDirectory() as tmp_dir:
        ledger_path = Path(tmp_dir) / "test_ledger.json"
        ledger = SemanticLedger(ledger_path)

        assert ledger.get("Time") is None

        ledger.store("Time", EconomicRole.TIME_INDEX)
        ledger.store("ricavi_netti", EconomicRole.MONETARY_FLOW)

        # Rilettura immediata
        assert ledger.get("Time") == EconomicRole.TIME_INDEX
        assert ledger.get("time") == EconomicRole.TIME_INDEX  # normalizzazione case-insensitive
        assert ledger.get("ricavi_netti") == EconomicRole.MONETARY_FLOW

        # Riapertura nuova istanza per testare la persistenza su disco
        new_ledger = SemanticLedger(ledger_path)
        assert new_ledger.get("Time") == EconomicRole.TIME_INDEX
        assert new_ledger.get("ricavi_netti") == EconomicRole.MONETARY_FLOW


def test_temporal_heterogeneity_introspection():
    mapper = SemanticSchemaMapper(ledger=SemanticLedger(Path(tempfile.mktemp())))

    df = pd.DataFrame({
        "data_europea": ["04/09/2026", "05/09/2026", "06/09/2026", "07/09/2026"],
        "data_iso": ["2026-09-04", "2026-09-05", "2026-09-06", "2026-09-07"],
        "YEAR": [2020, 2021, 2022, 2023],
        "anno_solare": [2018, 2019, 2020, 2021],
        "fatturato_eur": [10500.5, 12300.0, 9800.2, 14500.0],
        "pezzi_venduti": [150, 180, 140, 210],
        "churn_risk": [0, 1, 0, 1],
        "customer_id": ["CUST_001", "CUST_002", "CUST_003", "CUST_004"]
    })

    mapping = mapper.map_dataframe(df)

    assert mapping.assignments["data_europea"].role == EconomicRole.TIME_INDEX
    assert mapping.assignments["data_iso"].role == EconomicRole.TIME_INDEX
    assert mapping.assignments["YEAR"].role == EconomicRole.TIME_INDEX
    assert mapping.assignments["anno_solare"].role == EconomicRole.TIME_INDEX
    assert mapping.assignments["fatturato_eur"].role == EconomicRole.MONETARY_FLOW
    assert mapping.assignments["pezzi_venduti"].role == EconomicRole.VOLUME_EXPOSURE
    assert mapping.assignments["churn_risk"].role == EconomicRole.RISK_TARGET
    assert mapping.assignments["customer_id"].role == EconomicRole.ENTITY_ID

    assert mapping.time_col in ["data_europea", "data_iso", "YEAR", "anno_solare"]
    assert mapping.target_col == "churn_risk"
    assert mapping.entity_col == "customer_id"


def test_economic_ratio_and_multiclass():
    mapper = SemanticSchemaMapper(ledger=SemanticLedger(Path(tempfile.mktemp())))

    df = pd.DataFrame({
        "credit_rating": ["A", "B", "A", "C", "D", "B"],
        "inflation_rate": [2.1, 2.5, 1.8, 3.2, 4.0, 2.9],
        "profit_margin_pct": [15.2, 12.0, 18.5, 9.4, 6.1, 14.2],
        "sector": ["Tech", "Finance", "Tech", "Energy", "Retail", "Finance"],
        "country": ["Italy", "Germany", "France", "Spain", "Italy", "Germany"]
    })

    mapping = mapper.map_dataframe(df)

    assert mapping.assignments["credit_rating"].role == EconomicRole.RISK_TARGET
    assert mapping.assignments["inflation_rate"].role == EconomicRole.ECONOMIC_RATIO
    assert mapping.assignments["profit_margin_pct"].role == EconomicRole.ECONOMIC_RATIO
    assert mapping.assignments["sector"].role == EconomicRole.CATEGORICAL_SEGMENT
    assert mapping.assignments["country"].role == EconomicRole.ENTITY_ID
