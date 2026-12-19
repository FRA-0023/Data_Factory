"""
Unit test per worker/econometric_engine.py — Econometric Engine Deterministico
Verifica:
1. Calcolo statistiche univariate e distorsione di scala media/mediana.
2. Calcolo indice HHI e quota Pareto 20%.
3. Esecuzione test non parametrico Mann-Whitney U e p-value.
4. Generazione completa del contratto immutabile EconometricDossier.
"""

import pandas as pd
import numpy as np

from worker.contracts import EconomicRole, ColumnRoleAssignment, EconomicSchemaMapping, EconometricDossier
from worker.econometric_engine import EconometricEngine


def test_econometric_engine_univariate_and_concentration():
    # Creiamo un dataset micro-commerciale sintetico
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "customer_id": [f"CUST_{i:03d}" for i in range(n)],
        "revenue": np.random.exponential(scale=1000, size=n),
        "units": np.random.poisson(lam=10, size=n),
        "discount_pct": np.random.uniform(5, 30, size=n),
        "region": np.random.choice(["North", "South", "East", "West"], size=n)
    })

    mapping = EconomicSchemaMapping(
        assignments={
            "customer_id": ColumnRoleAssignment(column="customer_id", role=EconomicRole.ENTITY_ID),
            "revenue": ColumnRoleAssignment(column="revenue", role=EconomicRole.MONETARY_FLOW),
            "units": ColumnRoleAssignment(column="units", role=EconomicRole.VOLUME_EXPOSURE),
            "discount_pct": ColumnRoleAssignment(column="discount_pct", role=EconomicRole.ECONOMIC_RATIO),
            "region": ColumnRoleAssignment(column="region", role=EconomicRole.CATEGORICAL_SEGMENT)
        }
    )

    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="synthetic_sales.csv")

    assert isinstance(dossier, EconometricDossier)
    assert dossier.total_rows == n
    assert dossier.total_cols == 5
    assert dossier.domain_archetype == "micro_commercial"

    # Verifica statistiche univariate
    assert "revenue" in dossier.univariate_stats
    u_rev = dossier.univariate_stats["revenue"]
    assert u_rev.mean > 0
    assert u_rev.median > 0
    assert u_rev.iqr > 0

    # Verifica concentrazione
    assert dossier.concentration is not None
    assert dossier.concentration.hhi_index > 0
    assert 0 <= dossier.concentration.top_20_pct_share_pareto <= 100

    # Verifica KPI generati
    assert len(dossier.kpis) >= 4

    # Verifica facts ground truth
    assert len(dossier.ground_truth_facts) >= 3


def test_econometric_engine_hypothesis_testing_churn():
    # Dataset con target binario
    np.random.seed(42)
    n = 120
    target = np.array([0] * 70 + [1] * 50)
    # Feature con divergenza reale tra le due popolazioni
    spend = np.concatenate([np.random.normal(150, 20, 70), np.random.normal(80, 15, 50)])

    df = pd.DataFrame({
        "account_id": [f"ACC_{i}" for i in range(n)],
        "monthly_spend": spend,
        "is_churn": target
    })

    mapping = EconomicSchemaMapping(
        assignments={
            "account_id": ColumnRoleAssignment(column="account_id", role=EconomicRole.ENTITY_ID),
            "monthly_spend": ColumnRoleAssignment(column="monthly_spend", role=EconomicRole.MONETARY_FLOW),
            "is_churn": ColumnRoleAssignment(column="is_churn", role=EconomicRole.RISK_TARGET)
        }
    )

    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="churn_data.csv")

    assert dossier.domain_archetype == "risk_credit"
    assert len(dossier.hypothesis_tests) == 1

    ht = dossier.hypothesis_tests[0]
    assert ht.feature == "monthly_spend"
    assert ht.p_value < 0.001
    assert ht.is_statistically_significant is True
    assert ht.group_0_median > ht.group_1_median
    assert ht.delta_median_pct < 0  # calo per classe 1
