"""
Test unitari per il motore di Machine Learning deterministico (worker/ml_engine.py).
Verifica:
1. Clustering Non Supervisionato Continuo (K-Means con Silhouette Score).
2. Classificazione Predittiva di Propensione e Churn (HistGradientBoosting / Logistic Regression).
3. Clustering Supervisionato Guidato da Target (Segmentazione Convessa ad Albero).
4. Integrazione con EconometricDossier e factory_cli.py.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

from worker.contracts import (
    ColumnRoleAssignment,
    EconomicRole,
    EconomicSchemaMapping,
    EconometricDossier,
    SupervisedClassificationResult,
    SupervisedClusteringResult,
    UnsupervisedClusteringResult,
)
from worker.econometric_engine import EconometricEngine
from worker.ml_engine import (
    compute_supervised_classification,
    compute_supervised_clustering,
    compute_unsupervised_clustering,
)


@pytest.fixture
def synthetic_customer_df():
    np.random.seed(42)
    n = 150
    tenure = np.random.uniform(1, 60, size=n)
    monthly_charges = np.random.uniform(20, 120, size=n)
    usage_volume = tenure * monthly_charges * 0.1 + np.random.normal(0, 10, size=n)

    # Churn guidato da charges elevate e basso usage
    prob_churn = 1.0 / (1.0 + np.exp(-(0.03 * monthly_charges - 0.05 * tenure - 0.01 * usage_volume)))
    churn = (np.random.uniform(0, 1, size=n) < prob_churn).astype(int)

    # Target continuo: Customer Value
    customer_value = tenure * 15.0 + monthly_charges * 2.0 + np.random.normal(0, 20, size=n)

    return pd.DataFrame({
        "customer_id": [f"CUST_{i:03d}" for i in range(n)],
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "usage_volume": usage_volume,
        "churn": churn,
        "customer_value": customer_value,
    })


def test_unsupervised_clustering_kmeans(synthetic_customer_df):
    features = ["tenure_months", "monthly_charges", "usage_volume"]
    res_it = compute_unsupervised_clustering(
        synthetic_customer_df,
        feature_cols=features,
        k_range=(2, 5),
        lang="it",
    )
    assert isinstance(res_it, UnsupervisedClusteringResult)
    assert 2 <= res_it.optimal_k <= 5
    assert -1.0 <= res_it.silhouette_score <= 1.0
    assert len(res_it.clusters) == res_it.optimal_k
    assert sum(c.share_pct for c in res_it.clusters) == pytest.approx(100.0, abs=0.5)
    assert "Silhouette Score" in res_it.summary_text

    # Verifica internazionalizzazione in inglese
    res_en = compute_unsupervised_clustering(
        synthetic_customer_df,
        feature_cols=features,
        k_range=(2, 4),
        lang="en",
    )
    assert "Unsupervised K-Means clustering" in res_en.summary_text


def test_unsupervised_clustering_edge_cases():
    # Errore con meno di due feature
    df_small = pd.DataFrame({"feat1": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="almeno due feature"):
        compute_unsupervised_clustering(df_small, feature_cols=["feat1"])

    # Errore con campione troppo ridotto
    df_tiny = pd.DataFrame({"feat1": [1.0, 2.0], "feat2": [3.0, 4.0]})
    with pytest.raises(ValueError, match="Campione insufficiente"):
        compute_unsupervised_clustering(df_tiny, feature_cols=["feat1", "feat2"])


def test_supervised_classification_propensity(synthetic_customer_df):
    features = ["tenure_months", "monthly_charges", "usage_volume"]
    res_it = compute_supervised_classification(
        synthetic_customer_df,
        target_col="churn",
        feature_cols=features,
        lang="it",
    )
    assert isinstance(res_it, SupervisedClassificationResult)
    assert 0.5 <= res_it.roc_auc <= 1.0
    assert 0.0 <= res_it.brier_score <= 1.0
    assert 0.0 <= res_it.accuracy <= 100.0
    assert len(res_it.feature_importances) == 3
    assert res_it.high_risk_count >= 0
    assert "ROC-AUC" in res_it.summary_text

    # Verifica gestione errore su target non binario
    df_invalid = synthetic_customer_df.copy()
    df_invalid["churn"] = np.random.choice([0, 1, 2], size=len(df_invalid))
    with pytest.raises(ValueError, match="esattamente due classi"):
        compute_supervised_classification(df_invalid, target_col="churn")


def test_supervised_clustering_binary_and_continuous(synthetic_customer_df):
    features = ["tenure_months", "monthly_charges", "usage_volume"]

    # 1. Target Binario (Churn)
    res_bin = compute_supervised_clustering(
        synthetic_customer_df,
        target_col="churn",
        feature_cols=features,
        max_clusters=4,
        lang="it",
    )
    assert isinstance(res_bin, SupervisedClusteringResult)
    assert res_bin.target_type == "binary"
    assert 2 <= res_bin.num_segments <= 4
    assert len(res_bin.segments) == res_bin.num_segments
    assert sum(s.share_pct for s in res_bin.segments) == pytest.approx(100.0, abs=0.5)
    for seg in res_bin.segments:
        assert seg.target_mean >= 0.0
        assert seg.target_lift_ratio >= 0.0
        assert len(seg.segment_rule) > 0

    # 2. Target Continuo (Customer Value)
    res_cont = compute_supervised_clustering(
        synthetic_customer_df,
        target_col="customer_value",
        feature_cols=features,
        max_clusters=3,
        lang="en",
    )
    assert isinstance(res_cont, SupervisedClusteringResult)
    assert res_cont.target_type == "continuous"
    assert 2 <= res_cont.num_segments <= 3
    assert res_cont.variance_explained_or_gain_pct >= 0.0
    assert "Supervised target-guided clustering" in res_cont.summary_text


def test_dossier_enrichment_with_ml(synthetic_customer_df):
    mapping = EconomicSchemaMapping(
        assignments={
            "customer_id": ColumnRoleAssignment(column="customer_id", role=EconomicRole.ENTITY_ID),
            "monthly_charges": ColumnRoleAssignment(column="monthly_charges", role=EconomicRole.MONETARY_FLOW),
            "usage_volume": ColumnRoleAssignment(column="usage_volume", role=EconomicRole.VOLUME_EXPOSURE),
            "churn": ColumnRoleAssignment(column="churn", role=EconomicRole.RISK_TARGET),
            "customer_value": ColumnRoleAssignment(column="customer_value", role=EconomicRole.MONETARY_FLOW),
        },
        target_col="churn",
        primary_monetary_col="monthly_charges",
    )

    dossier = EconometricEngine.compute_dossier(synthetic_customer_df, mapping, dataset_name="customers.csv", lang="it")
    assert dossier.unsupervised_clustering is None
    assert dossier.supervised_classification is None
    assert dossier.supervised_clustering is None

    # Arricchimento modulare con ML
    enriched = EconometricEngine.attach_modular_analytics(
        dossier,
        synthetic_customer_df,
        module="ml",
        lang="it",
    )
    assert enriched.unsupervised_clustering is not None
    assert enriched.supervised_classification is not None
    assert enriched.supervised_clustering is not None

    # Verifica serializzazione / deserializzazione Pydantic
    json_str = enriched.model_dump_json()
    reloaded = EconometricDossier.model_validate_json(json_str)
    assert reloaded.unsupervised_clustering.optimal_k == enriched.unsupervised_clustering.optimal_k
    assert reloaded.supervised_classification.roc_auc == enriched.supervised_classification.roc_auc
    assert reloaded.supervised_clustering.num_segments == enriched.supervised_clustering.num_segments


def test_factory_cli_compute_with_ml(synthetic_customer_df, tmp_path):
    from worker import factory_cli

    csv_path = tmp_path / "customers.csv"
    synthetic_customer_df.to_csv(csv_path, index=False)

    dossier_out = tmp_path / "ml_dossier.json"
    ret = factory_cli.main([
        "compute", str(csv_path),
        "--module", "ml",
        "--ml-propensity", "target_col=churn",
        "--out", str(dossier_out)
    ])
    assert ret == 0
    assert dossier_out.exists()

    dossier_dict = json.loads(dossier_out.read_text(encoding="utf-8"))
    assert dossier_dict.get("unsupervised_clustering") is not None
    assert dossier_dict.get("supervised_classification") is not None
