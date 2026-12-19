import pytest
import pandas as pd
import numpy as np

from worker.analytics_modules import (
    compute_rfm_analysis,
    compute_time_series_analysis,
    compute_unit_economics,
    attach_modular_analytics,
)
from worker.contracts import EconomicSchemaMapping, EconomicRole, ColumnRoleAssignment
from worker.econometric_engine import EconometricEngine


@pytest.fixture
def sample_sales_df():
    np.random.seed(42)
    n = 200
    dates = pd.date_range("2025-01-01", periods=12, freq="ME")
    return pd.DataFrame({
        "customer_id": [f"CUST_{i%20:03d}" for i in range(n)],
        "order_date": np.random.choice(dates, size=n),
        "revenue": np.random.uniform(50, 1500, size=n),
        "cost": np.random.uniform(20, 800, size=n),
        "product_line": np.random.choice(["Enterprise", "MidMarket", "SMB", "Consumer"], size=n),
        "units": np.random.randint(1, 10, size=n),
        "discount_pct": np.random.uniform(0.0, 0.25, size=n),
    })


def test_rfm_analysis_computation(sample_sales_df):
    res_it = compute_rfm_analysis(
        sample_sales_df,
        entity_col="customer_id",
        time_col="order_date",
        monetary_col="revenue",
        lang="it"
    )
    assert res_it.total_entities == 20
    assert len(res_it.segments) > 0
    assert res_it.mean_clv_historical > 0
    total_cust_share = sum(s.customer_share_pct for s in res_it.segments)
    assert 99.0 <= total_cust_share <= 101.0
    total_rev_share = sum(s.monetary_share_pct for s in res_it.segments)
    assert 99.0 <= total_rev_share <= 101.0
    assert "valore medio del ciclo di vita" in res_it.summary_text

    res_en = compute_rfm_analysis(
        sample_sales_df,
        entity_col="customer_id",
        time_col="order_date",
        monetary_col="revenue",
        lang="en"
    )
    assert "customer lifetime value" in res_en.summary_text


def test_time_series_analysis_computation(sample_sales_df):
    res = compute_time_series_analysis(
        sample_sales_df,
        time_col="order_date",
        metric_col="revenue",
        freq="ME",
        lang="it"
    )
    assert res.total_periods >= 10
    assert len(res.history) == res.total_periods
    assert res.trend_direction in ["crescente", "decrescente", "stabile"]
    assert -1.0 <= res.autocorr_lag1 <= 1.0
    assert isinstance(res.is_stationary_adf_proxy, bool)
    assert "granularita mensile" in res.summary_text


def test_unit_economics_computation(sample_sales_df):
    res = compute_unit_economics(
        sample_sales_df,
        revenue_col="revenue",
        cost_col="cost",
        category_col="product_line",
        units_col="units",
        discount_col="discount_pct",
        lang="it"
    )
    assert res.total_revenue > 0
    assert res.overall_gross_margin > 0
    assert res.overall_margin_ratio_pct > 0
    assert len(res.top_categories) == 4
    # Pareto cumulative share should end near 100%
    assert 99.0 <= res.top_categories[-1].pareto_cumulative_margin_pct <= 100.1
    # Check correlation between discount and margin exists
    assert res.discount_elasticity_r is not None
    assert "margine lordo" in res.summary_text


def test_attach_modular_analytics_end_to_end(sample_sales_df):
    mapping = EconomicSchemaMapping(
        assignments={
            "customer_id": ColumnRoleAssignment(column="customer_id", role=EconomicRole.ENTITY_ID),
            "order_date": ColumnRoleAssignment(column="order_date", role=EconomicRole.TIME_INDEX),
            "revenue": ColumnRoleAssignment(column="revenue", role=EconomicRole.MONETARY_FLOW),
            "cost": ColumnRoleAssignment(column="cost", role=EconomicRole.MONETARY_FLOW),
            "product_line": ColumnRoleAssignment(column="product_line", role=EconomicRole.CATEGORICAL_SEGMENT),
            "units": ColumnRoleAssignment(column="units", role=EconomicRole.VOLUME_EXPOSURE),
        }
    )
    dossier = EconometricEngine.compute_dossier(sample_sales_df, mapping, dataset_name="sales_test", lang="it")
    dossier = attach_modular_analytics(dossier, sample_sales_df, module="all", lang="it")

    assert dossier.rfm_analysis is not None
    assert dossier.time_series_analysis is not None
    assert dossier.unit_economics is not None
    assert any("RFM" in f for f in dossier.ground_truth_facts)
    assert any("Unit Economics" in f for f in dossier.ground_truth_facts)
    assert any(e.type == "rfm_segments" for e in dossier.recommended_exhibits)
