"""
Contratti tipizzati per i moduli analitici specialistici (RFM, Time Series, Unit Economics).
"""

from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class RFMSegmentMetric(BaseModel):
    segment_name: str
    customer_count: int
    customer_share_pct: float
    total_monetary: float
    monetary_share_pct: float
    mean_recency_days: float
    mean_frequency: float
    mean_monetary: float
    median_monetary: float


class RFMAnalysisResult(BaseModel):
    entity_col: str
    time_col: str
    monetary_col: str
    total_entities: int
    reference_date: str
    mean_clv_historical: float
    segments: List[RFMSegmentMetric] = Field(default_factory=list)
    summary_text: str = ""


class TimeSeriesDecompositionPoint(BaseModel):
    period: str
    observed: float
    trend: Optional[float] = None
    seasonal: Optional[float] = None
    residual: Optional[float] = None


class TimeSeriesAnalysisResult(BaseModel):
    time_col: str
    metric_col: str
    frequency: str
    total_periods: int
    growth_cagr_pct: float
    recent_mom_pct: Optional[float] = None
    autocorr_lag1: float
    is_stationary_adf_proxy: bool
    trend_direction: str
    seasonality_strength_pct: float
    history: List[TimeSeriesDecompositionPoint] = Field(default_factory=list)
    summary_text: str = ""


class CategoryMarginBreakdown(BaseModel):
    category: str
    total_revenue: float
    total_cogs: float
    gross_margin: float
    margin_ratio_pct: float
    volume_units: float
    margin_per_unit: float
    pareto_cumulative_margin_pct: float


class UnitEconomicsResult(BaseModel):
    revenue_col: str
    cost_col: Optional[str] = None
    category_col: Optional[str] = None
    units_col: Optional[str] = None
    total_revenue: float
    total_cogs: float
    overall_gross_margin: float
    overall_margin_ratio_pct: float
    breakeven_units_estimate: Optional[float] = None
    discount_elasticity_r: Optional[float] = None
    top_categories: List[CategoryMarginBreakdown] = Field(default_factory=list)
    summary_text: str = ""


class ClusterFeatureProfile(BaseModel):
    feature_name: str
    cluster_mean: float
    overall_mean: float
    relative_difference_pct: float


class ClusterSegmentMetric(BaseModel):
    cluster_id: int
    cluster_label: str
    sample_count: int
    share_pct: float
    profiles: List[ClusterFeatureProfile] = Field(default_factory=list)
    distinctive_summary: str = ""


class UnsupervisedClusteringResult(BaseModel):
    algorithm: str
    features_used: List[str]
    total_samples: int
    optimal_k: int
    silhouette_score: float
    clusters: List[ClusterSegmentMetric] = Field(default_factory=list)
    summary_text: str = ""


class SupervisedClassificationResult(BaseModel):
    target_col: str
    features_used: List[str]
    model_name: str
    total_samples: int
    positive_rate_pct: float
    roc_auc: float
    brier_score: float
    accuracy: float
    feature_importances: Dict[str, float] = Field(default_factory=dict)
    high_risk_threshold: float = 0.5
    high_risk_count: int = 0
    high_risk_share_pct: float = 0.0
    summary_text: str = ""


class SupervisedClusterPartition(BaseModel):
    segment_id: int
    segment_rule: str
    sample_count: int
    share_pct: float
    target_mean: float
    target_lift_ratio: float


class SupervisedClusteringResult(BaseModel):
    target_col: str
    target_type: str
    features_used: List[str]
    total_samples: int
    num_segments: int
    variance_explained_or_gain_pct: float
    segments: List[SupervisedClusterPartition] = Field(default_factory=list)
    summary_text: str = ""
