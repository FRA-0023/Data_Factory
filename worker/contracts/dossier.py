"""
Contratto certificato dell'EconometricDossier per Data Factory OS.
"""

from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from worker.contracts.base import EconomicSchemaMapping, IdentificationRegime
from worker.contracts.econometrics import (
    CohortDiDResult,
    ConcentrationMetrics,
    HypothesisTestResult,
    IdentificationGateDiagnostic,
    LocalRDDResult,
    MulticollinearityPair,
    OLSRegressionResult,
    SpecificationCurveResult,
    UnivariateStatistic,
    VIFEntry,
    WithinGroupDecomposition,
)
from worker.contracts.analytics import (
    RFMAnalysisResult,
    SupervisedClassificationResult,
    SupervisedClusteringResult,
    TimeSeriesAnalysisResult,
    UnitEconomicsResult,
    UnsupervisedClusteringResult,
)
from worker.contracts.exhibits import EconometricExhibitPlan
from worker.contracts.timeseries_econometrics import (
    MultivariateTimeSeriesResult,
    UnivariateARMAResult,
)
from worker.contracts.panel_econometrics import PanelEconometricsResult


class DynamicKPIItem(BaseModel):
    label: str
    sub: str
    value: str


class EconometricDossier(BaseModel):
    """Contratto tipizzato certificato prodotto dall'EconometricEngine deterministico."""
    dataset_name: str
    total_rows: int
    total_cols: int
    domain_archetype: str = Field(description="micro_commercial, macro_panel, risk_credit, operations_cost, general_economic")
    identification_regime: IdentificationRegime = Field(default=IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE)
    schema_mapping: EconomicSchemaMapping
    human_labels: Dict[str, str] = Field(default_factory=dict)
    kpis: List[DynamicKPIItem] = Field(default_factory=list)
    univariate_stats: Dict[str, UnivariateStatistic] = Field(default_factory=dict)
    concentration: Optional[ConcentrationMetrics] = None
    hypothesis_tests: List[HypothesisTestResult] = Field(default_factory=list)
    multicollinear_pairs: List[MulticollinearityPair] = Field(default_factory=list)
    vif_table: List[VIFEntry] = Field(default_factory=list)
    ols_models: List[OLSRegressionResult] = Field(default_factory=list)
    conditional_decompositions: List[WithinGroupDecomposition] = Field(default_factory=list)
    cohort_did: Optional[CohortDiDResult] = None
    local_rdd: Optional[LocalRDDResult] = None
    identification_diagnostics: List[IdentificationGateDiagnostic] = Field(default_factory=list)
    sensitivity_analysis: Optional[SpecificationCurveResult] = None
    rfm_analysis: Optional[RFMAnalysisResult] = None
    time_series_analysis: Optional[TimeSeriesAnalysisResult] = None
    univariate_arma: Optional[UnivariateARMAResult] = None
    multivariate_timeseries: Optional[MultivariateTimeSeriesResult] = None
    panel_econometrics: Optional[PanelEconometricsResult] = None
    unit_economics: Optional[UnitEconomicsResult] = None
    unsupervised_clustering: Optional[UnsupervisedClusteringResult] = None
    supervised_classification: Optional[SupervisedClassificationResult] = None
    supervised_clustering: Optional[SupervisedClusteringResult] = None
    recommended_exhibits: List[EconometricExhibitPlan] = Field(default_factory=list)
    ground_truth_facts: List[str] = Field(default_factory=list, description="Asserzioni numeriche pre-calcolate")
    cleaning_summary: Optional[str] = None
    sample_sha256: Optional[str] = None
