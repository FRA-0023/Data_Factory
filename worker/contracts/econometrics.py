"""
Contratti tipizzati per stime econometriche e diagnostica statistica in Data Factory OS.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from worker.contracts.base import EconomicRole


class UnivariateStatistic(BaseModel):
    column: str
    human_label: str = ""
    role: EconomicRole
    unit: str = ""
    count: int
    mean: float
    std: float
    median: float
    q25: float
    q75: float
    iqr: float
    min_val: float
    max_val: float
    skewness: float
    tukey_outliers_pct: float
    scale_divergence_ratio: float = Field(description="Rapporto media su mediana per quantificare l'asimmetria da code estreme")
    cv: float = Field(default=0.0, description="Coefficiente di variazione std / |mean|")
    gini: Optional[float] = Field(default=None, description="Indice di concentrazione di Gini per grandezze non negative")


class ConcentrationMetrics(BaseModel):
    dimension_col: str
    metric_col: str
    hhi_index: float = Field(description="Indice di Herfindahl-Hirschman (0..10.000)")
    hhi_qualification: str = Field(description="concorrenziale, moderata concentrazione, forte polarizzazione")
    top_1_share_pct: float
    top_4_share_pct: float
    top_20_pct_share_pareto: float
    is_pareto_skewed: bool
    gini_coefficient: Optional[float] = None


class HypothesisTestResult(BaseModel):
    feature: str
    target: str
    test_name: str = "Mann-Whitney U"
    statistic: float
    p_value: float
    q_value_fdr: Optional[float] = Field(default=None, description="P-value corretto con procedura Benjamini-Hochberg")
    is_statistically_significant: bool = Field(description="p < 0.05")
    fdr_significant: Optional[bool] = Field(default=None, description="q_value_fdr < 0.05")
    group_0_median: float
    group_1_median: float
    delta_median_pct: float
    effect_direction: str
    cliffs_delta: Optional[float] = Field(default=None, description="Effect size non parametrico di Cliff (-1..+1)")
    cohens_d: Optional[float] = Field(default=None, description="Differenza standardizzata delle medie")
    effect_magnitude: Optional[str] = Field(default=None, description="negligible, small, medium, large")
    ci95_delta_low: Optional[float] = None
    ci95_delta_high: Optional[float] = None


class MulticollinearityPair(BaseModel):
    feature_a: str
    feature_b: str
    pearson_r: float
    spearman_rho: Optional[float] = None
    vif_max: Optional[float] = None
    status: str = Field(..., description="CRITICA (|r| >= 0.85) o ELEVATA (|r| >= 0.70)")


class VIFEntry(BaseModel):
    feature: str
    vif: float
    tolerance: float
    status: str = Field(description="OK (<5), MODERATA (5..10), CRITICA (>=10)")


class RegressionCoefficient(BaseModel):
    term: str
    estimate: float
    std_error: float
    t_stat: float
    p_value: float
    ci95_low: float
    ci95_high: float


class RemedialEstimatorResult(BaseModel):
    """Risultato dello stimatore robusto rimediale (Huber M-estimator IRLS) attivato in presenza di outlier influenti."""
    estimator_name: str = "huber_rlm"
    tuning_constant: float = 1.345
    scale_mad: float
    converged: bool = True
    n_iter: int = 0
    max_abs_coef_divergence_pct: Optional[float] = None
    coefficients: List[RegressionCoefficient] = Field(default_factory=list)


class OLSDiagnosticSuite(BaseModel):
    """Batteria diagnostica completa pre-stima e sui residui pilota OLS (Gauss-Markov e forma funzionale)."""
    vif_table: List[VIFEntry] = Field(default_factory=list)
    max_vif: Optional[float] = None
    collinearity_passed: bool = True

    reset_f_stat: Optional[float] = None
    reset_p_value: Optional[float] = None
    linearity_passed: Optional[bool] = None

    bp_lm_stat: Optional[float] = None
    bp_p_value: Optional[float] = None
    white_lm_stat: Optional[float] = None
    white_p_value: Optional[float] = None
    white_variant: str = "full"
    homoskedasticity_passed: Optional[bool] = None

    jb_stat: Optional[float] = None
    jb_p_value: Optional[float] = None
    shapiro_stat: Optional[float] = None
    shapiro_p_value: Optional[float] = None
    normality_passed: Optional[bool] = None

    durbin_watson_stat: Optional[float] = None
    max_cooks_d: Optional[float] = None
    influential_obs_count: int = 0
    influential_obs_pct: float = 0.0
    max_leverage: Optional[float] = None
    influential_passed: bool = True

    recommended_estimator: str = "ols_hc3"
    remedial_actions: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class OLSRegressionResult(BaseModel):
    dependent_var: str
    se_type: str = Field(description="HC3 oppure CR1_clustered")
    cluster_col: Optional[str] = None
    n_obs: int
    n_clusters: Optional[int] = None
    r_squared: float
    adj_r_squared: float
    rank_deficient: bool = False
    condition_number: Optional[float] = None
    collinearity_warning: Optional[str] = None
    small_sample_leverage_warning: Optional[str] = None
    coefficients: List[RegressionCoefficient] = Field(default_factory=list)
    diagnostics: Optional[OLSDiagnosticSuite] = None
    remedial_huber: Optional[RemedialEstimatorResult] = None


class WithinGroupDecomposition(BaseModel):
    metric_col: str
    group_col: str
    time_col: Optional[str] = None
    total_variance: float
    between_group_share_pct: float
    within_group_share_pct: float
    overall_cv: float
    median_within_cv: float
    simpson_reversal_detected: bool = False
    unconditional_slope: Optional[float] = None
    within_demeaned_slope: Optional[float] = None
    covariate_col: Optional[str] = None


class CohortDiDResult(BaseModel):
    outcome_col: str
    unit_col: str
    time_col: str
    treatment_col: str
    att_estimate: float
    std_error: float
    p_value: float
    ci95_low: float
    ci95_high: float
    treated_units: int
    clean_control_units: int
    pre_trend_p_value: Optional[float] = None
    parallel_trends_plausible: bool = True
    estimator_variant: str = "callaway_santanna_staggered"
    cohort_att_details: Optional[List[Dict[str, Any]]] = None
    event_study: Optional[List[Dict[str, Any]]] = None


class LocalRDDResult(BaseModel):
    outcome_col: str
    running_col: str
    cutoff: float
    bandwidth: float
    late_jump_estimate: float
    std_error: float
    p_value: float
    ci95_low: float
    ci95_high: float
    n_left_bandwidth: int
    n_right_bandwidth: int
    density_ratio_around_cutoff: float
    manipulation_warning: bool = False


class IdentificationGateDiagnostic(BaseModel):
    """Esito formale di un gate diagnostico sulle assunzioni identificative (pre-trend, continuita al cutoff, VIF)."""
    estimator: str
    assumption_name: str
    passed: bool
    diagnostic_stat: Optional[float] = None
    threshold: Optional[float] = None
    action_taken: str = Field(description="Azione deterministica della macchina a stati sul regime identificativo")
    rationale: str


class SingleSpecificationRun(BaseModel):
    """Singolo punto della curva delle specificazioni (permutazione di controlli, code e struttura errori standard)."""
    spec_id: str
    controls: List[str] = Field(default_factory=list)
    winsor_level: float = 0.0
    se_type: str = "HC3"
    estimate: float
    std_error: float
    p_value: float
    ci95_low: float
    ci95_high: float
    r_squared: float
    n_obs: int


class SpecificationCurveResult(BaseModel):
    """Analisi di stabilita strutturale alle scelte di specificazione e selezione sui non osservabili di Oster (2019)."""
    dependent_var: str
    treatment_var: str
    n_specifications: int
    median_estimate: float
    min_estimate: float
    max_estimate: float
    iqr_estimate: float
    share_same_sign_pct: float
    share_significant_pct: float
    uncontrolled_beta: float
    uncontrolled_r2: float
    controlled_beta: float
    controlled_r2: float
    r_max_assumed: float
    oster_delta: Optional[float] = Field(
        default=None,
        description="Grado di selezione sui confondenti omessi necessario per annullare l'effetto stimato (Oster 2019)",
    )
    oster_bias_adjusted_beta: Optional[float] = Field(
        default=None,
        description="Coefficiente corretto sotto proporzionalita uguale tra osservabili e non osservabili (delta = 1)",
    )
    zero_excluded_from_identified_set: bool = False
    robustness_verdict: str = Field(
        description="ROBUST, SENSITIVE_TO_CONTROLS, UNOBSERVABLE_VULNERABLE oppure FRAGILE_SIGN_FLIP"
    )
    specifications: List[SingleSpecificationRun] = Field(default_factory=list)
