"""
Contratti tipizzati Pydantic per l'econometria delle serie storiche (univariata e multivariata)
in Data Factory OS. Copre batteria ADF/KPSS, modellazione ARMA/ARIMA con walk-forward evaluation,
diagnostica di regressione spuria, test di Engle-Granger con ECM e ARDL Bounds Test (Pesaran-Shin-Smith 2001).
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

from worker.contracts.econometrics import RegressionCoefficient


class ADFTestSpecResult(BaseModel):
    """Risultato di un singolo test Augmented Dickey-Fuller per una specifica deterministica."""
    spec: Literal["n", "c", "ct"]
    statistic: float
    p_value: float
    lags_used: int
    n_obs: int
    critical_values: Dict[str, float] = Field(default_factory=dict)
    reject_unit_root_5pct: bool


class KPSSTestResult(BaseModel):
    """Risultato di un test KPSS sotto ipotesi nulla di stazionarietà attorno a livello o trend."""
    spec: Literal["c", "ct"]
    statistic: float
    p_value: float
    lags_used: int
    critical_values: Dict[str, float] = Field(default_factory=dict)
    reject_stationarity_5pct: bool


class SeriesIntegrationProfile(BaseModel):
    """Profilo completo dell'ordine di integrazione basato sulla batteria congiunta ADF-KPSS."""
    variable: str
    n_obs: int
    adf_levels: List[ADFTestSpecResult] = Field(default_factory=list)
    kpss_levels: List[KPSSTestResult] = Field(default_factory=list)
    adf_first_diff: Optional[ADFTestSpecResult] = None
    kpss_first_diff: Optional[KPSSTestResult] = None
    adf_second_diff: Optional[ADFTestSpecResult] = None
    drift_significant_under_unit_root: Optional[bool] = None
    drift_break_detected: bool = False
    drift_break_p_value: Optional[float] = None
    integration_order: Literal["I(0)", "I(1)", "I(2)", "Trend-Stationary", "Inconclusive"]
    decision_rationale: str


class ARMAModelCandidate(BaseModel):
    """Singolo modello candidato nella griglia di selezione Box-Jenkins (p, d, q)."""
    order: Tuple[int, int, int]
    aic: float
    bic: float
    hqic: float
    log_likelihood: float
    converged: bool
    is_stationary_ar: bool
    is_invertible_ma: bool


class UnivariateResidualDiagnostics(BaseModel):
    """Verifica di rumore bianco, eteroschedasticità condizionale ARCH, CUSUM e normalità sui residui."""
    ljung_box_lags: List[int] = Field(default_factory=list)
    ljung_box_q_stats: List[float] = Field(default_factory=list)
    ljung_box_p_values: List[float] = Field(default_factory=list)
    white_noise_passed: bool
    ar_inconsistency_risk: bool = False
    cusum_stat: Optional[float] = None
    cusum_p_value: Optional[float] = None
    cusum_peak_index: Optional[int] = None
    subsample_mean_shift_p_value: Optional[float] = None
    arch_lm_stat: Optional[float] = None
    arch_lm_p_value: Optional[float] = None
    arch_effects_detected: bool = False
    jarque_bera_stat: float
    jarque_bera_p_value: float
    residuals_normal_5pct: bool


class WalkForwardEvaluationResult(BaseModel):
    """Valutazione out-of-sample cronologica a finestra espandibile contro benchmark Random Walk."""
    n_train: int
    n_test: int
    horizon: int = 1
    rmse: float
    mae: float
    mape_pct: Optional[float] = None
    smape_pct: float
    naive_rw_rmse: float
    theil_u2: float
    beats_naive_benchmark: bool
    actual_vs_forecast: List[Dict[str, Any]] = Field(default_factory=list)


class UnivariateARMAResult(BaseModel):
    """Risultato completo della pipeline univariata: stazionarietà, selezione ARMA/ARIMA, diagnostica e forecast."""
    target_col: str
    time_col: str
    frequency: str
    n_obs: int
    stationarity: SeriesIntegrationProfile
    acf_values: List[float] = Field(default_factory=list)
    pacf_values: List[float] = Field(default_factory=list)
    selection_criterion: Literal["aic", "bic", "hqic"]
    selected_order: Tuple[int, int, int]
    winner_on_grid_boundary: bool = False
    effective_grid_max: Tuple[int, int] = (3, 3)
    trend_used: str
    candidates_evaluated: List[ARMAModelCandidate] = Field(default_factory=list)
    coefficients: List[RegressionCoefficient] = Field(default_factory=list)
    aic: float
    bic: float
    hqic: float
    sigma2: float
    residual_diagnostics: UnivariateResidualDiagnostics
    out_of_sample_evaluation: Optional[WalkForwardEvaluationResult] = None
    forecast_next_steps: List[Dict[str, Any]] = Field(default_factory=list)
    summary_text: str


class SpuriousRegressionDiagnostic(BaseModel):
    """Diagnostica formale per intercettare regressioni spurie su serie I(1) non cointegrate."""
    dependent_var: str
    regressors: List[str]
    n_obs: int
    r_squared: float
    adj_r_squared: float
    durbin_watson: float
    r2_exceeds_dw: bool
    residual_adf: ADFTestSpecResult
    residuals_stationary: bool
    spurious_regression_detected: bool
    classification: Literal[
        "SPURIOUS_REGRESSION",
        "COINTEGRATING_LEVEL_RELATION",
        "STATIONARY_LEVEL_REGRESSION",
        "INCONCLUSIVE",
    ]
    rationale: str


class EngleGrangerResult(BaseModel):
    """Test di cointegrazione a due stadi di Engle-Granger con stima dell'Error Correction Model."""
    dependent_var: str
    regressors: List[str]
    trend: str
    n_obs: int
    coint_t_stat: float
    coint_p_value: float
    critical_values: Dict[str, float] = Field(default_factory=dict)
    is_cointegrated_5pct: bool
    integration_warnings: List[str] = Field(default_factory=list)
    long_run_coefficients: List[RegressionCoefficient] = Field(default_factory=list)
    ecm_lags: int
    ecm_speed_of_adjustment: float
    ecm_speed_se: float
    ecm_speed_t_stat: float
    ecm_speed_p_value: float
    ecm_ericsson_mackinnon_crit: Dict[str, float] = Field(default_factory=dict)
    ecm_coint_rejected_5pct: bool = False
    ecm_benchmark_target: float = -0.10
    ecm_benchmark_t_stat: Optional[float] = None
    ecm_benchmark_p_value: Optional[float] = None
    ecm_valid_convergence: bool
    half_life_periods: Optional[float] = None
    ecm_short_run_coefficients: List[RegressionCoefficient] = Field(default_factory=list)
    ecm_r_squared: float
    ecm_durbin_watson: float
    ecm_ljung_box_p_value: float
    ecm_breusch_godfrey_p_value: Optional[float] = None


class ARDLBoundsTestResult(BaseModel):
    """Modello ARDL, Unrestricted ECM e Bounds Test di Pesaran, Shin & Smith (2001)."""
    dependent_var: str
    regressors: List[str]
    selected_ar_lags: List[int] = Field(default_factory=list)
    selected_dl_lags: Dict[str, List[int]] = Field(default_factory=dict)
    winner_on_grid_boundary: bool = False
    effective_grid_max: Dict[str, int] = Field(default_factory=dict)
    bg_filtered_selection: bool = False
    selection_criterion: str
    case: int
    trend: str
    n_obs: int
    i2_violation_detected: bool = False
    i2_variables: List[str] = Field(default_factory=list)
    bounds_f_stat: float
    bounds_f_p_value_lower: float
    bounds_f_p_value_upper: float
    bounds_f_crit_vals: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    bounds_t_stat: float
    bounds_t_crit_vals: Optional[Dict[str, Dict[str, float]]] = None
    bounds_t_verdict: Literal["REJECT_H0", "INCONCLUSIVE", "FAIL_TO_REJECT_H0"] = "INCONCLUSIVE"
    long_run_wald_stat: Optional[float] = None
    long_run_wald_p_value: Optional[float] = None
    degenerate_case_type: Literal[
        "NONE",
        "DEGENERATE_DEPENDENT_PI_Y_ZERO",
        "DEGENERATE_REGRESSORS_PI_X_ZERO",
    ] = "NONE"
    long_run_multipliers_valid: bool = False
    cointegration_verdict: Literal[
        "COINTEGRATED",
        "NO_COINTEGRATION",
        "INCONCLUSIVE",
        "DEGENERATE_LEVEL_RELATION",
        "INVALID_I2_SERIES",
    ]
    speed_of_adjustment: float
    speed_of_adjustment_se: float
    speed_of_adjustment_t_stat: float
    speed_of_adjustment_p_value: float
    half_life_periods: Optional[float] = None
    long_run_coefficients: List[RegressionCoefficient] = Field(default_factory=list)
    regressor_stds: Dict[str, float] = Field(default_factory=dict)
    scaled_long_run_effects: Dict[str, float] = Field(default_factory=dict)
    short_run_coefficients: List[RegressionCoefficient] = Field(default_factory=list)
    uecm_r_squared: float
    uecm_adj_r_squared: float
    uecm_aic: float
    uecm_bic: float
    breusch_godfrey_lm_stat: float
    breusch_godfrey_p_value: float
    breusch_pagan_p_value: float
    jarque_bera_p_value: float
    cusum_stability_stat: Optional[float] = None
    cusum_stability_p_value: Optional[float] = None
    lag0_max_cooks_d: Optional[float] = None
    lag0_outlier_absorption_ratio: Optional[float] = None
    lag0_absorption_warning: bool = False
    diagnostics_passed: bool


class JohansenRankRow(BaseModel):
    """Singola riga del test sul rango di cointegrazione di Johansen (Trace e Max-Eigenvalue)."""
    rank_h0: str
    trace_stat: float
    trace_crit_95: float
    trace_reject_5pct: bool
    max_eig_stat: float
    max_eig_crit_95: float
    max_eig_reject_5pct: bool


class JohansenCointegrationResult(BaseModel):
    """Verifica multivariata del numero di vettori di cointegrazione tramite procedura di Johansen."""
    variables: List[str]
    det_order: int
    k_ar_diff: int
    n_obs: int
    cointegrating_rank_trace: int
    cointegrating_rank_max_eig: int
    rank_tests: List[JohansenRankRow] = Field(default_factory=list)


class PredeterminednessCheckResult(BaseModel):
    """Verifica empirica di esogeneità debole tramite correlazioni delle innovazioni in forma ridotta."""
    lag_conditioning: int
    n_obs: int
    innovation_correlations: Dict[str, float] = Field(default_factory=dict)
    innovation_p_values: Dict[str, float] = Field(default_factory=dict)
    max_abs_correlation: float
    predeterminedness_violated: bool
    rationale: str


class ARDLIRFComparisonResult(BaseModel):
    """Risposte dinamiche comparate (+1 SD shock) tra ADL stazionario e ADL in livelli (UECM)."""
    dependent_var: str
    shock_var: str
    shock_size: float
    horizon: int
    horizons: List[int] = Field(default_factory=list)
    stationary_growth_transitory: List[float] = Field(default_factory=list)
    stationary_level_transitory: List[float] = Field(default_factory=list)
    levels_growth_transitory: List[float] = Field(default_factory=list)
    levels_level_transitory: List[float] = Field(default_factory=list)
    stationary_growth_permanent: List[float] = Field(default_factory=list)
    stationary_level_permanent: List[float] = Field(default_factory=list)
    levels_growth_permanent: List[float] = Field(default_factory=list)
    levels_level_permanent: List[float] = Field(default_factory=list)
    rationale: str


class MultivariateTimeSeriesResult(BaseModel):
    """Dossier completo di econometria multivariata su serie temporali puntuali."""
    time_col: str
    dependent_var: str
    regressors: List[str]
    n_obs: int
    frequency: str
    stationarity_profiles: Dict[str, SeriesIntegrationProfile] = Field(default_factory=dict)
    predeterminedness: Optional[PredeterminednessCheckResult] = None
    spurious_diagnostic: SpuriousRegressionDiagnostic
    engle_granger: Optional[EngleGrangerResult] = None
    ardl_bounds_test: Optional[ARDLBoundsTestResult] = None
    johansen_test: Optional[JohansenCointegrationResult] = None
    irf_comparison: Optional[ARDLIRFComparisonResult] = None
    recommended_specification: str
    summary_text: str
