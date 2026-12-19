"""
Contratti tipizzati Pydantic v2 per l'econometria dei dati panel in Data Factory OS.
Copre struttura balanced/unbalanced, stimatori Pooled OLS, Between, Within (One-Way e Two-Way),
Random Effects (EGLS Swamy-Arora / Fuller-Battese), CCEP, Mean Group (MG), CCEMG,
test di specificazione (F-test, Hausman, Mundlak, Pesaran CD, Pesaran-Yamagata)
e test di radice unitaria panel di prima (LLC, IPS, Maddala-Wu) e seconda generazione (PANIC, CIPS).
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from worker.contracts.econometrics import IdentificationGateDiagnostic, RegressionCoefficient


class PanelStructureSummary(BaseModel):
    """Profilo strutturale del pannello longitudinale e classificazione delle covariate."""
    entity_col: str
    time_col: str
    n_entities: int
    n_periods: int
    min_periods: int
    max_periods: int
    mean_periods: float
    n_obs: int
    is_balanced: bool
    time_invariant_regressors: List[str] = Field(default_factory=list)
    time_varying_regressors: List[str] = Field(default_factory=list)


class PanelEstimatorResult(BaseModel):
    """Risultato completo di uno stimatore panel con decomposizione R^2 e varianza delle componenti."""
    estimator: Literal[
        "pooled_ols",
        "between",
        "within_oneway",
        "within_twoway",
        "random_effects_oneway",
        "random_effects_twoway",
        "ccep",
        "mean_group",
        "ccemg",
    ]
    se_type: Literal["classical", "arellano_cluster_entity", "nonparametric_mg"]
    n_obs: int
    n_entities: int
    n_periods: int
    df_resid: int
    r_squared_within: Optional[float] = None
    r_squared_between: Optional[float] = None
    r_squared_overall: Optional[float] = None
    adj_r_squared: Optional[float] = None
    sigma_alpha: Optional[float] = None
    sigma_lambda: Optional[float] = None
    sigma_epsilon: Optional[float] = None
    rho_intra: Optional[float] = Field(
        default=None,
        description="Quota di varianza attribuibile all'effetto individuale: sigma_alpha^2 / (sigma_alpha^2 + sigma_epsilon^2)",
    )
    theta_mean: Optional[float] = Field(
        default=None,
        description="Peso medio di quasi-demeaning EGLS tra 0 (Pooled OLS) e 1 (Within FE)",
    )
    theta_min: Optional[float] = None
    theta_max: Optional[float] = None
    dropped_time_invariant: List[str] = Field(default_factory=list)
    coefficients: List[RegressionCoefficient] = Field(default_factory=list)
    f_stat_overall: Optional[float] = None
    f_pvalue_overall: Optional[float] = None


class PanelFTestResult(BaseModel):
    """F-test per significatività congiunta degli effetti fissi individuali o temporali."""
    test_name: str
    f_stat: float
    df1: int
    df2: int
    p_value: float
    reject_h0_5pct: bool
    rationale: str


class HausmanTestResult(BaseModel):
    """Test di specificazione di Hausman (1978) affiancato dal test ausiliario cluster-robust di Mundlak (1978)."""
    compared_estimators: str
    tested_regressors: List[str] = Field(default_factory=list)
    chi2_stat: float
    df: int
    p_value: float
    reject_h0_5pct: bool
    matrix_inversion_method: Literal["standard", "moore_penrose_pd_fallback"] = "standard"
    mundlak_f_stat: Optional[float] = None
    mundlak_p_value: Optional[float] = None
    mundlak_reject_h0_5pct: Optional[bool] = None
    rationale: str


class CrossSectionalDependenceResult(BaseModel):
    """Test CD di Pesaran (2004, 2021) per dipendenza cross-section nel panel."""
    variable_or_residual: str
    pesaran_cd_stat: float
    p_value: float
    avg_pair_corr: float
    avg_abs_pair_corr: float
    n_pairs: int
    csd_detected_5pct: bool


class SlopeHomogeneityResult(BaseModel):
    """Test Delta di Pesaran & Yamagata (2008) per l'eterogeneità delle pendenze individuali."""
    delta_stat: float
    delta_adj_stat: float
    p_value: float
    reject_homogeneity_5pct: bool
    n_entities_used: int
    rationale: str


class PanelUnitRootUnitResult(BaseModel):
    """Esito del test ADF individuale su una singola entità del panel."""
    entity: str
    n_obs: int
    adf_stat: float
    p_value: float
    lags_used: int


class PanelUnitRootFirstGenResult(BaseModel):
    """Batteria di prima generazione (Levin-Lin-Chu, Im-Pesaran-Shin, Maddala-Wu) sotto indipendenza cross-section."""
    variable: str
    deterministic: Literal["c", "ct"]
    n_entities: int
    mean_t: float
    llc_t_star: Optional[float] = None
    llc_p_value: Optional[float] = None
    llc_reject_unit_root_5pct: Optional[bool] = None
    ips_t_bar: Optional[float] = None
    ips_w_tbar: Optional[float] = None
    ips_p_value: Optional[float] = None
    ips_reject_unit_root_5pct: Optional[bool] = None
    mw_fisher_stat: float
    mw_df: int
    mw_p_value: float
    mw_reject_unit_root_5pct: bool
    unit_results: List[PanelUnitRootUnitResult] = Field(default_factory=list)
    verdict: Literal["STATIONARY", "NON_STATIONARY_UNIT_ROOT", "MIXED_EVIDENCE"]
    rationale: str


class PANICFactorTestResult(BaseModel):
    """Esito del test di radice unitaria su un singolo fattore comune estratto via PCA (Bai & Ng 2004)."""
    factor_index: int
    adf_stat: float
    p_value: float
    is_stationary_5pct: bool


class PanelUnitRootSecondGenResult(BaseModel):
    """Test di seconda generazione PANIC (Bai & Ng 2004) e CIPS (Pesaran 2007) in presenza di fattori comuni."""
    variable: str
    deterministic: Literal["c", "ct"]
    n_factors: int
    factor_selection_criterion: str
    pre_pca_csd: CrossSectionalDependenceResult
    post_pca_csd: CrossSectionalDependenceResult
    factor_tests: List[PANICFactorTestResult] = Field(default_factory=list)
    all_factors_stationary_5pct: bool
    idiosyncratic_mw_stat: float
    idiosyncratic_mw_df: int
    idiosyncratic_mw_p_value: float
    idiosyncratic_stationary_5pct: bool
    cips_stat: Optional[float] = None
    cips_crit_5pct: Optional[float] = None
    cips_stationary_5pct: Optional[bool] = None
    overall_stationary_5pct: bool
    rationale: str


class HanckSimesResult(BaseModel):
    """Test di intersezione basato su Simes (Hanck 2013) robusto alla dipendenza cross-section."""
    n_units: int
    simes_p_value: float
    reject_5pct: bool
    reject_10pct: bool
    min_individual_p: float = 1.0


class PanelLPHorizonPoint(BaseModel):
    """Stima puntuale e bande al 90% e 95% (Newey-West e Driscoll-Kraay) per singolo orizzonte LP."""
    horizon: int
    n_obs: int
    irf: float
    se_nw: float
    nw_low90: float
    nw_up90: float
    nw_low95: float
    nw_up95: float
    se_scc: float
    scc_low90: float
    scc_up90: float
    scc_low95: float
    scc_up95: float
    pesaran_cd_stat: Optional[float] = None
    pesaran_cd_p: Optional[float] = None
    irf_cum: Optional[float] = None
    se_nw_cum_approx: Optional[float] = None
    se_scc_cum_approx: Optional[float] = None


class PanelLPEquivalenceCheck(BaseModel):
    """Verifica numerica dell'equivalenza algebrica tra LP in differenze cumulate e in livelli."""
    horizon: int
    beta_route_a: float
    beta_route_b: float
    abs_diff: float


class PanelLPSuiteResult(BaseModel):
    """Suite completa Panel Local Projections (baseline, varianti A-D e timing sensitivity)."""
    sd_shock_baseline_h0: float
    baseline_1pp: List[PanelLPHorizonPoint] = Field(default_factory=list)
    baseline_1sd: List[PanelLPHorizonPoint] = Field(default_factory=list)
    variant_a_growth: List[PanelLPHorizonPoint] = Field(default_factory=list)
    variant_b_level_tariff: List[PanelLPHorizonPoint] = Field(default_factory=list)
    variant_c_level_output: List[PanelLPHorizonPoint] = Field(default_factory=list)
    variant_d_tariff_path: List[PanelLPHorizonPoint] = Field(default_factory=list)
    timing_lagged_shock: List[PanelLPHorizonPoint] = Field(default_factory=list)
    level_output_equivalence: List[PanelLPEquivalenceCheck] = Field(default_factory=list)


class PanelADLIRFPoint(BaseModel):
    """Singolo orizzonte dell'IRF bootstrap parametrica di un modello Panel ADL."""
    horizon: int
    irf: float
    low90: float
    up90: float
    low95: float
    up95: float


class PanelADLLongRunResult(BaseModel):
    """Moltiplicatore di lungo periodo con intervalli bootstrap al 90% e 95%."""
    estimate: float
    low90: float
    up90: float
    low95: float
    up95: float


class PanelADLVariantResult(BaseModel):
    """Risultato completo di una variante Panel ADL con diagnostiche e IRF NW/SCC."""
    n_obs: int
    n_entities: int
    n_periods: int
    pesaran_cd: Optional[CrossSectionalDependenceResult] = None
    irf_level_nw: List[PanelADLIRFPoint] = Field(default_factory=list)
    irf_level_scc: List[PanelADLIRFPoint] = Field(default_factory=list)
    long_run_nw: Optional[PanelADLLongRunResult] = None
    long_run_scc: Optional[PanelADLLongRunResult] = None


class PanelDynamicsResult(BaseModel):
    """Dossier integrato dell'econometria panel dinamica (Hanck, LP e ADL)."""
    adf_battery: Dict[str, Dict] = Field(default_factory=dict)
    lp_suite: Optional[PanelLPSuiteResult] = None
    adl_suite: Dict[str, PanelADLVariantResult] = Field(default_factory=dict)
    summary_text: str = ""


class PanelEconometricsResult(BaseModel):
    """Dossier completo dell'analisi econometrica longitudinale panel."""
    structure: PanelStructureSummary
    dependent_var: str
    regressors: List[str] = Field(default_factory=list)
    pooled_ols: Optional[PanelEstimatorResult] = None
    between: Optional[PanelEstimatorResult] = None
    within_oneway: Optional[PanelEstimatorResult] = None
    within_twoway: Optional[PanelEstimatorResult] = None
    random_effects_oneway: Optional[PanelEstimatorResult] = None
    random_effects_twoway: Optional[PanelEstimatorResult] = None
    ccep: Optional[PanelEstimatorResult] = None
    mean_group: Optional[PanelEstimatorResult] = None
    ccemg: Optional[PanelEstimatorResult] = None
    f_test_individual: Optional[PanelFTestResult] = None
    f_test_time: Optional[PanelFTestResult] = None
    hausman_oneway: Optional[HausmanTestResult] = None
    hausman_twoway: Optional[HausmanTestResult] = None
    csd_on_dependent: Optional[CrossSectionalDependenceResult] = None
    csd_on_fe_residuals: Optional[CrossSectionalDependenceResult] = None
    slope_homogeneity: Optional[SlopeHomogeneityResult] = None
    unit_root_first_gen: Dict[str, PanelUnitRootFirstGenResult] = Field(default_factory=dict)
    unit_root_second_gen: Dict[str, PanelUnitRootSecondGenResult] = Field(default_factory=dict)
    recommended_estimator: Literal[
        "POOLED_OLS",
        "RANDOM_EFFECTS_ONEWAY",
        "FIXED_EFFECTS_ONEWAY",
        "RANDOM_EFFECTS_TWOWAY",
        "FIXED_EFFECTS_TWOWAY",
        "CCEP",
        "CCEMG",
    ]
    selection_diagnostics: List[IdentificationGateDiagnostic] = Field(default_factory=list)
    dynamics: Optional[PanelDynamicsResult] = None
    summary_text: str
