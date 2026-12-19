"""
Contratti tipizzati per la formalizzazione delle domande di ricerca, piani operativi e valutazione empirica.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ResearchQuestionType(str, Enum):
    DESCRIPTIVE = "descriptive"
    DIAGNOSTIC_ASSOCIATIVE = "diagnostic_associative"
    CAUSAL_INFERENCE = "causal_inference"
    PREDICTIVE_SEGMENTATION = "predictive_segmentation"
    PRESCRIPTIVE_OPTIMIZATION = "prescriptive_optimization"


class FalsificationCriterion(BaseModel):
    metric: str = Field(description="Nome della metrica da testare (es. p_value, att_estimate, cohen_d, vif_max, r_squared, discount_elasticity_r)")
    operator: Literal["<", "<=", ">", ">=", "==", "!=", "between"]
    threshold: float
    upper_threshold: Optional[float] = None
    reject_null_if: bool = Field(default=True, description="True se il soddisfacimento della condizione rigetta H0 in favore di H1")
    rationale: str = ""


class ResearchQuestion(BaseModel):
    id: str = Field(description="Identificativo univoco, es. RQ1, RQ2")
    title: str = Field(description="Titolo sintetico dell'indagine")
    question: str = Field(description="Formulazione formale della domanda di ricerca")
    type: ResearchQuestionType
    target_variable: str = Field(description="Variabile dipendente o metrica di interesse (Y)")
    treatment_or_exposure: Optional[str] = Field(default=None, description="Variabile chiave di policy, trattamento o esposizione (D/X)")
    covariates: List[str] = Field(default_factory=list, description="Controlli o covariate esogene (Z)")
    forbidden_controls: List[str] = Field(default_factory=list, description="Collisori o mediatori espressamente vietati per evitare distorsioni")
    unit_of_analysis: str = Field(default="observation", description="Unita statistica (es. firm, customer, transaction)")
    temporal_granularity: str = Field(default="cross_sectional", description="daily, monthly, quarterly, annual, cross_sectional")
    null_hypothesis: str = Field(description="Ipotesi nulla formale (H0)")
    alternative_hypothesis: str = Field(description="Ipotesi alternativa formale (H1)")
    falsification_criteria: List[FalsificationCriterion] = Field(default_factory=list)
    recommended_estimator: str = Field(
        default="ols_hc3",
        description="ols_hc3, callaway_santanna_did, local_rdd, rfm_segmentation, timeseries_decomposition, unit_economics_pareto, simpson_variance_decomposition, gini_concentration",
    )


class ResearchProtocol(BaseModel):
    study_id: str
    title: str
    domain: str = "general_economic"
    business_context: str
    research_questions: List[ResearchQuestion] = Field(default_factory=list)
    required_exogenous_tickers: List[str] = Field(default_factory=list)
    max_allowed_selection_drift_pct: float = Field(default=15.0, ge=0.0, le=100.0)
    significance_level: float = Field(default=0.05, gt=0.0, lt=1.0)
    multicollinearity_vif_threshold: float = Field(default=5.0, gt=1.0)
    requires_high_dimensional_fes: bool = Field(default=False, description="Trigger per attivare il tracking dei singleton fixed effects nell'attrito")
    requires_common_support: bool = Field(default=False, description="Trigger per attivare il tracking del supporto comune (matching/trimming)")


class OperationalTask(BaseModel):
    task_id: str
    phase: str
    title: str
    rq_refs: List[str] = Field(default_factory=list)
    action_type: Literal[
        "CONTRACT_CLEANING",
        "DATA_ACQUISITION",
        "TEMPORAL_ALIGNMENT",
        "ECONOMETRIC_ESTIMATION",
        "ROBUSTNESS_AUDIT",
        "DELIVERABLE_SYNTHESIS",
    ]
    description: str
    cli_command: str
    required_inputs: List[str] = Field(default_factory=list)
    expected_outputs: List[str] = Field(default_factory=list)
    success_criteria: str
    pre_conditions: List[str] = Field(default_factory=list)


class OperationalPhase(BaseModel):
    phase_id: str
    phase_name: str
    purpose: str
    tasks: List[OperationalTask] = Field(default_factory=list)


class ResearchExecutionPlan(BaseModel):
    study_id: str
    study_title: str
    dataset_path: str
    compiled_at: str
    total_phases: int
    total_tasks: int
    phases: List[OperationalPhase] = Field(default_factory=list)
    execution_graph_summary: List[str] = Field(default_factory=list)


class QuestionEvaluationVerdict(str, Enum):
    CONFIRMED = "CONFIRMED"
    FALSIFIED = "FALSIFIED"
    INCONCLUSIVE = "INCONCLUSIVE"


class QuestionEvaluationResult(BaseModel):
    rq_id: str
    title: str
    verdict: QuestionEvaluationVerdict
    observed_statistic: Optional[float] = None
    statistic_name: Optional[str] = None
    p_value: Optional[float] = None
    standard_error: Optional[float] = None
    criteria_evaluated: List[Dict[str, Any]] = Field(default_factory=list)
    falsification_verdict_rationale: str
    executive_statement: str


class ResearchProtocolEvaluation(BaseModel):
    study_id: str
    evaluated_at: str
    dataset_name: str
    sample_sha256: Optional[str] = None
    evaluations: List[QuestionEvaluationResult] = Field(default_factory=list)
    all_confirmed: bool
    summary_prose: str
