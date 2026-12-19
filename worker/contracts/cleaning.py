"""
Contratti tipizzati per la pulizia dati, protocolli ODCS e audit di attrito.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from worker.contracts.econometrics import MulticollinearityPair


class FeasibilityRule(BaseModel):
    column: str
    operator: Literal[">", ">=", "<", "<=", "==", "!=", "between", "in", "not_null"]
    value: Optional[Any] = None
    upper_value: Optional[float] = None
    rationale: str = ""


class ODCSContract(BaseModel):
    """Contratto dichiarativo ODCS v3.2 per l'esecuzione a 4 gate della pulizia dati."""
    contract_id: str = "odcs_default_v3"
    domain: str = "general_economic"
    primary_keys: List[str] = Field(default_factory=list)
    target_col: Optional[str] = None
    estimation_columns: List[str] = Field(default_factory=list, description="Variabili su cui applicare listwise complete-case al Gate 3")
    feasibility_rules: List[FeasibilityRule] = Field(default_factory=list)
    outlier_policy: Literal["preserve_tails", "winsorize_1_99", "iqr_trim_3x"] = "preserve_tails"
    outlier_columns: List[str] = Field(default_factory=list)
    max_target_drift_pct: float = Field(default=15.0, ge=0.0, le=100.0)
    normalize_column_names: bool = True
    replace_sentinels: bool = True
    sentinel_values: List[str] = Field(default_factory=lambda: ["-999", "-999.0", "n/a", "na", "null", "none", "?", ""])
    human_labels: Dict[str, str] = Field(default_factory=dict)


class AttritionStage(BaseModel):
    stage_order: int
    gate_name: str
    rows_before: int
    rows_after: int
    rows_dropped: int
    retained_pct: float
    rationale: str


class AttritionLedger(BaseModel):
    contract_id: str
    raw_rows: int
    final_rows: int
    overall_retained_pct: float
    target_col: Optional[str] = None
    target_mean_before_gate3: Optional[float] = None
    target_mean_after_gate3: Optional[float] = None
    target_drift_pct: float = 0.0
    drift_within_bounds: bool = True
    max_allowed_drift_pct: float = 15.0
    sample_sha256: str
    attrition_csv_path: Optional[str] = None
    clean_file_path: Optional[str] = None
    stages: List[AttritionStage] = Field(default_factory=list)

    def add_identification_stage(
        self,
        gate_name: str,
        rows_after: int,
        rationale: str = "",
    ) -> AttritionStage:
        """
        Aggiunge deterministicamente uno stadio econometrico condizionale (es. rimozione singleton FEs,
        supporto comune in matching) calcolando rows_dropped e retained_pct rispetto al campione grezzo.
        """
        rows_before = self.final_rows if not self.stages else self.stages[-1].rows_after
        rows_dropped = max(0, rows_before - rows_after)
        retained_pct = round(100.0 * rows_after / max(1, self.raw_rows), 2)
        new_order = len(self.stages) + 1
        stage = AttritionStage(
            stage_order=new_order,
            gate_name=gate_name,
            rows_before=rows_before,
            rows_after=rows_after,
            rows_dropped=rows_dropped,
            retained_pct=retained_pct,
            rationale=rationale,
        )
        self.stages.append(stage)
        self.final_rows = rows_after
        self.overall_retained_pct = retained_pct
        return stage


class ColumnHygieneIssue(BaseModel):
    column: str = Field(..., description="Nome della colonna affetta da anomalia")
    issue_type: str = Field(..., description="Tipologia anomalia")
    detail: str = Field(..., description="Descrizione tecnica dell'anomalia rilevata")


class HygieneDiagnostic(BaseModel):
    total_rows: int = Field(..., description="Numero totale di record nel file grezzo")
    total_cols: int = Field(..., description="Numero di colonne censite")
    is_pre_cleaned: bool = Field(..., description="True se il dataset risulta formalmente integro")
    issues: List[ColumnHygieneIssue] = Field(default_factory=list, description="Lista delle anomalie riscontrate")
    feature_roles: Dict[str, List[str]] = Field(default_factory=dict, description="Mappatura dei ruoli semantici")
    eda_summary: str = Field(..., description="Sintesi diagnostica testuale")


class CleaningDirectives(BaseModel):
    """Direttive configurabili per la bonifica deterministica del dataset."""
    strip_column_names: bool = Field(default=True, description="Normalizza spazi e caratteri nei nomi colonna")
    replace_sentinels: bool = Field(default=True, description="Sostituisce -999, 'N/A', '?' con NaN")
    sentinel_values: List[str] = Field(default_factory=lambda: ["-999", "-999.0", "n/a", "na", "null", "none", "?", ""])
    cast_numeric_strings: bool = Field(default=True, description="Converte valute e numeri formattati come stringhe")
    cast_datetime_strings: bool = Field(default=True, description="Converte stringhe data in timestamp ISO")
    drop_zero_variance: bool = Field(default=True, description="Rimuove colonne costanti con varianza nulla")
    drop_surrogate_keys: bool = Field(default=True, description="Rimuove colonne indice o ID surrogati privi di segnale")
    clip_outliers: bool = Field(default=False, description="Esegue Winsorization (1 e 99 percentile) sulle continue")
    track_imputations: bool = Field(default=True, description="Crea flag booleana {col}_is_imputed per i valori mancanti trattati")


class CleaningAudit(BaseModel):
    raw_rows: int
    raw_cols: int
    clean_rows: int
    clean_cols: int
    dropped_columns: List[str] = Field(default_factory=list)
    modified_columns: List[str] = Field(default_factory=list)
    imputed_columns: List[str] = Field(default_factory=list)
    outliers_clipped_columns: List[str] = Field(default_factory=list)
    transformations_applied: List[str] = Field(default_factory=list)
    clean_file_path: Optional[str] = None


class ModelingRecipe(BaseModel):
    """Contratto di handoff verso pipeline di Machine Learning."""
    target_column: Optional[str] = None
    problem_type: str = Field(..., description="binary_classification, multiclass_classification, regression, clustering")
    recommended_features: List[str] = Field(default_factory=list)
    features_to_exclude: List[str] = Field(default_factory=list)
    multicollinear_pairs: List[MulticollinearityPair] = Field(default_factory=list)
    class_imbalance_ratio: Optional[float] = None
    target_p_values: Dict[str, float] = Field(default_factory=dict, description="P-value del test di significatività per ciascuna feature")
