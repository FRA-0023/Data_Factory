"""
Contratti Pydantic v2 per la data quality tabellare e l'audit relazionale di database e collezioni multi-tabella.
Fornisce un manifest deterministico anti-allucinazione su schemi, chiavi primarie/esterne, orfani e cardinalita dei join.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class DataQualityIssue(BaseModel):
    severity: Literal["info", "warning", "critical"]
    table: str
    column: Optional[str] = None
    check_type: str
    message: str
    metric_value: Optional[float] = None


class ColumnQualityProfile(BaseModel):
    name: str
    dtype: str
    null_count: int
    null_pct: float
    distinct_count: int
    uniqueness_ratio: float
    is_constant: bool = False
    is_candidate_pk: bool = False
    min_val: Optional[str] = None
    max_val: Optional[str] = None
    sample_values: List[str] = Field(default_factory=list)


class SchemaDriftReport(BaseModel):
    expected_columns: List[str] = Field(default_factory=list)
    actual_columns: List[str] = Field(default_factory=list)
    missing_columns: List[str] = Field(default_factory=list)
    extra_columns: List[str] = Field(default_factory=list)
    dtype_mismatches: Dict[str, str] = Field(default_factory=dict)
    has_drift: bool = False


class TableSchemaProfile(BaseModel):
    table_name: str
    row_count: int
    column_count: int
    duplicate_row_count: int = 0
    duplicate_row_pct: float = 0.0
    declared_pk: List[str] = Field(default_factory=list)
    pk_duplicate_count: int = 0
    pk_null_count: int = 0
    pk_valid: Optional[bool] = None
    candidate_pks: List[str] = Field(default_factory=list)
    temporal_column: Optional[str] = None
    temporal_monotonic_increasing: Optional[bool] = None
    temporal_gap_count: Optional[int] = None
    quality_score: float = 100.0
    columns: List[ColumnQualityProfile] = Field(default_factory=list)
    schema_drift: Optional[SchemaDriftReport] = None
    issues: List[DataQualityIssue] = Field(default_factory=list)


class ForeignKeyAudit(BaseModel):
    child_table: str
    child_column: str
    parent_table: str
    parent_column: str
    origin: Literal["declared", "explicit", "inferred"] = "declared"
    child_non_null_count: int
    child_null_count: int
    orphan_row_count: int
    orphan_distinct_count: int
    orphan_pct: float
    referential_integrity_passed: bool
    cardinality: Literal["1:1", "1:N", "N:1", "M:N", "empty"]
    join_explosion_risk: bool = False
    mermaid_relation: str


class RelationalSchemaAudit(BaseModel):
    source_type: Literal["sqlite", "tabular_collection", "dataframe_map"]
    source_label: str
    table_count: int
    total_rows: int
    tables: List[TableSchemaProfile] = Field(default_factory=list)
    foreign_keys: List[ForeignKeyAudit] = Field(default_factory=list)
    overall_quality_score: float = 100.0
    referential_integrity_passed: bool = True
    join_explosion_risk_detected: bool = False
    issues: List[DataQualityIssue] = Field(default_factory=list)
    mermaid_er_diagram: str = ""
    schema_markdown: str = ""
    ground_truth_facts: List[str] = Field(default_factory=list)
