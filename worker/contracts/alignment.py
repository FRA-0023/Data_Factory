"""
Contratti tipizzati per l'allineamento temporale e l'audit dei requisiti esogeni.
"""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class TemporalSpan(BaseModel):
    start_date: str
    end_date: str
    total_calendar_days: int
    observed_periods: int


class ExogenousRequirement(BaseModel):
    ticker: str
    role: str
    rationale: str
    required_start: str
    required_end: str
    local_path: Optional[str] = None
    has_local_file: bool = False
    covered_start: Optional[str] = None
    covered_end: Optional[str] = None
    is_fully_covered: bool = False
    gap_description: Optional[str] = None


class AlignmentAuditReport(BaseModel):
    dataset_name: str
    internal_span: TemporalSpan
    estimation_buffer_days: int
    post_event_buffer_days: int
    effective_required_span: TemporalSpan
    requirements: List[ExogenousRequirement] = Field(default_factory=list)
    fully_aligned: bool = False
    summary_text: str = ""
