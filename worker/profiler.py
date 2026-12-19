"""
Shim di retrocompatibilita per worker.profiler.
Reindirizza in modo trasparente al package modulare worker.profiling.
"""

from worker.profiling import (
    TEMPORAL_AND_INDEX_KEYWORDS,
    TARGET_RISK_KEYWORDS,
    FINANCIAL_VALUE_KEYWORDS,
    OPERATIONAL_FRICTION_KEYWORDS,
    DEMOGRAPHIC_KEYWORDS,
    infer_unit,
    is_index_or_temporal_col,
    load_csv_memory_safe,
    DataProfiler,
)

__all__ = [
    "TEMPORAL_AND_INDEX_KEYWORDS",
    "TARGET_RISK_KEYWORDS",
    "FINANCIAL_VALUE_KEYWORDS",
    "OPERATIONAL_FRICTION_KEYWORDS",
    "DEMOGRAPHIC_KEYWORDS",
    "infer_unit",
    "is_index_or_temporal_col",
    "load_csv_memory_safe",
    "DataProfiler",
]
