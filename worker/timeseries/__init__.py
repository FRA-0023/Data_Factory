"""
Motore deterministico di econometria per serie storiche puntuali (univariata e multivariata).
Package modularizzato con interfaccia unificata retrocompatibile.
"""

from worker.timeseries.cointegration import (
    EM_CRIT_TABLE_CASE3,
    EM_CRIT_TABLE_CASE4,
    PSS_T_BOUNDS_CASE3,
    estimate_ardl_bounds_test,
    estimate_engle_granger,
    run_johansen_test,
)
from worker.timeseries.diagnostics import (
    check_predeterminedness,
    diagnose_spurious_regression,
)
from worker.timeseries.pipeline import (
    compute_ardl_irf_comparison,
    run_multivariate_timeseries,
)
from worker.timeseries.stationarity import (
    diagnose_stationarity,
    prepare_time_series_frame,
)
from worker.timeseries.univariate import run_univariate_arma

__all__ = [
    "EM_CRIT_TABLE_CASE3",
    "EM_CRIT_TABLE_CASE4",
    "PSS_T_BOUNDS_CASE3",
    "check_predeterminedness",
    "compute_ardl_irf_comparison",
    "diagnose_spurious_regression",
    "diagnose_stationarity",
    "estimate_ardl_bounds_test",
    "estimate_engle_granger",
    "prepare_time_series_frame",
    "run_johansen_test",
    "run_multivariate_timeseries",
    "run_univariate_arma",
]
