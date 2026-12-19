"""
Facade retrocompatibile per il motore di econometria delle serie storiche.
Le implementazioni modulari risiedono in worker/timeseries/.
"""

from worker.timeseries import (
    EM_CRIT_TABLE_CASE3,
    EM_CRIT_TABLE_CASE4,
    PSS_T_BOUNDS_CASE3,
    check_predeterminedness,
    compute_ardl_irf_comparison,
    diagnose_spurious_regression,
    diagnose_stationarity,
    estimate_ardl_bounds_test,
    estimate_engle_granger,
    prepare_time_series_frame,
    run_johansen_test,
    run_multivariate_timeseries,
    run_univariate_arma,
)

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
