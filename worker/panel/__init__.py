"""
Motore deterministico di econometria per dati panel longitudinali in Data Factory OS.
Package modularizzato con interfaccia unificata retrocompatibile.
"""

from worker.panel.core import prepare_panel_frame
from worker.panel.diagnostics import (
    compute_pesaran_cd,
    run_f_test_individual,
    run_f_test_time,
    run_hausman_and_mundlak,
)
from worker.panel.estimators import (
    estimate_between,
    estimate_pooled_ols,
    estimate_random_effects,
    estimate_within_fe,
)
from worker.panel.heterogeneous import (
    estimate_ccemg,
    estimate_ccep,
    estimate_mean_group,
    run_pesaran_yamagata_test,
)
from worker.panel.dynamics import (
    run_country_adf_battery,
    run_hanck_simes_test,
    run_panel_adl_suite,
    run_panel_lp_suite,
)
from worker.panel.pipeline import run_panel_econometrics
from worker.panel.unit_root import (
    run_panel_unit_root_first_gen,
    run_panel_unit_root_second_gen,
)

__all__ = [
    "compute_pesaran_cd",
    "estimate_between",
    "estimate_ccemg",
    "estimate_ccep",
    "estimate_mean_group",
    "estimate_pooled_ols",
    "estimate_random_effects",
    "estimate_within_fe",
    "prepare_panel_frame",
    "run_country_adf_battery",
    "run_f_test_individual",
    "run_f_test_time",
    "run_hanck_simes_test",
    "run_hausman_and_mundlak",
    "run_panel_adl_suite",
    "run_panel_econometrics",
    "run_panel_lp_suite",
    "run_panel_unit_root_first_gen",
    "run_panel_unit_root_second_gen",
    "run_pesaran_yamagata_test",
]
