"""
Facade retrocompatibile per il motore di econometria panel.
Le implementazioni modulari risiedono in worker/panel/.
"""

from worker.panel import (
    compute_pesaran_cd,
    estimate_between,
    estimate_ccemg,
    estimate_ccep,
    estimate_mean_group,
    estimate_pooled_ols,
    estimate_random_effects,
    estimate_within_fe,
    prepare_panel_frame,
    run_f_test_individual,
    run_f_test_time,
    run_hausman_and_mundlak,
    run_panel_econometrics,
    run_panel_unit_root_first_gen,
    run_panel_unit_root_second_gen,
    run_pesaran_yamagata_test,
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
    "run_f_test_individual",
    "run_f_test_time",
    "run_hausman_and_mundlak",
    "run_panel_econometrics",
    "run_panel_unit_root_first_gen",
    "run_panel_unit_root_second_gen",
    "run_pesaran_yamagata_test",
]
