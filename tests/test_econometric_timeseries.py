"""
Suite di test deterministici per il modulo econometrico delle serie storiche puntuali.
Verifica invarianza matematica e capacità diagnostica su DGP sintetici controllati:
stazionarietà I(0)/I(1)/I(2)/Trend-Stationary, selezione e walk-forward ARMA/ARIMA,
regressione spuria, Engle-Granger ECM, ARDL Bounds Test (PSS 2001), Johansen e CLI.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from worker import factory_cli
from worker.charts import ChartToolkit
from worker.econometric_timeseries import (
    check_predeterminedness,
    compute_ardl_irf_comparison,
    diagnose_spurious_regression,
    diagnose_stationarity,
    estimate_ardl_bounds_test,
    estimate_engle_granger,
    run_multivariate_timeseries,
    run_univariate_arma,
)
from worker.reporting.chart_dispatcher import parse_and_generate_charts


def _make_dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=n, freq="D")


def test_stationarity_battery_discriminates_integration_orders():
    rng = np.random.default_rng(101)
    n = 220

    # Processo AR(1) stazionario I(0)
    y_i0 = np.zeros(n)
    eps = rng.normal(0.0, 1.0, n)
    for t in range(1, n):
        y_i0[t] = 0.4 * y_i0[t - 1] + eps[t]
    prof_i0 = diagnose_stationarity(y_i0, name="stationary_ar1")
    assert prof_i0.integration_order == "I(0)"

    # Random walk puro I(1)
    y_i1 = np.cumsum(rng.normal(0.0, 1.0, n))
    prof_i1 = diagnose_stationarity(y_i1, name="random_walk")
    assert prof_i1.integration_order == "I(1)"

    # Processo integrato del secondo ordine I(2)
    y_i2 = np.cumsum(np.cumsum(np.random.default_rng(555).normal(0.0, 1.0, n)))
    prof_i2 = diagnose_stationarity(y_i2, name="integrated_order_2")
    assert prof_i2.integration_order == "I(2)"

    # Processo trend-stationary deterministico
    t_idx = np.arange(n, dtype=float)
    y_ts = 2.0 + 0.35 * t_idx + rng.normal(0.0, 1.0, n)
    prof_ts = diagnose_stationarity(y_ts, name="trend_stationary")
    assert prof_ts.integration_order == "Trend-Stationary"


def test_univariate_arma_model_selection_diagnostics_and_walk_forward():
    rng = np.random.default_rng(42)
    n = 240
    eps = rng.normal(0.0, 1.0, n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 2.0 + 0.65 * (y[t - 1] - 2.0) + eps[t] + 0.40 * eps[t - 1]

    df = pd.DataFrame({"date": _make_dates(n), "metric": y})
    res = run_univariate_arma(
        df,
        time_col="date",
        target_col="metric",
        max_p=2,
        max_q=2,
        ic="bic",
        test_ratio=0.15,
        forecast_steps=4,
    )

    assert res.stationarity.integration_order == "I(0)"
    assert res.selected_order[1] == 0
    assert res.selected_order[0] >= 1
    assert res.residual_diagnostics.white_noise_passed is True
    assert res.out_of_sample_evaluation is not None
    assert res.out_of_sample_evaluation.n_test == int(round(n * 0.15))
    assert res.out_of_sample_evaluation.beats_naive_benchmark is True
    assert res.out_of_sample_evaluation.theil_u2 < 1.0
    assert len(res.forecast_next_steps) == 4


def test_univariate_arima_handles_integrated_series():
    rng = np.random.default_rng(77)
    n = 180
    eps = rng.normal(0.0, 1.0, n)
    dy = np.zeros(n)
    for t in range(1, n):
        dy[t] = 0.55 * dy[t - 1] + eps[t]
    y = np.cumsum(dy)

    df = pd.DataFrame({"date": _make_dates(n), "price": y})
    res = run_univariate_arma(df, time_col="date", target_col="price", max_p=2, max_q=1, ic="bic")

    assert res.stationarity.integration_order == "I(1)"
    assert res.selected_order[1] == 1
    assert res.residual_diagnostics.white_noise_passed is True


def test_spurious_regression_detection_on_independent_random_walks():
    rng = np.random.default_rng(999)
    n = 200
    # Due random walk con drift indipendenti generano correlazione spuria elevata
    x = np.cumsum(0.15 + rng.normal(0.0, 1.0, n))
    y = np.cumsum(0.20 + rng.normal(0.0, 1.0, n))
    df = pd.DataFrame({"y": y, "x": x})

    profiles = {
        "y": diagnose_stationarity(y, name="y"),
        "x": diagnose_stationarity(x, name="x"),
    }
    diag = diagnose_spurious_regression(df, dependent_var="y", regressors=["x"], stationarity_profiles=profiles)

    assert diag.r_squared > 0.70
    assert diag.durbin_watson < 0.50
    assert diag.r2_exceeds_dw is True
    assert diag.residuals_stationary is False
    assert diag.spurious_regression_detected is True
    assert diag.classification == "SPURIOUS_REGRESSION"


def test_engle_granger_recovers_cointegrating_vector_and_ecm_speed():
    rng = np.random.default_rng(2026)
    n = 250
    x = np.cumsum(rng.normal(0.0, 1.0, n))
    u = np.zeros(n)
    eps = rng.normal(0.0, 0.5, n)
    for t in range(1, n):
        u[t] = 0.35 * u[t - 1] + eps[t]
    y = 3.0 + 2.5 * x + u

    df = pd.DataFrame({"y": y, "x": x})
    profiles = {
        "y": diagnose_stationarity(y, name="y"),
        "x": diagnose_stationarity(x, name="x"),
    }
    eg = estimate_engle_granger(df, dependent_var="y", regressors=["x"], stationarity_profiles=profiles)

    assert eg.is_cointegrated_5pct is True
    x_coef = next(c for c in eg.long_run_coefficients if c.term == "x")
    assert abs(x_coef.estimate - 2.5) < 0.15
    assert -1.0 < eg.ecm_speed_of_adjustment < 0.0
    assert eg.ecm_valid_convergence is True
    assert eg.half_life_periods is not None and eg.half_life_periods > 0.0


def test_ardl_bounds_test_cointegrated_dgp_and_long_run_multiplier_sign():
    rng = np.random.default_rng(314)
    n = 260
    x = np.cumsum(rng.normal(0.0, 1.0, n))
    y = np.zeros(n)
    eps = rng.normal(0.0, 0.5, n)
    # DGP esatto ECM: dY_t = 1.0 - 0.40 * (Y_{t-1} - 2.0 * X_{t-1}) + 0.50 * dX_t + eps_t
    for t in range(1, n):
        dx_t = x[t] - x[t - 1]
        dy_t = 1.0 - 0.40 * (y[t - 1] - 2.0 * x[t - 1]) + 0.50 * dx_t + eps[t]
        y[t] = y[t - 1] + dy_t

    df = pd.DataFrame({"date": _make_dates(n), "y": y, "x": x})
    multi = run_multivariate_timeseries(df, time_col="date", dependent_var="y", regressors=["x"], max_lags=3, ic="bic")

    assert multi.ardl_bounds_test is not None
    bt = multi.ardl_bounds_test
    assert bt.i2_violation_detected is False
    assert bt.cointegration_verdict == "COINTEGRATED"
    assert bt.bounds_f_stat > bt.bounds_f_crit_vals["5%"]["upper"]
    assert -0.65 < bt.speed_of_adjustment < -0.20

    # Verifica cruciale del segno positivo del moltiplicatore di lungo periodo (+2.0)
    lr_x = next(c for c in bt.long_run_coefficients if c.term == "x")
    assert abs(lr_x.estimate - 2.0) < 0.20
    assert lr_x.p_value < 0.001
    assert bt.diagnostics_passed is True
    assert multi.recommended_specification == "ARDL_UECM_COINTEGRATED"

    # Verifica convergenza con il test multivariato di Johansen
    assert multi.johansen_test is not None
    assert multi.johansen_test.cointegrating_rank_trace >= 1


def test_ardl_bounds_test_rejects_i2_series():
    rng = np.random.default_rng(555)
    n = 180
    x_i2 = np.cumsum(np.cumsum(rng.normal(0.0, 1.0, n)))
    y_i1 = np.cumsum(rng.normal(0.0, 1.0, n))
    df = pd.DataFrame({"date": _make_dates(n), "y": y_i1, "x_i2": x_i2})

    multi = run_multivariate_timeseries(df, time_col="date", dependent_var="y", regressors=["x_i2"], max_lags=2)
    assert multi.ardl_bounds_test is not None
    assert multi.ardl_bounds_test.i2_violation_detected is True
    assert "x_i2" in multi.ardl_bounds_test.i2_variables
    assert multi.ardl_bounds_test.cointegration_verdict == "INVALID_I2_SERIES"
    assert multi.recommended_specification == "DIFFERENCE_TO_STATIONARITY_I2_DETECTED"


def test_ardl_bounds_test_no_cointegration_on_independent_series():
    rng = np.random.default_rng(1234)
    n = 200
    x = np.cumsum(rng.normal(0.0, 1.0, n))
    y = np.cumsum(rng.normal(0.0, 1.0, n))
    df = pd.DataFrame({"y": y, "x": x})
    profiles = {
        "y": diagnose_stationarity(y, name="y"),
        "x": diagnose_stationarity(x, name="x"),
    }
    bt = estimate_ardl_bounds_test(df, dependent_var="y", regressors=["x"], stationarity_profiles=profiles, max_ar_lags=2, max_dl_lags=2)
    assert bt.cointegration_verdict in ("NO_COINTEGRATION", "INCONCLUSIVE")


def test_ardl_bounds_test_handles_mixed_i0_and_i1_regressors():
    rng = np.random.default_rng(707)
    n = 240
    # Regressore I(1) e regressore I(0) stazionario in un unico equilibrio ARDL
    x_i1 = np.cumsum(rng.normal(0.0, 1.0, n))
    z_i0 = np.zeros(n)
    for t in range(1, n):
        z_i0[t] = 0.3 * z_i0[t - 1] + rng.normal(0.0, 1.0)

    y = np.zeros(n)
    for t in range(1, n):
        dy = 0.5 - 0.35 * (y[t - 1] - 1.5 * x_i1[t - 1] - 0.8 * z_i0[t - 1]) + 0.4 * (x_i1[t] - x_i1[t - 1]) + rng.normal(0.0, 0.4)
        y[t] = y[t - 1] + dy

    df = pd.DataFrame({"date": _make_dates(n), "y": y, "x_i1": x_i1, "z_i0": z_i0})
    multi = run_multivariate_timeseries(df, time_col="date", dependent_var="y", regressors=["x_i1", "z_i0"], max_lags=2)

    assert multi.stationarity_profiles["x_i1"].integration_order == "I(1)"
    assert multi.stationarity_profiles["z_i0"].integration_order == "I(0)"
    assert multi.engle_granger is not None and len(multi.engle_granger.integration_warnings) >= 1
    assert multi.ardl_bounds_test is not None
    assert multi.ardl_bounds_test.cointegration_verdict == "COINTEGRATED"
    lr_x = next(c for c in multi.ardl_bounds_test.long_run_coefficients if c.term == "x_i1")
    lr_z = next(c for c in multi.ardl_bounds_test.long_run_coefficients if c.term == "z_i0")
    assert abs(lr_x.estimate - 1.5) < 0.25
    assert abs(lr_z.estimate - 0.8) < 0.35
    assert "x_i1" in multi.ardl_bounds_test.regressor_stds
    assert "z_i0" in multi.ardl_bounds_test.scaled_long_run_effects
    expected_scaled_z = lr_z.estimate * multi.ardl_bounds_test.regressor_stds["z_i0"]
    assert abs(multi.ardl_bounds_test.scaled_long_run_effects["z_i0"] - expected_scaled_z) < 1e-6


def test_factory_cli_timeseries_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(888)
    n = 150
    x = np.cumsum(rng.normal(0.0, 1.0, n))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = y[t - 1] - 0.45 * (y[t - 1] - 1.8 * x[t - 1]) + 0.3 * (x[t] - x[t - 1]) + rng.normal(0.0, 0.4)

    csv_path = tmp_path / "ts_sample.csv"
    out_path = tmp_path / "ts_out.json"
    pd.DataFrame({"date": _make_dates(n), "y": y, "x": x}).to_csv(csv_path, index=False)

    rc = factory_cli.main([
        "timeseries",
        str(csv_path),
        "--date", "date",
        "--target", "y",
        "--regressors", "x",
        "--mode", "both",
        "--max-p", "2",
        "--max-q", "1",
        "--max-lags", "2",
        "--out", str(out_path),
    ])
    assert rc == 0
    assert out_path.exists()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert "univariate_arma" in payload
    assert "multivariate_timeseries" in payload
    assert payload["multivariate_timeseries"]["ardl_bounds_test"]["cointegration_verdict"] == "COINTEGRATED"
    assert payload["multivariate_timeseries"]["predeterminedness"] is not None
    assert payload["multivariate_timeseries"]["irf_comparison"] is not None


def test_predeterminedness_detects_contemporaneous_innovation_feedback():
    rng = np.random.default_rng(404)
    n = 220
    common_shock = rng.normal(0.0, 1.0, n)
    dx = np.zeros(n)
    dy = np.zeros(n)
    for t in range(1, n):
        dx[t] = 0.3 * dx[t - 1] + common_shock[t] + 0.3 * rng.normal(0.0, 1.0)
        dy[t] = 0.2 * dy[t - 1] - 0.8 * common_shock[t] + 0.3 * rng.normal(0.0, 1.0)

    df = pd.DataFrame({"y": np.cumsum(dy), "x": np.cumsum(dx)})
    profiles = {
        "y": diagnose_stationarity(df["y"].values, name="y"),
        "x": diagnose_stationarity(df["x"].values, name="x"),
    }
    res = check_predeterminedness(df, dependent_var="y", regressors=["x"], stationarity_profiles=profiles)
    assert res.predeterminedness_violated is True
    assert res.innovation_correlations["x"] < -0.50
    assert res.innovation_p_values["x"] < 0.001


def test_engle_granger_ericsson_mackinnon_and_benchmark_speed_test():
    rng = np.random.default_rng(2027)
    n = 260
    x = np.cumsum(rng.normal(0.0, 1.0, n))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = y[t - 1] - 0.35 * (y[t - 1] - 2.0 * x[t - 1]) + 0.4 * (x[t] - x[t - 1]) + rng.normal(0.0, 0.4)

    df = pd.DataFrame({"y": y, "x": x})
    profiles = {
        "y": diagnose_stationarity(y, name="y"),
        "x": diagnose_stationarity(x, name="x"),
    }
    eg = estimate_engle_granger(df, dependent_var="y", regressors=["x"], stationarity_profiles=profiles)
    assert "5%" in eg.ecm_ericsson_mackinnon_crit
    assert eg.ecm_ericsson_mackinnon_crit["5%"] < -3.0
    assert eg.ecm_coint_rejected_5pct is True
    assert eg.ecm_benchmark_target == -0.10
    assert eg.ecm_benchmark_t_stat is not None
    assert eg.ecm_benchmark_p_value is not None
    # Velocità stimata intorno a -0.35 deve rigettare nettamente il benchmark -0.10
    assert eg.ecm_benchmark_p_value < 0.01


def test_ardl_bounds_three_step_wald_and_multiplier_validity():
    rng = np.random.default_rng(909)
    n = 250
    x_c = np.cumsum(rng.normal(0.0, 1.0, n))
    y_c = np.zeros(n)
    for t in range(1, n):
        y_c[t] = y_c[t - 1] - 0.40 * (y_c[t - 1] - 1.5 * x_c[t - 1]) + 0.5 * (x_c[t] - x_c[t - 1]) + rng.normal(0.0, 0.4)

    df_c = pd.DataFrame({"y": y_c, "x": x_c})
    prof_c = {"y": diagnose_stationarity(y_c, name="y"), "x": diagnose_stationarity(x_c, name="x")}
    bt_c = estimate_ardl_bounds_test(df_c, dependent_var="y", regressors=["x"], stationarity_profiles=prof_c, max_ar_lags=2, max_dl_lags=2)
    assert bt_c.bounds_t_verdict == "REJECT_H0"
    assert bt_c.long_run_wald_stat is not None and bt_c.long_run_wald_p_value is not None
    assert bt_c.long_run_wald_p_value < 0.01
    assert bt_c.degenerate_case_type == "NONE"
    assert bt_c.long_run_multipliers_valid is True

    # Serie I(1) indipendenti: moltiplicatori di lungo periodo non validi
    x_ind = np.cumsum(rng.normal(0.0, 1.0, n))
    y_ind = np.cumsum(rng.normal(0.0, 1.0, n))
    df_ind = pd.DataFrame({"y": y_ind, "x": x_ind})
    prof_ind = {"y": diagnose_stationarity(y_ind, name="y"), "x": diagnose_stationarity(x_ind, name="x")}
    bt_ind = estimate_ardl_bounds_test(df_ind, dependent_var="y", regressors=["x"], stationarity_profiles=prof_ind, max_ar_lags=2, max_dl_lags=2)
    assert bt_ind.long_run_multipliers_valid is False


def test_ardl_irf_comparison_and_chart_2x2():
    rng = np.random.default_rng(1111)
    n = 200
    z_i0 = np.zeros(n)
    for t in range(1, n):
        z_i0[t] = 0.5 * z_i0[t - 1] + rng.normal(0.0, 1.0)
    dy = np.zeros(n)
    for t in range(1, n):
        dy[t] = 0.3 * dy[t - 1] - 1.2 * z_i0[t] + 0.6 * z_i0[t - 1] + rng.normal(0.0, 0.5)
    df = pd.DataFrame({"date": _make_dates(n), "y": np.cumsum(dy), "z": z_i0})
    profiles = {
        "y": diagnose_stationarity(df["y"].values, name="y"),
        "z": diagnose_stationarity(df["z"].values, name="z"),
    }

    irf = compute_ardl_irf_comparison(
        df[["y", "z"]], dependent_var="y", regressors=["z"], stationarity_profiles=profiles, shock_var="z", horizon=24
    )
    assert len(irf.horizons) == 25
    assert len(irf.stationary_growth_transitory) == 25
    assert len(irf.levels_level_permanent) == 25

    toolkit = ChartToolkit()
    exhibit = toolkit.plot_irf_comparison_2x2(irf)
    assert "chart" in exhibit and len(exhibit["chart"]) > 100

    dispatched = parse_and_generate_charts(
        toolkit,
        [{"type": "ardl_irf_comparison", "primary_col": "date", "secondary_col": "y", "group_col": "z", "cols": ["z"], "horizon": 24}],
        df,
        {"year_col": "date", "metric_col": "y"},
    )
    assert len(dispatched) == 1 and "chart" in dispatched[0]


def test_arma_grid_boundary_expansion_cusum_hump_and_drift_break():
    rng = np.random.default_rng(202611)
    n = 200
    # Processo AR(2) passato con griglia iniziale stretta max_p=1: deve auto-espandere per evitare bordo
    eps = rng.normal(0.0, 1.0, n)
    y_ar2 = np.zeros(n)
    for t in range(2, n):
        y_ar2[t] = 0.55 * y_ar2[t - 1] + 0.25 * y_ar2[t - 2] + eps[t]
    df_ar2 = pd.DataFrame({"date": _make_dates(n), "val": y_ar2})
    res_exp = run_univariate_arma(df_ar2, time_col="date", target_col="val", max_p=1, max_q=0, d=0, ic="aic")
    assert res_exp.effective_grid_max[0] >= 2
    assert res_exp.selected_order[0] >= 2
    assert "rumore bianco confermato" not in res_exp.summary_text
    assert "nessuna evidenza di autocorrelazione residua" in res_exp.summary_text
    assert res_exp.residual_diagnostics.cusum_stat is not None
    assert res_exp.residual_diagnostics.cusum_peak_index is not None

    # Random walk con forte rallentamento del drift a metà campione (analogo INDPRO USA pre/post-2000)
    dy_brk = np.concatenate([
        3.5 + rng.normal(0.0, 1.2, 120),
        0.2 + rng.normal(0.0, 1.2, 120),
    ])
    y_brk = np.cumsum(dy_brk)
    prof_brk = diagnose_stationarity(y_brk, name="ip_broken_drift")
    assert prof_brk.integration_order == "I(1)"
    assert prof_brk.drift_significant_under_unit_root is True
    assert prof_brk.drift_break_detected is True
    assert prof_brk.drift_break_p_value is not None and prof_brk.drift_break_p_value < 0.01


def test_part2_feedback_mackinnon_spurious_theta_inf_selective_extension_and_lag0_guard():
    rng = np.random.default_rng(20261128)
    n = 240

    # 1. Tre random walk indipendenti (K=3): la soglia di MacKinnon al 5% (circa -3.76) è molto più
    # severa del Dickey-Fuller univariato (-2.86) e la diagnosi cita l'inconsistenza di beta_hat.
    x1 = np.cumsum(0.10 + rng.normal(0.0, 1.0, n))
    x2 = np.cumsum(-0.05 + rng.normal(0.0, 1.0, n))
    y_sp = np.cumsum(0.15 + rng.normal(0.0, 1.0, n))
    df_sp = pd.DataFrame({"y": y_sp, "x1": x1, "x2": x2})
    profs_sp = {c: diagnose_stationarity(df_sp[c].values, name=c) for c in ["y", "x1", "x2"]}
    diag_sp = diagnose_spurious_regression(df_sp, dependent_var="y", regressors=["x1", "x2"], stationarity_profiles=profs_sp)
    assert diag_sp.residual_adf.spec == "n"
    assert diag_sp.residual_adf.critical_values["5%"] < -3.60
    assert "inconsistente" in diag_sp.rationale

    # 2. Engle-Granger ECM usa theta_inf asintotico (-3.2145 per K=2, trend='c' e -3.6892 per trend='ct')
    # e espone il p-value di Breusch-Godfrey.
    eg_c = estimate_engle_granger(df_sp[["y", "x1"]], dependent_var="y", regressors=["x1"], trend="c")
    eg_ct = estimate_engle_granger(df_sp[["y", "x1"]], dependent_var="y", regressors=["x1"], trend="ct")
    assert abs(eg_c.ecm_ericsson_mackinnon_crit["5%"] - (-3.2145)) < 1e-4
    assert abs(eg_ct.ecm_ericsson_mackinnon_crit["5%"] - (-3.6892)) < 1e-4
    assert eg_c.ecm_breusch_godfrey_p_value is not None

    # 3. Estensione selettiva solo sul regressore che tocca il bordo e guardia di assorbimento outlier al lag 0
    z_fast = rng.normal(0.0, 1.0, n)
    w_slow = np.cumsum(rng.normal(0.0, 1.0, n))
    # Shock simultaneo estremo tipo lockdown (aprile 2020) assorbito contemporaneamente da w_slow al lag 0
    lockdown_idx = 160
    dw = np.diff(w_slow, prepend=w_slow[0])
    dw[lockdown_idx] += 28.0
    w_slow = np.cumsum(dw)

    y_ardl = np.zeros(n)
    for t in range(3, n):
        dy_t = (
            -0.35 * (y_ardl[t - 1] - 1.2 * w_slow[t - 1])
            - 2.0 * (w_slow[t] - w_slow[t - 1])
            + 0.75 * (w_slow[t - 2] - w_slow[t - 3])
            + 0.4 * z_fast[t]
            + rng.normal(0.0, 0.35)
        )
        y_ardl[t] = y_ardl[t - 1] + dy_t

    df_ext = pd.DataFrame({"date": _make_dates(n), "y": y_ardl, "w_slow": w_slow, "z_fast": z_fast})
    profs_ext = {c: diagnose_stationarity(df_ext[c].values, name=c) for c in ["y", "w_slow", "z_fast"]}
    predet = check_predeterminedness(df_ext, dependent_var="y", regressors=["w_slow", "z_fast"], stationarity_profiles=profs_ext)
    assert predet.predeterminedness_violated is True

    bt_ext = estimate_ardl_bounds_test(
        df_ext[["y", "w_slow", "z_fast"]],
        dependent_var="y",
        regressors=["w_slow", "z_fast"],
        stationarity_profiles=profs_ext,
        max_ar_lags=2,
        max_dl_lags=1,
        ic="aic",
        predeterminedness_violated=True,
    )
    # w_slow tocca max_dl_lags=1 e viene esteso selettivamente oltre il bordo iniziale
    assert bt_ext.effective_grid_max["w_slow"] > 1
    assert bt_ext.lag0_max_cooks_d is not None and bt_ext.lag0_max_cooks_d > 0.5
    assert bt_ext.lag0_outlier_absorption_ratio is not None and bt_ext.lag0_outlier_absorption_ratio > 2.0
    assert bt_ext.lag0_absorption_warning is True


