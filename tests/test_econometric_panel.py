"""
Suite di test deterministici per il modulo di econometria panel (worker/econometric_panel.py).
Verifica esattezza matematica e capacità diagnostica su DGP controllati:
- Equivalenza numerica esatta Within FE vs LSDV ed esclusione variabili time-invariant
- Endogeneità alpha_i ~ x_it: bias di POLS/RE, consistenza FE, selezione Hausman & Mundlak
- Esogeneità alpha_i perp x_it: efficienza Swamy-Arora RE, limiti theta->0 e theta->1
- Two-Way FE su pannelli sbilanciati (proiezione FWL vs dummy esplicite) e F-test temporale
- Dipendenza cross-section (Pesaran CD), eterogeneità pendenze (Pesaran-Yamagata), CCEP e CCEMG
- Test radice unitaria panel di 1a generazione (LLC, IPS, Maddala-Wu) e 2a generazione (PANIC, CIPS)
- Integrazione CLI (`factory_cli.py panel`), `attach_modular_analytics`, grafici e provenance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from worker import factory_cli
from worker.charts import ChartToolkit
from worker.contracts import EconometricDossier
from worker.econometric_engine import EconometricEngine
from worker.econometric_panel import (
    estimate_between,
    estimate_pooled_ols,
    estimate_random_effects,
    estimate_within_fe,
    prepare_panel_frame,
    run_panel_econometrics,
    run_panel_unit_root_first_gen,
    run_panel_unit_root_second_gen,
)
from worker.provenance import harvest_dossier_numbers, harvest_dossier_p_values
from worker.reporting.chart_dispatcher import parse_and_generate_charts
from worker.taxonomy import SemanticSchemaMapper


def _coef_map(est_res) -> dict:
    return {c.term: c for c in est_res.coefficients}


def test_within_fe_matches_explicit_lsdv_and_drops_time_invariant():
    rng = np.random.default_rng(101)
    n_ent, n_t = 12, 8
    rows = []
    for i in range(n_ent):
        alpha_i = rng.normal(0.0, 2.0)
        school_i = 10.0 + (i % 5)
        for t in range(n_t):
            x1 = rng.normal(0.0, 1.0) + 0.3 * alpha_i
            x2 = rng.normal(0.0, 1.0)
            y = alpha_i + 2.5 * x1 - 1.2 * x2 + 0.5 * school_i + rng.normal(0.0, 0.4)
            rows.append({"id": f"u_{i}", "year": 2010 + t, "y": y, "x1": x1, "x2": x2, "school": school_i})
    df = pd.DataFrame(rows)

    clean_df, struct = prepare_panel_frame(df, "id", "year", "y", ["x1", "x2", "school"])
    assert struct.is_balanced is True
    assert struct.time_invariant_regressors == ["school"]
    assert struct.time_varying_regressors == ["x1", "x2"]

    fe_out = estimate_within_fe(clean_df, struct, "y", ["x1", "x2", "school"], effect="oneway", cluster_se=False)
    assert fe_out is not None
    fe_res, _, _, sigma2_eps, cov_cls = fe_out
    assert fe_res.dropped_time_invariant == ["school"]
    assert fe_res.df_resid == (n_ent * n_t) - n_ent - 2

    # Verifica identità algebrica esatta con LSDV (N dummy individuali esplicite)
    dummies = pd.get_dummies(clean_df["id"], dtype=float).values
    X_lsdv = np.hstack([dummies, clean_df[["x1", "x2"]].values])
    y_vec = clean_df["y"].values
    beta_lsdv = np.linalg.solve(X_lsdv.T @ X_lsdv, X_lsdv.T @ y_vec)
    resid_lsdv = y_vec - X_lsdv @ beta_lsdv
    s2_lsdv = float(np.sum(resid_lsdv ** 2)) / (len(clean_df) - n_ent - 2)

    cmap = _coef_map(fe_res)
    assert np.isclose(cmap["x1"].estimate, beta_lsdv[-2], atol=1e-10)
    assert np.isclose(cmap["x2"].estimate, beta_lsdv[-1], atol=1e-10)
    assert np.isclose(sigma2_eps, s2_lsdv, atol=1e-10)
    assert np.all(np.isfinite(cov_cls))


def test_endogeneity_bias_detected_by_hausman_and_mundlak_selects_fixed_effects():
    rng = np.random.default_rng(202)
    n_ent, n_t = 40, 10
    rows = []
    for i in range(n_ent):
        alpha_i = rng.normal(0.0, 3.0)
        for t in range(n_t):
            # Forte correlazione positiva tra effetto inosservato alpha_i e x1
            x1 = 0.85 * alpha_i + rng.normal(0.0, 0.7)
            x2 = rng.normal(0.0, 1.0)
            y = alpha_i + 1.5 * x1 - 0.8 * x2 + rng.normal(0.0, 0.5)
            rows.append({"firm": f"f_{i}", "year": 2015 + t, "y": y, "x1": x1, "x2": x2})
    df = pd.DataFrame(rows)

    res = run_panel_econometrics(df, "firm", "year", "y", ["x1", "x2"], run_unit_roots=False)
    assert res.f_test_individual is not None and res.f_test_individual.reject_h0_5pct is True
    assert res.hausman_oneway is not None
    assert res.hausman_oneway.chi2_stat > 5.0
    assert res.hausman_oneway.matrix_inversion_method == "standard"
    assert res.hausman_oneway.reject_h0_5pct is True
    assert res.hausman_oneway.mundlak_reject_h0_5pct is True
    assert res.recommended_estimator == "FIXED_EFFECTS_ONEWAY"

    # Pooled OLS sovrastima beta_1 per bias da variabile omessa alpha_i, mentre Within FE recupera 1.5
    b_pols = _coef_map(res.pooled_ols)["x1"].estimate
    b_fe = _coef_map(res.within_oneway)["x1"].estimate
    assert b_pols > 2.0
    assert abs(b_fe - 1.5) < 0.08


def test_exogeneity_selects_random_effects_and_verifies_theta_limits():
    rng = np.random.default_rng(303)
    n_ent, n_t = 50, 8
    rows = []
    for i in range(n_ent):
        alpha_i = rng.normal(0.0, 2.5)
        const_i = rng.normal(0.0, 1.0)
        for t in range(n_t):
            # x1 ortogonale ad alpha_i
            x1 = rng.normal(0.0, 1.0)
            y = 1.0 + alpha_i + 2.0 * x1 + 0.9 * const_i + rng.normal(0.0, 0.8)
            rows.append({"id": i, "t": t, "y": y, "x1": x1, "const_i": const_i})
    df = pd.DataFrame(rows)

    res = run_panel_econometrics(df, "id", "t", "y", ["x1", "const_i"], run_unit_roots=False)
    assert res.random_effects_oneway is not None
    re_map = _coef_map(res.random_effects_oneway)
    assert "const_i" in re_map
    assert abs(re_map["x1"].estimate - 2.0) < 0.15
    assert abs(re_map["const_i"].estimate - 0.9) < 0.35
    assert 0.5 < res.random_effects_oneway.theta_mean < 1.0
    assert res.hausman_oneway is not None and res.hausman_oneway.reject_h0_5pct is False
    assert res.recommended_estimator == "RANDOM_EFFECTS_ONEWAY"

    # Verifica limite sigma_alpha -> 0: theta -> 0 e RE converge a Pooled OLS
    rows_no_alpha = []
    for i in range(30):
        for t in range(6):
            x1 = rng.normal(0.0, 1.0)
            y = 1.0 + 1.8 * x1 + rng.normal(0.0, 1.0)
            rows_no_alpha.append({"id": i, "t": t, "y": y, "x1": x1})
    df0 = pd.DataFrame(rows_no_alpha)
    c0, s0 = prepare_panel_frame(df0, "id", "t", "y", ["x1"])
    pols0, _, _ = estimate_pooled_ols(c0, s0, "y", ["x1"], cluster_se=False)
    bt0 = estimate_between(c0, s0, "y", ["x1"])
    fe0 = estimate_within_fe(c0, s0, "y", ["x1"], cluster_se=False)
    re0 = estimate_random_effects(c0, s0, "y", ["x1"], sigma2_eps=fe0[3], sigma2_between=bt0[1], cluster_se=False)
    assert re0 is not None
    assert re0[0].theta_mean < 0.15
    assert abs(_coef_map(re0[0])["x1"].estimate - _coef_map(pols0)["x1"].estimate) < 0.05


def test_twoway_fe_fwl_exact_on_unbalanced_panel_with_time_shocks():
    rng = np.random.default_rng(404)
    n_ent, n_t = 18, 10
    lambda_t = np.linspace(-2.0, 3.0, n_t)
    rows = []
    for i in range(n_ent):
        alpha_i = rng.normal(0.0, 1.5)
        for t in range(n_t):
            # Rimuove qualche osservazione per rendere il pannello intenzionalmente sbilanciato
            if (i + t) % 11 == 0 and t not in (0, 9):
                continue
            x1 = 0.6 * lambda_t[t] + 0.4 * alpha_i + rng.normal(0.0, 0.6)
            y = alpha_i + lambda_t[t] + 1.75 * x1 + rng.normal(0.0, 0.35)
            rows.append({"id": f"e_{i}", "period": 2000 + t, "y": y, "x1": x1})
    df = pd.DataFrame(rows)

    clean_df, struct = prepare_panel_frame(df, "id", "period", "y", ["x1"])
    assert struct.is_balanced is False

    fe2_out = estimate_within_fe(clean_df, struct, "y", ["x1"], effect="twoway", cluster_se=False)
    assert fe2_out is not None
    fe2_res, _, _, _, _ = fe2_out

    # Confronto esatto con LSDV completo (dummy entità + dummy temporali senza prima colonna)
    d_ent = pd.get_dummies(clean_df["id"], dtype=float).values
    d_tim = pd.get_dummies(clean_df["period"], drop_first=True, dtype=float).values
    X_full = np.hstack([d_ent, d_tim, clean_df[["x1"]].values])
    b_full = np.linalg.solve(X_full.T @ X_full, X_full.T @ clean_df["y"].values)
    assert np.isclose(_coef_map(fe2_res)["x1"].estimate, b_full[-1], atol=1e-9)

    full_res = run_panel_econometrics(df, "id", "period", "y", ["x1"], run_unit_roots=False)
    assert full_res.f_test_time is not None and full_res.f_test_time.reject_h0_5pct is True
    assert full_res.recommended_estimator == "FIXED_EFFECTS_TWOWAY"


def test_common_factor_csd_slope_heterogeneity_ccep_and_ccemg():
    rng = np.random.default_rng(505)
    n_ent, n_t = 20, 35
    f_t = np.cumsum(rng.normal(0.0, 0.5, n_t))
    rows = []
    betas_true = []
    for i in range(n_ent):
        alpha_i = rng.normal(0.0, 1.0)
        gamma_i = rng.uniform(0.5, 2.5)
        beta_i = 2.0 + rng.normal(0.0, 0.8)
        betas_true.append(beta_i)
        for t in range(n_t):
            # Il fattore comune F_t entra sia in x1 (endogeneità da fattore comune) sia in y
            x1 = 0.7 * gamma_i * f_t[t] + rng.normal(0.0, 0.7)
            y = alpha_i + gamma_i * f_t[t] + beta_i * x1 + rng.normal(0.0, 0.4)
            rows.append({"country": f"C{i:02d}", "t": t, "y": y, "x1": x1})
    df = pd.DataFrame(rows)

    res = run_panel_econometrics(df, "country", "t", "y", ["x1"], run_unit_roots=False)
    assert res.csd_on_fe_residuals is not None
    assert res.csd_on_fe_residuals.csd_detected_5pct is True
    assert res.slope_homogeneity is not None
    assert res.slope_homogeneity.reject_homogeneity_5pct is True
    assert res.ccemg is not None and res.ccep is not None and res.mean_group is not None
    assert res.recommended_estimator == "CCEMG"

    true_mean_beta = float(np.mean(betas_true))
    b_ccemg = _coef_map(res.ccemg)["x1"].estimate
    assert abs(b_ccemg - true_mean_beta) < 0.25


def test_panel_unit_root_first_gen_discriminates_stationary_vs_unit_root():
    rng = np.random.default_rng(608)
    n_ent, n_t = 20, 50
    rows_stat, rows_rw = [], []
    for i in range(n_ent):
        mu_i = rng.normal(0.0, 1.5)
        y_s = np.zeros(n_t)
        y_r = np.zeros(n_t)
        eps = rng.normal(0.0, 1.0, n_t)
        for t in range(1, n_t):
            y_s[t] = mu_i + 0.35 * (y_s[t - 1] - mu_i) + eps[t]
            y_r[t] = y_r[t - 1] + eps[t]
        for t in range(n_t):
            rows_stat.append({"id": i, "t": t, "val": y_s[t]})
            rows_rw.append({"id": i, "t": t, "val": y_r[t]})

    ur_stat = run_panel_unit_root_first_gen(pd.DataFrame(rows_stat), "id", "t", "val", deterministic="c")
    assert ur_stat.mw_reject_unit_root_5pct is True
    assert ur_stat.ips_reject_unit_root_5pct is True
    assert ur_stat.llc_reject_unit_root_5pct is True
    assert ur_stat.verdict == "STATIONARY"

    ur_rw = run_panel_unit_root_first_gen(pd.DataFrame(rows_rw), "id", "t", "val", deterministic="c")
    assert ur_rw.mw_reject_unit_root_5pct is False
    assert ur_rw.ips_reject_unit_root_5pct is False
    assert ur_rw.llc_reject_unit_root_5pct is False
    assert ur_rw.verdict == "NON_STATIONARY_UNIT_ROOT"


def test_panel_unit_root_second_gen_panic_and_cips_with_common_factor():
    rng = np.random.default_rng(709)
    n_ent, n_t = 20, 60
    # Caso A: Fattore comune I(1) e componente idiosincratica I(0) -> PANIC rileva non-stazionarietà via F_t
    common_rw = np.cumsum(rng.normal(0.0, 1.0, n_t))
    rows_a = []
    rows_b = []
    for i in range(n_ent):
        lam_i = rng.uniform(0.8, 1.6)
        e_i = np.zeros(n_t)
        eps = rng.normal(0.0, 0.4, n_t)
        for t in range(1, n_t):
            e_i[t] = 0.25 * e_i[t - 1] + eps[t]
        y_a = lam_i * common_rw + e_i
        # Caso B: Fattore comune I(1) + componente idiosincratica I(1) -> sia PANIC sia CIPS rifiutano stazionarietà
        e_rw = np.cumsum(rng.normal(0.0, 0.6, n_t))
        y_b = lam_i * common_rw + e_rw
        for t in range(n_t):
            rows_a.append({"country": f"C{i:02d}", "t": t, "rate": y_a[t]})
            rows_b.append({"country": f"C{i:02d}", "t": t, "rate": y_b[t]})

    panic_a = run_panel_unit_root_second_gen(pd.DataFrame(rows_a), "country", "t", "rate", deterministic="c", n_factors=1)
    assert panic_a.n_factors == 1
    assert panic_a.pre_pca_csd.csd_detected_5pct is True
    assert abs(panic_a.post_pca_csd.avg_pair_corr) < abs(panic_a.pre_pca_csd.avg_pair_corr)
    assert panic_a.idiosyncratic_stationary_5pct is True
    assert panic_a.all_factors_stationary_5pct is False
    assert panic_a.overall_stationary_5pct is False

    panic_b = run_panel_unit_root_second_gen(pd.DataFrame(rows_b), "country", "t", "rate", deterministic="c", n_factors=1)
    assert panic_b.idiosyncratic_stationary_5pct is False
    assert panic_b.overall_stationary_5pct is False
    assert panic_b.cips_stat is not None and panic_b.cips_stationary_5pct is False


def test_panel_cli_modular_analytics_chart_and_provenance(tmp_path: Path):
    rng = np.random.default_rng(808)
    rows = []
    for i in range(15):
        alpha_i = rng.normal(0.0, 2.0)
        for t in range(12):
            x1 = 0.7 * alpha_i + rng.normal(0.0, 0.8)
            y = alpha_i + 1.9 * x1 + rng.normal(0.0, 0.4)
            rows.append({"entity_id": f"E{i}", "year": 2010 + t, "y": y, "x1": x1})
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "panel.csv"
    df.to_csv(csv_path, index=False)

    dossier_path = tmp_path / "dossier.json"
    out_panel = tmp_path / "panel_out.json"
    mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="panel", lang="it")
    dossier_path.write_text(dossier.model_dump_json(), encoding="utf-8")

    rc = factory_cli.main([
        "panel",
        str(csv_path),
        "--entity", "entity_id",
        "--time", "year",
        "--target", "y",
        "--regressors", "x1",
        "--dossier", str(dossier_path),
        "--out", str(out_panel),
    ])
    assert rc == 0
    assert out_panel.exists()
    enriched = EconometricDossier.model_validate_json(dossier_path.read_text(encoding="utf-8"))
    assert enriched.panel_econometrics is not None
    assert enriched.panel_econometrics.hausman_oneway is not None
    assert enriched.panel_econometrics.hausman_oneway.reject_h0_5pct is True
    assert enriched.panel_econometrics.recommended_estimator == "FIXED_EFFECTS_ONEWAY"

    # Verifica harvest numerico e p-value per il gate anti-ghost
    nums = harvest_dossier_numbers(enriched)
    pvals = harvest_dossier_p_values(enriched)
    assert len(nums) > 10
    assert len(pvals) > 0

    # Verifica integrazione modulare e chart forest plot
    dossier2 = EconometricEngine.attach_modular_analytics(
        EconometricEngine.compute_dossier(df, mapping, dataset_name="panel", lang="it"),
        df,
        module="panel",
        panel={"entity_col": "entity_id", "time_col": "year", "dependent_var": "y", "regressors": "x1"},
    )
    assert dossier2.panel_econometrics is not None

    tk = ChartToolkit()
    exhibits = parse_and_generate_charts(
        tk,
        [{"type": "panel_estimator_comparison", "panel_econometrics": enriched.panel_econometrics, "target_term": "x1"}],
        df,
        {"entity_col": "entity_id", "year_col": "year", "metric_col": "y"},
    )
    assert len(exhibits) == 1
    assert isinstance(exhibits[0]["chart"], str) and len(exhibits[0]["chart"]) > 100
