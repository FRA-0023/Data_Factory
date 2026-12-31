"""
Moduli econometrici dinamici per dati panel:
- Test di intersezione di Hanck (2013) Simes e batteria di robustezza ADF per paese
- Matrici di covarianza panel Newey-West (vcovNW) e Driscoll-Kraay (vcovSCC)
- Panel Local Projections (baseline Furceri et al. 2022, varianti A-D, timing sensitivity)
- Panel ADL (4 varianti) con IRF via bootstrap parametrico (bande 90% e 95%)
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller

from worker.panel.core import _solve_ols_matrices
from worker.panel.diagnostics import compute_pesaran_cd


def run_hanck_simes_test(p_values: Sequence[float], alpha: float = 0.05) -> Dict[str, Any]:
    """
    Test di intersezione basato su Simes (Hanck 2013, Econometric Reviews):
    ordina i p-value individuali p_(1) <= ... <= p_(N) e calcola
    p_Simes = min_i (N * p_(i) / i). Robusto alla dipendenza cross-section arbitraria.
    """
    clean = sorted(float(max(min(p, 1.0), 1e-15)) for p in p_values if np.isfinite(p))
    n = len(clean)
    if n == 0:
        return {"n_units": 0, "simes_p_value": 1.0, "reject_5pct": False, "reject_10pct": False}
    adjusted = [n * p / (idx + 1) for idx, p in enumerate(clean)]
    simes_p = float(min(1.0, min(adjusted)))
    return {
        "n_units": n,
        "simes_p_value": simes_p,
        "reject_5pct": bool(simes_p < 0.05),
        "reject_10pct": bool(simes_p < 0.10),
        "reject_alpha": bool(simes_p < alpha),
        "min_individual_p": float(clean[0]),
    }


def _adf_single_series(
    vals: np.ndarray,
    spec: Literal["c", "ct"] = "ct",
    autolag: Optional[Literal["BIC", "AIC"]] = "BIC",
    fixed_lag: Optional[int] = None,
    max_lag: int = 4,
) -> Tuple[float, float, int]:
    clean = np.asarray(vals, dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) < 8 or float(np.std(clean)) < 1e-12:
        return 0.0, 1.0, 0
    allowed_max = max(0, min(max_lag, (len(clean) // 3) - 2, len(clean) - 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if fixed_lag is not None:
            lag_use = min(fixed_lag, allowed_max)
            res_adf = adfuller(clean, maxlag=lag_use, regression=spec, autolag=None)
        else:
            res_adf = adfuller(clean, maxlag=allowed_max, regression=spec, autolag=autolag)
        stat, pval, usedlag = res_adf[0], res_adf[1], res_adf[2]
    return float(stat), float(pval), int(usedlag)


def run_country_adf_battery(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    variable: str,
    min_obs: int = 10,
    max_lag: int = 4,
) -> Dict[str, Any]:
    """
    Esegue ADF per singolo paese su quattro specificazioni:
    1) baseline: intercetta + trend ('ct'), lag BIC (0-4)
    2) intercetta sola ('c'), lag BIC (0-4)
    3) intercetta + trend ('ct'), lag fisso 1
    4) intercetta + trend ('ct'), lag AIC (0-4)
    5) differenze prime ('c'), lag BIC (0-4)
    """
    work = df[[entity_col, time_col, variable]].replace([np.inf, -np.inf], np.nan).dropna().sort_values([entity_col, time_col])
    all_entities = sorted(df[entity_col].unique().tolist())

    flagged_short: List[Dict[str, Any]] = []
    usable_series: Dict[Any, np.ndarray] = {}
    grouped_series = {ent: grp[variable].values.astype(float) for ent, grp in work.groupby(entity_col, sort=False)}
    for ent in all_entities:
        vals = grouped_series.get(ent, np.empty(0, dtype=float))
        if len(vals) < min_obs:
            flagged_short.append({"entity": str(ent), "n_obs": int(len(vals))})
        else:
            usable_series[ent] = vals

    specs: Dict[str, Dict[str, Any]] = {
        "baseline_ct_bic": {"spec": "ct", "autolag": "BIC", "fixed_lag": None, "diff": False},
        "intercept_c_bic": {"spec": "c", "autolag": "BIC", "fixed_lag": None, "diff": False},
        "fixed_lag1_ct": {"spec": "ct", "autolag": None, "fixed_lag": 1, "diff": False},
        "aic_ct": {"spec": "ct", "autolag": "AIC", "fixed_lag": None, "diff": False},
        "first_diff_c_bic": {"spec": "c", "autolag": "BIC", "fixed_lag": None, "diff": True},
    }

    results: Dict[str, Any] = {
        "variable": variable,
        "total_entities": len(all_entities),
        "usable_entities": len(usable_series),
        "flagged_too_few_obs": flagged_short,
        "specifications": {},
    }

    for spec_name, cfg in specs.items():
        unit_rows: List[Dict[str, Any]] = []
        pvals: List[float] = []
        for ent, vals in usable_series.items():
            series = np.diff(vals) if cfg["diff"] else vals
            if len(series) < (7 if cfg["diff"] else 8):
                continue
            stat, pval, lag_used = _adf_single_series(
                series,
                spec=cfg["spec"],
                autolag=cfg["autolag"],
                fixed_lag=cfg["fixed_lag"],
                max_lag=max_lag,
            )
            unit_rows.append(
                {
                    "entity": str(ent),
                    "n_obs": int(len(series)),
                    "adf_stat": stat,
                    "p_value": pval,
                    "lags_used": lag_used,
                    "reject_5pct": bool(pval < 0.05),
                    "reject_10pct": bool(pval < 0.10),
                }
            )
            pvals.append(pval)

        n_u = len(pvals)
        mw_stat = float(-2.0 * sum(math.log(max(p, 1e-15)) for p in pvals)) if n_u else 0.0
        mw_df = 2 * n_u
        mw_p = float(stats.chi2.sf(mw_stat, mw_df)) if n_u else 1.0
        hanck = run_hanck_simes_test(pvals)

        rej5 = sum(1 for p in pvals if p < 0.05)
        rej10 = sum(1 for p in pvals if p < 0.10)
        results["specifications"][spec_name] = {
            "n_tested": n_u,
            "reject_5pct_count": rej5,
            "reject_5pct_share": round(rej5 / max(n_u, 1), 4),
            "reject_10pct_count": rej10,
            "reject_10pct_share": round(rej10 / max(n_u, 1), 4),
            "maddala_wu_stat": mw_stat,
            "maddala_wu_df": mw_df,
            "maddala_wu_p_value": mw_p,
            "hanck_simes": hanck,
            "unit_results": unit_rows,
        }

    return results


def _twoway_within_demean(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    cols: Sequence[str],
    tol: float = 1e-12,
    max_iter: int = 500,
) -> np.ndarray:
    """
    Proiezione alternata two-way within su pannello anche sbilanciato,
    converge alla soluzione esatta dei minimi quadrati con effetti fissi paese e anno.
    """
    if df.empty:
        return np.empty((0, len(cols)), dtype=float)
    arr = df[list(cols)].values.astype(float).copy()
    if not np.all(np.isfinite(arr)):
        return arr
    ent_codes = pd.Categorical(df[entity_col]).codes
    time_codes = pd.Categorical(df[time_col]).codes
    n_ent = int(ent_codes.max() + 1)
    n_time = int(time_codes.max() + 1)

    ent_counts = np.bincount(ent_codes, minlength=n_ent).astype(float)
    time_counts = np.bincount(time_codes, minlength=n_time).astype(float)
    ent_counts = np.maximum(ent_counts, 1.0)
    time_counts = np.maximum(time_counts, 1.0)

    for _ in range(max_iter):
        prev = arr.copy()
        for c in range(arr.shape[1]):
            ent_sums = np.bincount(ent_codes, weights=arr[:, c], minlength=n_ent)
            arr[:, c] -= (ent_sums / ent_counts)[ent_codes]
            time_sums = np.bincount(time_codes, weights=arr[:, c], minlength=n_time)
            arr[:, c] -= (time_sums / time_counts)[time_codes]
        if float(np.max(np.abs(arr - prev))) < tol:
            break
    return arr


def _fit_twoway_fe_with_covs(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    y_col: str,
    x_cols: Sequence[str],
    maxlag: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Stima panel Within Two-Way FE e calcola le matrici di covarianza
    Newey-West (vcovNW) e Driscoll-Kraay (vcovSCC) allineate a plm.
    """
    work = df[[entity_col, time_col, y_col, *x_cols]].dropna().sort_values([entity_col, time_col]).reset_index(drop=True)
    n_obs = len(work)
    n_ent = int(work[entity_col].nunique())
    n_time = int(work[time_col].nunique())
    k = len(x_cols)

    dem = _twoway_within_demean(work, entity_col, time_col, [y_col, *x_cols])
    y_dem = dem[:, 0]
    X_dem = dem[:, 1:]

    beta, xtx_inv, resid, _ = _solve_ols_matrices(X_dem, y_dem)
    df_resid = max(n_obs - n_ent - n_time + 1 - k, 1)

    # Default maxlag di plm: floor(T_max^(1/4))
    t_counts = work.groupby(entity_col)[time_col].count()
    t_max = int(t_counts.max()) if len(t_counts) else n_time
    lag_nw = int(math.floor(t_max ** 0.25)) if maxlag is None else int(maxlag)
    lag_scc = int(math.floor(n_time ** 0.25)) if maxlag is None else int(maxlag)

    # Newey-West panel (vcovNW): HAC intra-individuo con kernel di Bartlett
    scores = X_dem * resid[:, None]
    meat_nw = scores.T @ scores
    ent_groups = work.groupby(entity_col, sort=False).indices
    for _, idx in ent_groups.items():
        s_i = scores[idx]
        t_i = len(s_i)
        if t_i <= 1 or lag_nw <= 0:
            continue
        for lag in range(1, min(lag_nw, t_i - 1) + 1):
            w = 1.0 - lag / (lag_nw + 1.0)
            g_l = s_i[lag:].T @ s_i[:-lag]
            meat_nw += w * (g_l + g_l.T)
    cov_nw = xtx_inv @ meat_nw @ xtx_inv

    # Driscoll-Kraay (vcovSCC): somma cross-section degli score per t, poi HAC temporale
    unique_times = np.sort(work[time_col].unique())
    time_to_pos = {t: i for i, t in enumerate(unique_times)}
    h_t = np.zeros((len(unique_times), k), dtype=float)
    t_idx = work[time_col].map(time_to_pos).values
    for c in range(k):
        h_t[:, c] = np.bincount(t_idx, weights=scores[:, c], minlength=len(unique_times))

    meat_scc = h_t.T @ h_t
    t_len = len(unique_times)
    if t_len > 1 and lag_scc > 0:
        for lag in range(1, min(lag_scc, t_len - 1) + 1):
            w = 1.0 - lag / (lag_scc + 1.0)
            g_l = h_t[lag:].T @ h_t[:-lag]
            meat_scc += w * (g_l + g_l.T)
    cov_scc = xtx_inv @ meat_scc @ xtx_inv

    # Pesaran CD sui residui
    res_df = work[[entity_col, time_col]].copy()
    res_df["_resid"] = resid
    csd = compute_pesaran_cd(res_df, entity_col, time_col, "_resid", label="residuals")

    return {
        "n_obs": n_obs,
        "n_entities": n_ent,
        "n_periods": n_time,
        "df_resid": df_resid,
        "terms": list(x_cols),
        "coef": beta,
        "cov_nw": cov_nw,
        "cov_scc": cov_scc,
        "se_nw": np.sqrt(np.clip(np.diag(cov_nw), 0.0, None)),
        "se_scc": np.sqrt(np.clip(np.diag(cov_scc), 0.0, None)),
        "resid": resid,
        "work_df": work,
        "pesaran_cd": csd.model_dump() if csd else None,
    }


def _prepare_panel_lags_and_leads(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    max_horizon: int = 5,
) -> pd.DataFrame:
    """Prepara differenze prime, lag (1..3) e lead (0..max_horizon) rispettando il pannello."""
    work = df.sort_values([entity_col, time_col]).copy()
    g = work.groupby(entity_col, sort=False)

    for v in ["lnGDP", "Tariff", "TB", "lnREER"]:
        work[f"d_{v}"] = g[v].diff(1)
        for lag in range(1, 4):
            work[f"{v}_L{lag}"] = g[v].shift(lag)
            work[f"d_{v}_L{lag}"] = g[f"d_{v}"].shift(lag)

    for h in range(0, max_horizon + 1):
        work[f"lnGDP_lead{h}"] = g["lnGDP"].shift(-h)
        work[f"dlnGDP_lead{h}"] = g["d_lnGDP"].shift(-h)
        work[f"cum_lnGDP_h{h}"] = work[f"lnGDP_lead{h}"] - work["lnGDP_L1"]
        work[f"Tariff_lead{h}"] = g["Tariff"].shift(-h)
        work[f"cum_Tariff_h{h}"] = work[f"Tariff_lead{h}"] - work["Tariff_L1"]

    return work


def _extract_irf_row(
    h: int,
    fit: Dict[str, Any],
    shock_term: str,
    shock_scale: float = 1.0,
) -> Dict[str, Any]:
    idx = fit["terms"].index(shock_term)
    b = float(fit["coef"][idx]) * shock_scale
    se_nw = float(fit["se_nw"][idx]) * shock_scale
    se_scc = float(fit["se_scc"][idx]) * shock_scale
    return {
        "horizon": h,
        "n_obs": fit["n_obs"],
        "irf": b,
        "se_nw": se_nw,
        "nw_low90": b - 1.65 * se_nw,
        "nw_up90": b + 1.65 * se_nw,
        "nw_low95": b - 1.96 * se_nw,
        "nw_up95": b + 1.96 * se_nw,
        "se_scc": se_scc,
        "scc_low90": b - 1.65 * se_scc,
        "scc_up90": b + 1.65 * se_scc,
        "scc_low95": b - 1.96 * se_scc,
        "scc_up95": b + 1.96 * se_scc,
        "pesaran_cd_stat": fit["pesaran_cd"]["pesaran_cd_stat"] if fit["pesaran_cd"] else None,
        "pesaran_cd_p": fit["pesaran_cd"]["p_value"] if fit["pesaran_cd"] else None,
    }


def run_panel_lp_suite(
    df: pd.DataFrame,
    entity_col: str = "CountryID",
    time_col: str = "TimeID",
    max_horizon: int = 5,
) -> Dict[str, Any]:
    """
    Stima la suite completa di Panel Local Projections:
    - Baseline (Furceri et al. 2022, Fig 1 Panel A), 1pp e 1SD
    - Variante A: Growth LP (cumulata)
    - Variante B: Level-tariff shock (Tariff_t + 3 lag)
    - Variante C: Level-output LP + verifica equivalenza algebrica (a) vs (b)
    - Variante D: Tariff path (Tariff_{t+h} - Tariff_{t-1})
    - Timing sensitivity: shock ritardato d_Tariff_{t-1}
    """
    work = _prepare_panel_lags_and_leads(df, entity_col, time_col, max_horizon=max_horizon)
    base_controls = [
        "d_Tariff_L1", "d_Tariff_L2",
        "d_lnGDP_L1", "d_lnGDP_L2",
        "d_TB_L1", "d_TB_L2",
        "d_lnREER_L1", "d_lnREER_L2",
    ]
    base_x = ["d_Tariff", *base_controls]

    # Calcolo sd(d_Tariff) sul campione effettivo della baseline h=0
    h0_fit = _fit_twoway_fe_with_covs(work, entity_col, time_col, "cum_lnGDP_h0", base_x)
    sd_dtariff_h0 = float(h0_fit["work_df"]["d_Tariff"].std(ddof=1))

    baseline_1pp: List[Dict[str, Any]] = []
    baseline_1sd: List[Dict[str, Any]] = []
    variant_a_growth: List[Dict[str, Any]] = []
    variant_b_level_tariff: List[Dict[str, Any]] = []
    variant_c_level_output: List[Dict[str, Any]] = []
    variant_d_tariff_path: List[Dict[str, Any]] = []
    timing_lagged_shock: List[Dict[str, Any]] = []
    equiv_checks: List[Dict[str, Any]] = []

    level_tariff_x = [
        "Tariff", "Tariff_L1", "Tariff_L2", "Tariff_L3",
        "d_lnGDP_L1", "d_lnGDP_L2", "d_TB_L1", "d_TB_L2", "d_lnREER_L1", "d_lnREER_L2",
    ]
    level_output_x = [
        "d_Tariff", "d_Tariff_L1", "d_Tariff_L2",
        "lnGDP_L1", "lnGDP_L2", "lnGDP_L3",
        "d_TB_L1", "d_TB_L2", "d_lnREER_L1", "d_lnREER_L2",
    ]
    timing_x = [
        "d_Tariff_L1", "d_Tariff_L2",
        "d_lnGDP_L1", "d_lnGDP_L2",
        "d_TB_L1", "d_TB_L2",
        "d_lnREER_L1", "d_lnREER_L2",
    ]

    cum_growth_irf = 0.0
    cum_var_nw = 0.0
    cum_var_scc = 0.0

    for h in range(0, max_horizon + 1):
        fit_b = _fit_twoway_fe_with_covs(work, entity_col, time_col, f"cum_lnGDP_h{h}", base_x)
        baseline_1pp.append(_extract_irf_row(h, fit_b, "d_Tariff", 1.0))
        baseline_1sd.append(_extract_irf_row(h, fit_b, "d_Tariff", sd_dtariff_h0))

        # Variante A: Growth LP (singolo orizzonte + cumulata)
        fit_a = _fit_twoway_fe_with_covs(work, entity_col, time_col, f"dlnGDP_lead{h}", base_x)
        row_a = _extract_irf_row(h, fit_a, "d_Tariff", 1.0)
        cum_growth_irf += row_a["irf"]
        cum_var_nw += row_a["se_nw"] ** 2
        cum_var_scc += row_a["se_scc"] ** 2
        row_a["irf_cum"] = cum_growth_irf
        row_a["se_nw_cum_approx"] = math.sqrt(cum_var_nw)
        row_a["se_scc_cum_approx"] = math.sqrt(cum_var_scc)
        variant_a_growth.append(row_a)

        # Variante B: Level-tariff shock
        fit_lt = _fit_twoway_fe_with_covs(work, entity_col, time_col, f"cum_lnGDP_h{h}", level_tariff_x)
        variant_b_level_tariff.append(_extract_irf_row(h, fit_lt, "Tariff", 1.0))

        # Variante C: Level-output LP
        fit_lo = _fit_twoway_fe_with_covs(work, entity_col, time_col, f"lnGDP_lead{h}", level_output_x)
        variant_c_level_output.append(_extract_irf_row(h, fit_lo, "d_Tariff", 1.0))

        # Verifica equivalenza algebrica: (a) cum_lnGDP_h + lnGDP_L1 vs (b) lnGDP_lead + lnGDP_L1
        eq_x = [*base_x, "lnGDP_L1"]
        fit_eq_a = _fit_twoway_fe_with_covs(work, entity_col, time_col, f"cum_lnGDP_h{h}", eq_x)
        fit_eq_b = _fit_twoway_fe_with_covs(work, entity_col, time_col, f"lnGDP_lead{h}", eq_x)
        b_eq_a = float(fit_eq_a["coef"][0])
        b_eq_b = float(fit_eq_b["coef"][0])
        equiv_checks.append(
            {
                "horizon": h,
                "beta_route_a": b_eq_a,
                "beta_route_b": b_eq_b,
                "abs_diff": abs(b_eq_a - b_eq_b),
            }
        )

        # Variante D: Tariff path
        fit_tp = _fit_twoway_fe_with_covs(work, entity_col, time_col, f"cum_Tariff_h{h}", base_x)
        variant_d_tariff_path.append(_extract_irf_row(h, fit_tp, "d_Tariff", 1.0))

        # Timing sensitivity: shock = d_Tariff_L1
        fit_ts = _fit_twoway_fe_with_covs(work, entity_col, time_col, f"cum_lnGDP_h{h}", timing_x)
        timing_lagged_shock.append(_extract_irf_row(h, fit_ts, "d_Tariff_L1", 1.0))

    return {
        "sd_dTariff_baseline_h0": sd_dtariff_h0,
        "baseline_1pp": baseline_1pp,
        "baseline_1sd": baseline_1sd,
        "variant_a_growth": variant_a_growth,
        "variant_b_level_tariff": variant_b_level_tariff,
        "variant_c_level_output": variant_c_level_output,
        "variant_d_tariff_path": variant_d_tariff_path,
        "timing_lagged_shock": timing_lagged_shock,
        "level_output_equivalence": equiv_checks,
    }


def _bootstrap_adl_irf(
    coef: np.ndarray,
    cov: np.ndarray,
    terms: Sequence[str],
    ar_terms: Sequence[str],
    dl_terms: Sequence[str],
    horizon: int = 6,
    input_type: Literal["pulse", "step"] = "pulse",
    cumulate: bool = False,
    shock_size: float = 1.0,
    n_draws: int = 2000,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Replica esatta di irf_ardl_panel() da PanelFunctions.R con bande 90% e 95%."""
    keep = [*ar_terms, *dl_terms]
    idx = [terms.index(t) for t in keep]
    theta = coef[idx]
    Vk = cov[np.ix_(idx, idx)]

    p = len(ar_terms)
    q = len(dl_terms) - 1

    def irf_from_theta(th: np.ndarray) -> np.ndarray:
        phi = th[:p]
        beta = th[p : p + q + 1]
        psi = np.zeros(horizon, dtype=float)
        for h in range(horizon):
            v = float(beta[h]) if h <= q else 0.0
            for m in range(1, min(h, p) + 1):
                v += float(phi[m - 1]) * psi[h - m]
            psi[h] = v
        psi = shock_size * psi
        if input_type == "step":
            psi = np.cumsum(psi)
        if cumulate:
            psi = np.cumsum(psi)
        return psi

    def lr_from_theta(th: np.ndarray) -> float:
        denom = 1.0 - float(np.sum(th[:p]))
        return float(np.sum(th[p : p + q + 1]) / denom) if abs(denom) > 1e-12 else float("nan")

    irf_hat = irf_from_theta(theta)
    lr_hat = lr_from_theta(theta)

    rng = np.random.default_rng(seed)
    sym_v = 0.5 * (Vk + Vk.T)
    try:
        chol_l = np.linalg.cholesky(sym_v)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(sym_v)
        psd = eigvecs @ np.diag(np.maximum(eigvals, 1e-12)) @ eigvecs.T
        chol_l = np.linalg.cholesky(psd)

    z = rng.standard_normal((len(theta), n_draws))
    draws = theta[:, None] + chol_l @ z
    sim = np.column_stack([irf_from_theta(draws[:, j]) for j in range(n_draws)])
    lr_draws = np.array([lr_from_theta(draws[:, j]) for j in range(n_draws)])

    rows: List[Dict[str, Any]] = []
    for h in range(horizon):
        rows.append(
            {
                "horizon": h,
                "irf": float(irf_hat[h]),
                "low90": float(np.quantile(sim[h, :], 0.05)),
                "up90": float(np.quantile(sim[h, :], 0.95)),
                "low95": float(np.quantile(sim[h, :], 0.025)),
                "up95": float(np.quantile(sim[h, :], 0.975)),
            }
        )

    return {
        "irf": rows,
        "long_run": {
            "estimate": lr_hat,
            "low90": float(np.nanquantile(lr_draws, 0.05)),
            "up90": float(np.nanquantile(lr_draws, 0.95)),
            "low95": float(np.nanquantile(lr_draws, 0.025)),
            "up95": float(np.nanquantile(lr_draws, 0.975)),
        },
    }


def run_panel_adl_suite(
    df: pd.DataFrame,
    entity_col: str = "CountryID",
    time_col: str = "TimeID",
    horizon: int = 6,
    n_draws: int = 2000,
    seed: int = 1234,
) -> Dict[str, Any]:
    """
    Stima le 4 varianti Panel ADL(2,2) con Two-Way FE, covarianze Newey-West e Driscoll-Kraay,
    diagnostiche Pesaran CD e IRF bootstrap (bande 90% e 95%).
    """
    work = _prepare_panel_lags_and_leads(df, entity_col, time_col, max_horizon=0)
    controls = ["d_TB_L1", "d_TB_L2", "d_lnREER_L1", "d_lnREER_L2"]

    specs = {
        "adl_1_dlnGDP_on_dTariff": {
            "y": "d_lnGDP",
            "ar": ["d_lnGDP_L1", "d_lnGDP_L2"],
            "dl": ["d_Tariff", "d_Tariff_L1", "d_Tariff_L2"],
            "input": "pulse",
            "cumulate": True,
            "report_growth_too": True,
        },
        "adl_2_dlnGDP_on_Tariff": {
            "y": "d_lnGDP",
            "ar": ["d_lnGDP_L1", "d_lnGDP_L2"],
            "dl": ["Tariff", "Tariff_L1", "Tariff_L2"],
            "input": "step",
            "cumulate": True,
            "report_growth_too": True,
        },
        "adl_3_lnGDP_on_dTariff": {
            "y": "lnGDP",
            "ar": ["lnGDP_L1", "lnGDP_L2"],
            "dl": ["d_Tariff", "d_Tariff_L1", "d_Tariff_L2"],
            "input": "pulse",
            "cumulate": False,
            "report_growth_too": False,
        },
        "adl_4_lnGDP_on_Tariff": {
            "y": "lnGDP",
            "ar": ["lnGDP_L1", "lnGDP_L2"],
            "dl": ["Tariff", "Tariff_L1", "Tariff_L2"],
            "input": "step",
            "cumulate": False,
            "report_growth_too": False,
        },
    }

    out: Dict[str, Any] = {}
    for name, cfg in specs.items():
        x_cols = [*cfg["ar"], *cfg["dl"], *controls]
        fit = _fit_twoway_fe_with_covs(work, entity_col, time_col, cfg["y"], x_cols)

        irf_nw = _bootstrap_adl_irf(
            fit["coef"], fit["cov_nw"], fit["terms"], cfg["ar"], cfg["dl"],
            horizon=horizon, input_type=cfg["input"], cumulate=cfg["cumulate"],
            n_draws=n_draws, seed=seed,
        )
        irf_scc = _bootstrap_adl_irf(
            fit["coef"], fit["cov_scc"], fit["terms"], cfg["ar"], cfg["dl"],
            horizon=horizon, input_type=cfg["input"], cumulate=cfg["cumulate"],
            n_draws=n_draws, seed=seed,
        )

        growth_irf_nw = None
        growth_irf_scc = None
        if cfg["report_growth_too"]:
            growth_irf_nw = _bootstrap_adl_irf(
                fit["coef"], fit["cov_nw"], fit["terms"], cfg["ar"], cfg["dl"],
                horizon=horizon, input_type=cfg["input"], cumulate=False,
                n_draws=n_draws, seed=seed,
            )
            growth_irf_scc = _bootstrap_adl_irf(
                fit["coef"], fit["cov_scc"], fit["terms"], cfg["ar"], cfg["dl"],
                horizon=horizon, input_type=cfg["input"], cumulate=False,
                n_draws=n_draws, seed=seed,
            )

        coefs = []
        for idx, term in enumerate(fit["terms"]):
            coefs.append(
                {
                    "term": term,
                    "estimate": float(fit["coef"][idx]),
                    "se_nw": float(fit["se_nw"][idx]),
                    "se_scc": float(fit["se_scc"][idx]),
                }
            )

        out[name] = {
            "n_obs": fit["n_obs"],
            "n_entities": fit["n_entities"],
            "n_periods": fit["n_periods"],
            "coefficients": coefs,
            "pesaran_cd": fit["pesaran_cd"],
            "irf_level_nw": irf_nw,
            "irf_level_scc": irf_scc,
            "irf_growth_nw": growth_irf_nw,
            "irf_growth_scc": growth_irf_scc,
        }

    return out
