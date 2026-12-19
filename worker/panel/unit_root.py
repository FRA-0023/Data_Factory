"""Test di radice unitaria panel di 1a generazione (LLC, IPS, Maddala-Wu) e 2a generazione (PANIC, CIPS)."""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller

from worker.contracts.panel_econometrics import (
    PANICFactorTestResult,
    PanelUnitRootFirstGenResult,
    PanelUnitRootSecondGenResult,
    PanelUnitRootUnitResult,
)

from worker.panel.core import _interp_table, _solve_ols_matrices
from worker.panel.diagnostics import compute_pesaran_cd


# Momenti a campione finito (E[t_iT], Var[t_iT]) da Im, Pesaran & Shin (2003, Table 3)
# per p=0 con sola costante ('c') e costante + trend ('ct').
_IPS_MOMENTS_C: Dict[int, Tuple[float, float]] = {
    10: (-1.504, 1.069),
    15: (-1.514, 0.923),
    20: (-1.520, 0.858),
    25: (-1.524, 0.822),
    30: (-1.526, 0.799),
    40: (-1.529, 0.775),
    50: (-1.531, 0.761),
    70: (-1.532, 0.745),
    100: (-1.533, 0.735),
}

_IPS_MOMENTS_CT: Dict[int, Tuple[float, float]] = {
    10: (-2.166, 1.132),
    15: (-2.177, 0.916),
    20: (-2.179, 0.822),
    25: (-2.180, 0.773),
    30: (-2.181, 0.744),
    40: (-2.182, 0.711),
    50: (-2.182, 0.692),
    70: (-2.183, 0.673),
    100: (-2.183, 0.660),
}

# Fattori di aggiustamento (mu*, sigma*) da Levin, Lin & Chu (2002, Table 2)
_LLC_ADJUST_C: Dict[int, Tuple[float, float]] = {
    10: (-0.588, 1.057),
    15: (-0.573, 0.988),
    20: (-0.562, 0.946),
    25: (-0.554, 0.919),
    30: (-0.546, 0.889),
    40: (-0.533, 0.849),
    50: (-0.526, 0.822),
    70: (-0.518, 0.788),
    100: (-0.513, 0.766),
    250: (-0.504, 0.728),
}

_LLC_ADJUST_CT: Dict[int, Tuple[float, float]] = {
    10: (-0.752, 1.190),
    15: (-0.731, 1.100),
    20: (-0.715, 1.042),
    25: (-0.703, 1.003),
    30: (-0.692, 0.971),
    40: (-0.675, 0.903),
    50: (-0.663, 0.858),
    70: (-0.646, 0.805),
    100: (-0.635, 0.771),
    250: (-0.617, 0.716),
}

# Valori critici al 5% da Pesaran (2007, Table II(b) Case II e Table II(c) Case III)
_CIPS_CRIT_5PCT_C: Dict[int, float] = {10: -2.33, 15: -2.25, 20: -2.21, 30: -2.18, 50: -2.15, 100: -2.14}
_CIPS_CRIT_5PCT_CT: Dict[int, float] = {10: -2.85, 15: -2.76, 20: -2.72, 30: -2.68, 50: -2.65, 100: -2.63}



def _safe_panel_adf(arr: np.ndarray, spec: Literal["c", "ct"] = "c") -> Tuple[float, float, int]:
    clean = np.asarray(arr, dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) < 8 or float(np.std(clean)) < 1e-12:
        return 0.0, 1.0, 0
    maxlag = max(0, min(4, (len(clean) // 3) - 2, len(clean) - 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pval, usedlag, _, _, _ = adfuller(clean, maxlag=maxlag, regression=spec, autolag="AIC")
    return float(stat), float(pval), int(usedlag)


def _newey_west_lrv(series: np.ndarray, max_lag: int) -> float:
    """Varianza di lungo periodo con kernel di Bartlett (Newey-West) sulle differenze prime centrate."""
    z = series - np.mean(series)
    n = len(z)
    if n < 2:
        return 1e-12
    gamma0 = float(np.dot(z, z) / n)
    lrv = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov_l = float(np.dot(z[lag:], z[:-lag]) / n)
        lrv += 2.0 * w * cov_l
    return max(lrv, 1e-12)


def run_panel_unit_root_first_gen(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    variable: str,
    deterministic: Literal["c", "ct"] = "c",
) -> PanelUnitRootFirstGenResult:
    """
    Test di radice unitaria panel di prima generazione (indipendenza cross-section):
    Levin-Lin-Chu (2002), Im-Pesaran-Shin (2003) e Maddala-Wu (1999) Fisher-ADF.
    """
    work = df[[entity_col, time_col, variable]].dropna().sort_values([entity_col, time_col])
    unit_results: List[PanelUnitRootUnitResult] = []
    t_lengths: List[int] = []

    # Step individuale per IPS e Maddala-Wu
    for ent, g in work.groupby(entity_col):
        vals = g[variable].values.astype(float)
        if len(vals) < 8:
            continue
        stat_i, p_i, lags_i = _safe_panel_adf(vals, spec=deterministic)
        unit_results.append(
            PanelUnitRootUnitResult(
                entity=str(ent),
                n_obs=len(vals),
                adf_stat=round(stat_i, 4),
                p_value=p_i,
                lags_used=lags_i,
            )
        )
        t_lengths.append(len(vals))

    if len(unit_results) < 2:
        raise ValueError(f"Entità con osservazioni sufficienti (>=8) insufficienti per test unit root su {variable}.")

    n_ent = len(unit_results)
    mean_t = float(np.mean(t_lengths))

    # Maddala & Wu (1999) Fisher test: P = -2 * sum(log(p_i)) ~ chi2(2N)
    mw_stat = float(-2.0 * sum(math.log(max(u.p_value, 1e-15)) for u in unit_results))
    mw_df = 2 * n_ent
    mw_p = float(stats.chi2.sf(mw_stat, mw_df))
    mw_rej = bool(mw_p < 0.05)

    # Im, Pesaran & Shin (2003): standardizzazione con momenti finiti E[t_iT], Var[t_iT]
    t_bar = float(np.mean([u.adf_stat for u in unit_results]))
    e_sum = 0.0
    v_sum = 0.0
    table_ips = _IPS_MOMENTS_CT if deterministic == "ct" else _IPS_MOMENTS_C
    for u in unit_results:
        e_i, v_i = _interp_table(u.n_obs, table_ips)
        e_sum += e_i
        v_sum += v_i
    e_bar = e_sum / n_ent
    v_bar = v_sum / n_ent
    ips_w = math.sqrt(n_ent) * (t_bar - e_bar) / math.sqrt(max(v_bar, 1e-12))
    ips_p = float(stats.norm.cdf(ips_w))
    ips_rej = bool(ips_p < 0.05)

    # Levin, Lin & Chu (2002): regressione pooled su residui ortogonalizzati e standardizzati
    llc_t_star: Optional[float] = None
    llc_p: Optional[float] = None
    llc_rej: Optional[bool] = None
    try:
        e_tilde_list: List[np.ndarray] = []
        v_tilde_list: List[np.ndarray] = []
        s_ratios: List[float] = []
        t_eff_list: List[int] = []

        for _, g in work.groupby(entity_col):
            y = g[variable].values.astype(float)
            t_len = len(y)
            if t_len < 10:
                continue
            dy = np.diff(y)
            y_lag = y[:-1]
            p_lag = 1 if t_len >= 12 else 0
            start = p_lag
            dep = dy[start:]
            reg_lag = y_lag[start:]
            t_eff = len(dep)
            if t_eff < 6:
                continue

            det_cols = [np.ones(t_eff)]
            if deterministic == "ct":
                det_cols.append(np.arange(1, t_eff + 1, dtype=float))
            if p_lag == 1:
                det_cols.append(dy[start - 1 : -1])
            Z = np.column_stack(det_cols)

            _, _, e_hat, ok1 = _solve_ols_matrices(Z, dep)
            _, _, v_hat, ok2 = _solve_ols_matrices(Z, reg_lag)
            if not (ok1 and ok2):
                continue

            # Regressione ausiliaria e_hat ~ v_hat per stimare sigma_ei
            b_ev = float(np.dot(v_hat, e_hat) / max(np.dot(v_hat, v_hat), 1e-15))
            eps_hat = e_hat - b_ev * v_hat
            sigma_ei = math.sqrt(max(float(np.sum(eps_hat ** 2)) / max(t_eff - Z.shape[1] - 1, 1), 1e-12))

            nw_k = max(1, int(math.floor(3.21 * (t_len ** (1.0 / 3.0)))))
            sigma_yi = math.sqrt(_newey_west_lrv(dy, nw_k))
            s_ratios.append(sigma_yi / sigma_ei)
            e_tilde_list.append(e_hat / sigma_ei)
            v_tilde_list.append(v_hat / sigma_ei)
            t_eff_list.append(t_eff)

        if len(e_tilde_list) >= 2:
            e_pool = np.concatenate(e_tilde_list)
            v_pool = np.concatenate(v_tilde_list)
            vv = float(np.dot(v_pool, v_pool))
            if vv > 1e-12:
                delta_hat = float(np.dot(v_pool, e_pool) / vv)
                res_pool = e_pool - delta_hat * v_pool
                df_pool = max(len(e_pool) - 1, 1)
                sigma2_tilde = float(np.sum(res_pool ** 2)) / df_pool
                se_delta = math.sqrt(max(sigma2_tilde / vv, 1e-15))
                t_delta = delta_hat / se_delta

                n_llc = len(e_tilde_list)
                t_tilde_bar = float(np.mean(t_eff_list))
                s_n_bar = float(np.mean(s_ratios))
                llc_tab = _LLC_ADJUST_CT if deterministic == "ct" else _LLC_ADJUST_C
                mu_star, sig_star = _interp_table(t_tilde_bar, llc_tab)

                adj = n_llc * t_tilde_bar * s_n_bar * (1.0 / max(sigma2_tilde, 1e-12)) * se_delta * mu_star
                llc_t_star = float((t_delta - adj) / sig_star)
                llc_p = float(stats.norm.cdf(llc_t_star))
                llc_rej = bool(llc_p < 0.05)
    except Exception:
        pass

    rejects = [r for r in (mw_rej, ips_rej, llc_rej) if r is not None]
    if all(rejects):
        verdict: Literal["STATIONARY", "NON_STATIONARY_UNIT_ROOT", "MIXED_EVIDENCE"] = "STATIONARY"
    elif not any(rejects):
        verdict = "NON_STATIONARY_UNIT_ROOT"
    else:
        verdict = "MIXED_EVIDENCE"

    return PanelUnitRootFirstGenResult(
        variable=variable,
        deterministic=deterministic,
        n_entities=n_ent,
        mean_t=round(mean_t, 2),
        llc_t_star=round(llc_t_star, 4) if llc_t_star is not None else None,
        llc_p_value=llc_p,
        llc_reject_unit_root_5pct=llc_rej,
        ips_t_bar=round(t_bar, 4),
        ips_w_tbar=round(ips_w, 4),
        ips_p_value=ips_p,
        ips_reject_unit_root_5pct=ips_rej,
        mw_fisher_stat=round(mw_stat, 4),
        mw_df=mw_df,
        mw_p_value=mw_p,
        mw_reject_unit_root_5pct=mw_rej,
        unit_results=unit_results,
        verdict=verdict,
        rationale=(
            f"Test 1a gen su '{variable}' (N={n_ent}, T_medio={mean_t:.1f}): "
            f"MW={mw_stat:.2f} (p={mw_p:.4f}), IPS W={ips_w:.2f} (p={ips_p:.4f})"
            + (f", LLC t*={llc_t_star:.2f} (p={llc_p:.4f})" if llc_t_star is not None else "")
            + f" -> {verdict}."
        ),
    )


def run_panel_unit_root_second_gen(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    variable: str,
    deterministic: Literal["c", "ct"] = "c",
    n_factors: Optional[int] = None,
) -> PanelUnitRootSecondGenResult:
    """
    Test di radice unitaria panel di seconda generazione sotto dipendenza cross-section:
    1) Bai & Ng (2004) PANIC: estrazione dei fattori comuni via PCA sulle differenze prime
       per garantire consistenza anche in presenza di fattori I(1), re-accumulazione e test
       separati su fattori comuni (ADF) e componente idiosincratica (Maddala-Wu).
    2) Pesaran (2007) CIPS: media dei t-test CADF aumentati con le medie cross-section.
    """
    wide = df.pivot(index=time_col, columns=entity_col, values=variable).sort_index()
    # Conserva i periodi coperti dalla maggioranza delle entità e le entità complete su quei periodi
    wide = wide.dropna(axis=0, how="any") if len(wide.dropna(axis=0, how="any")) >= 10 else wide.dropna(axis=1, thresh=max(10, int(0.8 * len(wide)))).dropna(axis=0, how="any")
    t_len, n_ent = wide.shape
    if n_ent < 3 or t_len < 10:
        raise ValueError(
            f"Pannello bilanciato utile insufficiente per test 2a generazione su '{variable}' (N={n_ent}, T={t_len})."
        )

    Y = wide.values.astype(float)
    dY = np.diff(Y, axis=0)
    t_d = dY.shape[0]

    # In Bai & Ng (2004), il modello con trend lineare ('ct') centra le differenze prime prima della PCA
    dY_in = dY - np.mean(dY, axis=0, keepdims=True) if deterministic == "ct" else dY.copy()
    col_scales = np.std(dY_in, axis=0, ddof=1)
    col_scales = np.where(col_scales > 1e-12, col_scales, 1.0)
    Z = dY_in / col_scales[None, :]

    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    r_max = max(1, min(4, n_ent - 1, t_d - 2))

    if n_factors is not None:
        r_opt = max(1, min(int(n_factors), r_max))
        crit_label = f"user_specified_r={r_opt}"
    else:
        # Criterio informativo IC_p2 di Bai & Ng (2002) per selezionare il numero ottimo di fattori r
        best_ic = float("inf")
        r_opt = 1
        penalty_scale = ((n_ent + t_d) / (n_ent * t_d)) * math.log(min(n_ent, t_d))
        for r_try in range(1, r_max + 1):
            Z_hat = (u[:, :r_try] * s[:r_try]) @ vt[:r_try, :]
            v_r = max(float(np.mean((Z - Z_hat) ** 2)), 1e-15)
            ic_val = math.log(v_r) + r_try * penalty_scale
            if ic_val < best_ic:
                best_ic = ic_val
                r_opt = r_try
        crit_label = f"Bai_Ng_2002_ICp2_opt={r_opt}"

    # Estrazione fattori in differenze e re-accumulazione in livelli (Bai & Ng 2004, Eq. 5-7)
    f_diff = math.sqrt(t_d) * u[:, :r_opt]
    lam_scaled = (vt[:r_opt, :].T * (s[:r_opt] / math.sqrt(t_d))) * col_scales[:, None]
    d_common = f_diff @ lam_scaled.T
    d_idio = dY_in - d_common

    F_levels = np.cumsum(f_diff, axis=0)
    E_levels = np.cumsum(d_idio, axis=0)

    # Pre-PCA e Post-PCA Pesaran CD sulle differenze prime per certificare l'assorbimento della CSD
    df_pre_csd = pd.DataFrame(dY_in, columns=wide.columns).assign(_t=np.arange(t_d)).melt(
        id_vars="_t", var_name="_ent", value_name="_val"
    )
    pre_csd = compute_pesaran_cd(df_pre_csd, "_ent", "_t", "_val", label=f"d({variable})_r0")
    df_post_csd = pd.DataFrame(d_idio, columns=wide.columns).assign(_t=np.arange(t_d)).melt(
        id_vars="_t", var_name="_ent", value_name="_val"
    )
    post_csd = compute_pesaran_cd(df_post_csd, "_ent", "_t", "_val", label=f"d({variable})_idio_r{r_opt}")
    if pre_csd is None or post_csd is None:
        raise ValueError("Impossibile calcolare la diagnostica Pesaran CD pre/post PCA.")

    factor_tests: List[PANICFactorTestResult] = []
    for k in range(r_opt):
        f_stat, f_p, _ = _safe_panel_adf(F_levels[:, k], spec=deterministic)
        factor_tests.append(
            PANICFactorTestResult(
                factor_index=k + 1,
                adf_stat=round(f_stat, 4),
                p_value=f_p,
                is_stationary_5pct=bool(f_p < 0.05),
            )
        )
    all_factors_stat = all(ft.is_stationary_5pct for ft in factor_tests)

    # Test Maddala-Wu sulla componente idiosincratica (senza drift o intercetta ridondante come in PANIC)
    idio_pvals: List[float] = []
    for i in range(n_ent):
        _, p_e, _ = _safe_panel_adf(E_levels[:, i], spec="n" if deterministic == "c" else "c")
        idio_pvals.append(max(p_e, 1e-15))
    idio_mw_stat = float(-2.0 * sum(math.log(p) for p in idio_pvals))
    idio_mw_df = 2 * n_ent
    idio_mw_p = float(stats.chi2.sf(idio_mw_stat, idio_mw_df))
    idio_stat = bool(idio_mw_p < 0.05)

    # Pesaran (2007) CIPS: CADF con medie cross-section ritardate ybar_{t-1} e d_ybar_t
    cadf_stats: List[float] = []
    y_bar = np.mean(Y, axis=1)
    dy_bar = np.diff(y_bar)
    for i in range(n_ent):
        yi = Y[:, i]
        dyi = np.diff(yi)
        reg_cols = [np.ones(t_d)]
        if deterministic == "ct":
            reg_cols.append(np.arange(1, t_d + 1, dtype=float))
        reg_cols.extend([yi[:-1], y_bar[:-1], dy_bar])
        X_c = np.column_stack(reg_cols)
        b_c, xtx_c_inv, res_c, ok_c = _solve_ols_matrices(X_c, dyi)
        if not ok_c:
            continue
        idx_b = 2 if deterministic == "ct" else 1
        df_c = max(t_d - X_c.shape[1], 1)
        s2_c = float(np.sum(res_c ** 2)) / df_c
        se_b = math.sqrt(max(s2_c * xtx_c_inv[idx_b, idx_b], 1e-15))
        t_cadf = float(np.clip(b_c[idx_b] / se_b, -6.19, 2.61))
        cadf_stats.append(t_cadf)

    cips_stat: Optional[float] = float(np.mean(cadf_stats)) if cadf_stats else None
    cips_crit: Optional[float] = None
    cips_stat_ok: Optional[bool] = None
    if cips_stat is not None:
        cips_crit = float(_interp_table(n_ent, _CIPS_CRIT_5PCT_CT if deterministic == "ct" else _CIPS_CRIT_5PCT_C))
        cips_stat_ok = bool(cips_stat < cips_crit)

    overall_stat = bool(all_factors_stat and idio_stat)
    return PanelUnitRootSecondGenResult(
        variable=variable,
        deterministic=deterministic,
        n_factors=r_opt,
        factor_selection_criterion=crit_label,
        pre_pca_csd=pre_csd,
        post_pca_csd=post_csd,
        factor_tests=factor_tests,
        all_factors_stationary_5pct=all_factors_stat,
        idiosyncratic_mw_stat=round(idio_mw_stat, 4),
        idiosyncratic_mw_df=idio_mw_df,
        idiosyncratic_mw_p_value=idio_mw_p,
        idiosyncratic_stationary_5pct=idio_stat,
        cips_stat=round(cips_stat, 4) if cips_stat is not None else None,
        cips_crit_5pct=round(cips_crit, 4) if cips_crit is not None else None,
        cips_stationary_5pct=cips_stat_ok,
        overall_stationary_5pct=overall_stat,
        rationale=(
            f"PANIC (r={r_opt}, {crit_label}): CD pre-PCA={pre_csd.pesaran_cd_stat:.2f} -> post-PCA={post_csd.pesaran_cd_stat:.2f}; "
            f"fattori comuni {'stazionari' if all_factors_stat else 'non stazionari I(1)'}, "
            f"componente idiosincratica MW p={idio_mw_p:.4f} ({'stazionaria' if idio_stat else 'non stazionaria'}). "
            + (f"CIPS={cips_stat:.3f} (crit 5%={cips_crit:.2f})." if cips_stat is not None else "")
        ),
    )


