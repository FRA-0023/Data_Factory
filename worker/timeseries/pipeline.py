"""Analisi delle funzioni di risposta impulsiva ARDL e pipeline multivariata end-to-end."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from statsmodels.tsa.ardl import ARDL, ardl_select_order

from worker.contracts.timeseries_econometrics import (
    ARDLBoundsTestResult,
    ARDLIRFComparisonResult,
    EngleGrangerResult,
    MultivariateTimeSeriesResult,
    PredeterminednessCheckResult,
    SeriesIntegrationProfile,
)

from worker.timeseries.cointegration import estimate_ardl_bounds_test, estimate_engle_granger, run_johansen_test
from worker.timeseries.diagnostics import check_predeterminedness, diagnose_spurious_regression
from worker.timeseries.stationarity import diagnose_stationarity, prepare_time_series_frame


def _extract_ardl_lag_map(res: Any, var_name: str) -> Dict[int, float]:
    """Estrae la mappa {ritardo: coefficiente} dai parametri di un modello statsmodels ARDL."""
    import re

    pattern = re.compile(rf"^{re.escape(var_name)}(?:\.L(\d+))?$")
    lag_map: Dict[int, float] = {}
    for pname, pval in zip(res.params.index, res.params.values):
        m = pattern.match(str(pname))
        if m:
            lag = int(m.group(1)) if m.group(1) is not None else 0
            lag_map[lag] = float(pval)
    return lag_map


def _simulate_adl_irf(
    ar_map: Dict[int, float],
    dl_map: Dict[int, float],
    shock_path: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Simula ricorsivamente la risposta dinamica di un ADL dato un percorso di shock."""
    resp = np.zeros(horizon + 1, dtype=float)
    for h in range(horizon + 1):
        ar_term = sum(coef * resp[h - lag] for lag, coef in ar_map.items() if 1 <= lag <= h)
        dl_term = sum(coef * shock_path[h - lag] for lag, coef in dl_map.items() if 0 <= lag <= h)
        resp[h] = ar_term + dl_term
    return resp


def compute_ardl_irf_comparison(
    df_clean: pd.DataFrame,
    dependent_var: str,
    regressors: Sequence[str],
    stationarity_profiles: Dict[str, SeriesIntegrationProfile],
    shock_var: Optional[str] = None,
    horizon: int = 36,
    max_lags: int = 4,
    ic: Literal["aic", "bic", "hqic"] = "bic",
    case: Literal[1, 2, 3, 4, 5] = 3,
) -> ARDLIRFComparisonResult:
    """
    Calcola e confronta le funzioni di risposta all'impulso (+1 SD) per shock transitori e permanenti
    tra la specificazione ADL stazionaria (differenziata secondo gli ordini I(0)/I(1)/I(2))
    e la specificazione ADL in livelli (equivalente alla UECM).
    """
    target_reg = shock_var if (shock_var and shock_var in regressors) else regressors[0]
    all_vars = [dependent_var, *regressors]

    diff_orders: Dict[str, int] = {}
    stat_series: Dict[str, np.ndarray] = {}
    for col in all_vars:
        prof = stationarity_profiles.get(col)
        order = prof.integration_order if prof else "I(0)"
        vals = df_clean[col].values.astype(float)
        if order == "I(2)":
            diff_orders[col] = 2
            stat_series[col] = np.diff(vals, n=2)
        elif order == "I(1)":
            diff_orders[col] = 1
            stat_series[col] = np.diff(vals, n=1)
        else:
            diff_orders[col] = 0
            stat_series[col] = vals

    common_len = min(len(v) for v in stat_series.values())
    stat_df = pd.DataFrame({col: arr[-common_len:] for col, arr in stat_series.items()})

    trend_map: Dict[int, Literal["n", "c", "ct"]] = {1: "n", 2: "c", 3: "c", 4: "ct", 5: "ct"}
    trend = trend_map[case]

    k = len(regressors)
    safe_cap = max(1, min(max_lags, (len(stat_df) - 8) // (k + 2)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel_stat = ardl_select_order(
            endog=stat_df[dependent_var],
            maxlag=safe_cap,
            exog=stat_df[list(regressors)],
            maxorder=safe_cap,
            trend=trend,
            causal=False,
            ic=ic,
            glob=False,
        )
        p_stat = max(1, max(sel_stat.ar_lags or [1]))
        q_stat = {
            str(c): max(0, max((sel_stat.dl_lags or {}).get(str(c)) or [0]))
            for c in regressors
        }
        mod_stat = ARDL(
            endog=stat_df[dependent_var],
            lags=p_stat,
            exog=stat_df[list(regressors)],
            order=q_stat,
            causal=False,
            trend=trend,
        ).fit()

        # Specificazione in livelli che annida gli ordini stazionari
        p_lvl = p_stat + diff_orders[dependent_var]
        q_lvl = {c: max(1, q_stat[c] + diff_orders[c]) for c in regressors}
        mod_lvl = ARDL(
            endog=df_clean[dependent_var].astype(float),
            lags=max(1, p_lvl),
            exog=df_clean[list(regressors)].astype(float),
            order=q_lvl,
            causal=False,
            trend=trend,
        ).fit()

    shock_std = float(stat_df[target_reg].std(ddof=1))
    shock_size = shock_std if (np.isfinite(shock_std) and shock_std > 1e-12) else 1.0

    ar_stat = _extract_ardl_lag_map(mod_stat, dependent_var)
    dl_stat = _extract_ardl_lag_map(mod_stat, target_reg)
    ar_lvl = _extract_ardl_lag_map(mod_lvl, dependent_var)
    dl_lvl = _extract_ardl_lag_map(mod_lvl, target_reg)

    dx = diff_orders[target_reg]
    dy = diff_orders[dependent_var]

    # Percorsi di shock coerenti con la trasformazione stazionaria di target_reg
    raw_trans = np.zeros(horizon + 1, dtype=float)
    raw_trans[0] = shock_size
    raw_perm = np.full(horizon + 1, shock_size, dtype=float)

    if dx > 0:
        stat_path_trans = np.diff(np.concatenate([np.zeros(dx), raw_trans]), n=dx)[: horizon + 1]
        stat_path_perm = np.diff(np.concatenate([np.zeros(dx), raw_perm]), n=dx)[: horizon + 1]
    else:
        stat_path_trans = raw_trans
        stat_path_perm = raw_perm

    resp_stat_trans = _simulate_adl_irf(ar_stat, dl_stat, stat_path_trans, horizon)
    resp_stat_perm = _simulate_adl_irf(ar_stat, dl_stat, stat_path_perm, horizon)

    if dy == 0:
        stat_lvl_trans = resp_stat_trans
        stat_g_trans = np.concatenate([[stat_lvl_trans[0]], np.diff(stat_lvl_trans)])
        stat_lvl_perm = resp_stat_perm
        stat_g_perm = np.concatenate([[stat_lvl_perm[0]], np.diff(stat_lvl_perm)])
    elif dy == 1:
        stat_g_trans = resp_stat_trans
        stat_lvl_trans = np.cumsum(stat_g_trans)
        stat_g_perm = resp_stat_perm
        stat_lvl_perm = np.cumsum(stat_g_perm)
    else:
        stat_g_trans = np.cumsum(resp_stat_trans)
        stat_lvl_trans = np.cumsum(stat_g_trans)
        stat_g_perm = np.cumsum(resp_stat_perm)
        stat_lvl_perm = np.cumsum(stat_g_perm)

    lvl_level_trans = _simulate_adl_irf(ar_lvl, dl_lvl, raw_trans, horizon)
    lvl_growth_trans = np.concatenate([[lvl_level_trans[0]], np.diff(lvl_level_trans)])
    lvl_level_perm = _simulate_adl_irf(ar_lvl, dl_lvl, raw_perm, horizon)
    lvl_growth_perm = np.concatenate([[lvl_level_perm[0]], np.diff(lvl_level_perm)])

    rationale = (
        f"Confronto dinamico su shock +1 SD ({shock_size:.4f}) in '{target_reg}' su orizzonte H={horizon}. "
        f"ADL stazionario (d_y={dy}, d_x={dx}): effetto livello finale transitorio={stat_lvl_trans[-1]:.4f}, "
        f"permanente={stat_lvl_perm[-1]:.4f}; ADL in livelli: transitorio={lvl_level_trans[-1]:.4f}, "
        f"permanente={lvl_level_perm[-1]:.4f}."
    )

    return ARDLIRFComparisonResult(
        dependent_var=dependent_var,
        shock_var=target_reg,
        shock_size=shock_size,
        horizon=horizon,
        horizons=list(range(horizon + 1)),
        stationary_growth_transitory=[float(v) for v in stat_g_trans],
        stationary_level_transitory=[float(v) for v in stat_lvl_trans],
        levels_growth_transitory=[float(v) for v in lvl_growth_trans],
        levels_level_transitory=[float(v) for v in lvl_level_trans],
        stationary_growth_permanent=[float(v) for v in stat_g_perm],
        stationary_level_permanent=[float(v) for v in stat_lvl_perm],
        levels_growth_permanent=[float(v) for v in lvl_growth_perm],
        levels_level_permanent=[float(v) for v in lvl_level_perm],
        rationale=rationale,
    )


def run_multivariate_timeseries(
    df: pd.DataFrame,
    time_col: str,
    dependent_var: str,
    regressors: Sequence[str],
    freq: Optional[str] = None,
    max_lags: int = 4,
    ic: Literal["aic", "bic"] = "bic",
    bounds_case: Literal[1, 2, 3, 4, 5] = 3,
    run_johansen: bool = True,
) -> MultivariateTimeSeriesResult:
    """
    Pipeline multivariata end-to-end su serie temporali puntuali:
    1. Allineamento cronologico rigoroso.
    2. Batteria ADF-KPSS per tutte le serie (rilevamento I(0), I(1), I(2)).
    3. Diagnostica di regressione spuria in livelli (Granger-Newbold + ADF residuo).
    4. Test di cointegrazione a due stadi di Engle-Granger con ECM.
    5. Stima ARDL/UECM e Bounds Test di Pesaran, Shin & Smith (2001).
    6. Test multivariato di Johansen sul rango di cointegrazione.
    """
    if not regressors:
        raise ValueError("Specificare almeno un regressore per la stima multivariata.")
    all_vars = [dependent_var, *regressors]
    clean_df, _, freq_label = prepare_time_series_frame(
        df, time_col=time_col, value_cols=all_vars, freq=freq, min_obs=20
    )

    profiles: Dict[str, SeriesIntegrationProfile] = {
        col: diagnose_stationarity(clean_df[col].values, name=col)
        for col in all_vars
    }

    predet_res: Optional[PredeterminednessCheckResult] = None
    try:
        predet_res = check_predeterminedness(
            clean_df, dependent_var=dependent_var, regressors=regressors, stationarity_profiles=profiles
        )
    except Exception:
        predet_res = None

    spurious = diagnose_spurious_regression(
        clean_df, dependent_var=dependent_var, regressors=regressors, stationarity_profiles=profiles
    )

    eg_res: Optional[EngleGrangerResult] = None
    try:
        eg_res = estimate_engle_granger(
            clean_df,
            dependent_var=dependent_var,
            regressors=regressors,
            stationarity_profiles=profiles,
            trend="c" if bounds_case in (1, 2, 3) else "ct",
            ecm_max_lags=min(2, max_lags),
            ic=ic,
        )
    except Exception:
        eg_res = None

    ardl_res: Optional[ARDLBoundsTestResult] = None
    try:
        ardl_res = estimate_ardl_bounds_test(
            clean_df,
            dependent_var=dependent_var,
            regressors=regressors,
            stationarity_profiles=profiles,
            max_ar_lags=max_lags,
            max_dl_lags=max_lags,
            ic=ic,
            case=bounds_case,
            predeterminedness_violated=bool(predet_res and predet_res.predeterminedness_violated),
        )
    except Exception:
        ardl_res = None

    joh_res = run_johansen_test(clean_df, all_vars) if run_johansen else None

    irf_res: Optional[ARDLIRFComparisonResult] = None
    try:
        irf_res = compute_ardl_irf_comparison(
            clean_df,
            dependent_var=dependent_var,
            regressors=regressors,
            stationarity_profiles=profiles,
            horizon=36,
            max_lags=max_lags,
            ic=ic,
            case=bounds_case,
        )
    except Exception:
        irf_res = None

    # Decisione sulla specificazione raccomandata guidata dall'ordine di integrazione e dai test
    orders = {col: prof.integration_order for col, prof in profiles.items()}
    has_i2 = any(o == "I(2)" for o in orders.values())
    all_i0 = all(o in ("I(0)", "Trend-Stationary") for o in orders.values())
    all_i1 = all(o == "I(1)" for o in orders.values())

    if has_i2:
        rec = "DIFFERENCE_TO_STATIONARITY_I2_DETECTED"
    elif all_i0:
        rec = "ARDL_OR_OLS_IN_LEVELS"
    elif ardl_res and ardl_res.cointegration_verdict == "COINTEGRATED":
        rec = "ARDL_UECM_COINTEGRATED"
    elif all_i1 and eg_res and eg_res.is_cointegrated_5pct and eg_res.ecm_valid_convergence:
        rec = "ENGLE_GRANGER_ECM"
    elif spurious.spurious_regression_detected or (
        ardl_res and ardl_res.cointegration_verdict == "NO_COINTEGRATION"
    ):
        rec = "FIRST_DIFFERENCES_VAR_OR_ARDL_DIFF"
    else:
        rec = "ARDL_DIAGNOSTIC_VERIFICATION_REQUIRED"

    eg_txt = (
        f"Engle-Granger p={eg_res.coint_p_value:.4f} (ECM lambda={eg_res.ecm_speed_of_adjustment:.3f})"
        if eg_res
        else "Engle-Granger non stimabile"
    )
    ardl_txt = (
        f"ARDL Bounds F={ardl_res.bounds_f_stat:.3f} ({ardl_res.cointegration_verdict})"
        if ardl_res
        else "ARDL Bounds non stimabile"
    )
    summary = (
        f"Analisi multivariata su {len(clean_df)} osservazioni ({freq_label}). "
        f"Ordini d'integrazione: {orders}. "
        f"Diagnostica livelli: {spurious.classification} (R^2={spurious.r_squared:.3f}, DW={spurious.durbin_watson:.3f}). "
        f"{eg_txt}; {ardl_txt}. Specificazione raccomandata: {rec}."
    )

    return MultivariateTimeSeriesResult(
        time_col=time_col,
        dependent_var=dependent_var,
        regressors=list(regressors),
        n_obs=len(clean_df),
        frequency=freq_label,
        stationarity_profiles=profiles,
        predeterminedness=predet_res,
        spurious_diagnostic=spurious,
        engle_granger=eg_res,
        ardl_bounds_test=ardl_res,
        johansen_test=joh_res,
        irf_comparison=irf_res,
        recommended_specification=rec,
        summary_text=summary,
    )
