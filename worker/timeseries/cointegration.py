"""Test di cointegrazione Engle-Granger ECM, ARDL Bounds Test (PSS 2001) e Johansen."""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    acorr_ljungbox,
    breaks_cusumolsresid,
    het_breuschpagan,
)
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.ardl import UECM, ardl_select_order
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from worker.contracts.econometrics import RegressionCoefficient
from worker.contracts.timeseries_econometrics import (
    ARDLBoundsTestResult,
    EngleGrangerResult,
    JohansenCointegrationResult,
    JohansenRankRow,
    SeriesIntegrationProfile,
)

from worker.timeseries.diagnostics import _ols_to_coefficients


# Superficie di risposta Ericsson & MacKinnon (2002), Table 3 (costante, nessun trend)
# e Table 4 (costante + trend lineare) per il test t H0: alpha = 0 nell'ECM.
EM_CRIT_TABLE_CASE3: Dict[int, Dict[str, Tuple[float, float, float, float]]] = {
    2: {
        "1%": (-3.7948, -7.87, -3.6, -28.0),
        "5%": (-3.2145, -3.21, -2.0, 17.0),
        "10%": (-2.9083, -1.55, 1.9, -25.0),
    },
    3: {
        "1%": (-4.0947, -8.59, -2.0, -65.0),
        "5%": (-3.5057, -3.27, 1.1, -34.0),
        "10%": (-3.1924, -1.23, 2.1, -39.0),
    },
}

EM_CRIT_TABLE_CASE4: Dict[int, Dict[str, Tuple[float, float, float, float]]] = {
    2: {
        "1%": (-4.2598, -10.29, -14.6, 0.0),
        "5%": (-3.6892, -4.88, -8.4, 0.0),
        "10%": (-3.3849, -2.66, -5.1, 0.0),
    },
    3: {
        "1%": (-4.5576, -11.30, -14.8, 0.0),
        "5%": (-3.9806, -5.09, -8.2, 0.0),
        "10%": (-3.6716, -2.58, -5.5, 0.0),
    },
}

# Tavola CII(iii) di Pesaran, Shin & Smith (2001), p. 303, per t-bounds test nel Caso III
# (intercetta non vincolata, assenza di trend deterministico), k in [1..5].
PSS_T_BOUNDS_CASE3: Dict[int, Dict[str, Dict[str, float]]] = {
    1: {
        "10%": {"lower": -2.57, "upper": -2.91},
        "5%": {"lower": -2.86, "upper": -3.22},
        "1%": {"lower": -3.43, "upper": -3.82},
    },
    2: {
        "10%": {"lower": -2.57, "upper": -3.21},
        "5%": {"lower": -2.86, "upper": -3.53},
        "1%": {"lower": -3.43, "upper": -4.10},
    },
    3: {
        "10%": {"lower": -2.57, "upper": -3.46},
        "5%": {"lower": -2.86, "upper": -3.78},
        "1%": {"lower": -3.43, "upper": -4.37},
    },
    4: {
        "10%": {"lower": -2.57, "upper": -3.66},
        "5%": {"lower": -2.86, "upper": -3.99},
        "1%": {"lower": -3.43, "upper": -4.60},
    },
    5: {
        "10%": {"lower": -2.57, "upper": -3.86},
        "5%": {"lower": -2.86, "upper": -4.19},
        "1%": {"lower": -3.43, "upper": -4.79},
    },
}



def _ericsson_mackinnon_cv(
    k_vars: int,
    t_adj: Optional[int] = None,
    trend: str = "c",
) -> Dict[str, float]:
    """
    Calcola i valori critici di Ericsson & MacKinnon (2002) per il test t ECM (H0: alpha = 0).
    Per la via a due stadi sui residui statici (t_adj=None) restituisce il valore asintotico theta_inf
    dalla Tavola 3 (costante) o Tavola 4 (costante + trend), poiché la correzione 1/T è calibrata
    sulla stima congiunta a equazione singola.
    """
    active_tbl = EM_CRIT_TABLE_CASE4 if trend == "ct" else EM_CRIT_TABLE_CASE3
    if k_vars in active_tbl:
        tbl = active_tbl[k_vars]
        if t_adj is None or t_adj <= 0:
            return {lvl: float(vals[0]) for lvl, vals in tbl.items()}
        inv_t = 1.0 / float(t_adj)
        return {
            lvl: float(v[0] + v[1] * inv_t + v[2] * (inv_t ** 2) + v[3] * (inv_t ** 3))
            for lvl, v in tbl.items()
        }
    k_reg = max(1, min(5, k_vars - 1))
    pss_row = PSS_T_BOUNDS_CASE3[k_reg]
    shift = -0.45 if trend == "ct" else 0.0
    return {lvl: float(pss_row[lvl]["upper"] + shift) for lvl in ("10%", "5%", "1%")}




def estimate_engle_granger(
    df_clean: pd.DataFrame,
    dependent_var: str,
    regressors: Sequence[str],
    stationarity_profiles: Optional[Dict[str, SeriesIntegrationProfile]] = None,
    trend: Literal["c", "ct", "n"] = "c",
    ecm_max_lags: int = 2,
    ic: Literal["aic", "bic"] = "bic",
) -> EngleGrangerResult:
    """
    Procedura a due stadi di Engle-Granger (1987):
    Stadio 1: Regressione statica in livelli e test di cointegrazione sui residui con valori
    critici asintotici corretti di MacKinnon (1991/2010).
    Stadio 2: Error Correction Model (ECM) con selezione dei lag di breve periodo e verifica
    della velocità di aggiustamento verso l'equilibrio di lungo periodo.
    """
    y = df_clean[dependent_var].values.astype(float)
    X_mat = df_clean[list(regressors)].values.astype(float)
    n_obs = len(y)

    warnings_list: List[str] = []
    if stationarity_profiles:
        for col in [dependent_var, *regressors]:
            prof = stationarity_profiles.get(col)
            if prof and prof.integration_order != "I(1)":
                warnings_list.append(
                    f"Variabile '{col}' classificata come {prof.integration_order}: "
                    "Engle-Granger assume serie omogenee I(1); verificare l'ARDL Bounds Test."
                )

    coint_t, coint_p, crit_arr = coint(y, X_mat, trend=trend, autolag="AIC")
    crit_dict = {"1%": float(crit_arr[0]), "5%": float(crit_arr[1]), "10%": float(crit_arr[2])}

    # Stadio 1: stima della relazione statica di lungo periodo coerente con il trend scelto
    cols_lr: List[np.ndarray] = []
    names_lr: List[str] = []
    if trend in ("c", "ct"):
        cols_lr.append(np.ones(n_obs))
        names_lr.append("const")
    if trend == "ct":
        cols_lr.append(np.arange(1, n_obs + 1, dtype=float))
        names_lr.append("trend")
    for idx, reg in enumerate(regressors):
        cols_lr.append(X_mat[:, idx])
        names_lr.append(reg)

    lr_fit = OLS(y, np.column_stack(cols_lr)).fit()
    u_hat = np.asarray(lr_fit.resid, dtype=float)
    lr_coeffs = _ols_to_coefficients(lr_fit, names_lr)

    # Stadio 2: Error Correction Model con lag di breve periodo selezionati su campione comune
    dy = np.diff(y)
    dX = np.diff(X_mat, axis=0)
    u_lag = u_hat[:-1]

    safe_max_lag = min(ecm_max_lags, max(0, (len(dy) - len(regressors) - 4) // (len(regressors) + 2)))
    best_ecm_fit = None
    best_ecm_names: List[str] = []
    best_ecm_lag = 0
    best_ecm_bg_p: Optional[float] = None
    best_ic_val = float("inf")

    clean_ecm_fit = None
    clean_ecm_names: List[str] = []
    clean_ecm_lag = 0
    clean_ecm_bg_p: Optional[float] = None
    clean_ic_val = float("inf")

    for k_lag in range(0, safe_max_lag + 1):
        start = safe_max_lag
        end = len(dy)
        if end - start <= len(regressors) + k_lag * (1 + len(regressors)) + 3:
            continue

        target_ecm = dy[start:end]
        design_cols = [np.ones(end - start), u_lag[start:end]]
        design_names = ["const", "ect_lag1"]

        # Variazioni contemporanee dei regressori esogeni
        for j, reg in enumerate(regressors):
            design_cols.append(dX[start:end, j])
            design_names.append(f"d_{reg}")

        for lag in range(1, k_lag + 1):
            design_cols.append(dy[start - lag : end - lag])
            design_names.append(f"d_{dependent_var}_L{lag}")
            for j, reg in enumerate(regressors):
                design_cols.append(dX[start - lag : end - lag, j])
                design_names.append(f"d_{reg}_L{lag}")

        fit_k = OLS(target_ecm, np.column_stack(design_cols)).fit()
        score = float(fit_k.aic if ic == "aic" else fit_k.bic)
        bg_ord = min(4, max(1, len(fit_k.resid) // 8))
        try:
            _, bg_pk, _, _ = acorr_breusch_godfrey(fit_k, nlags=bg_ord)
            bg_pk_f = float(bg_pk)
        except Exception:
            bg_pk_f = 1.0

        # Con ritardi della dipendente, errori autocorrelati rendono OLS inconsistente:
        # privilegia il modello a minor IC che supera Breusch-Godfrey al 5%.
        if bg_pk_f >= 0.05 and score < clean_ic_val:
            clean_ic_val = score
            clean_ecm_fit = fit_k
            clean_ecm_names = design_names
            clean_ecm_lag = k_lag
            clean_ecm_bg_p = bg_pk_f

        if score < best_ic_val:
            best_ic_val = score
            best_ecm_fit = fit_k
            best_ecm_names = design_names
            best_ecm_lag = k_lag
            best_ecm_bg_p = bg_pk_f

    if clean_ecm_fit is not None:
        best_ecm_fit = clean_ecm_fit
        best_ecm_names = clean_ecm_names
        best_ecm_lag = clean_ecm_lag
        best_ecm_bg_p = clean_ecm_bg_p

    if best_ecm_fit is None:
        raise RuntimeError("Campione insufficiente per stimare l'Error Correction Model a due stadi.")

    lam = float(best_ecm_fit.params[1])
    lam_se = float(best_ecm_fit.bse[1])
    lam_t = float(best_ecm_fit.tvalues[1])
    lam_p = float(best_ecm_fit.pvalues[1])

    # Nella static-residual route si impiega il valore asintotico theta_inf (t_adj=None),
    # poiché la correzione per campioni finiti di Ericsson-MacKinnon è calibrata sulla UECM congiunta.
    k_vars = 1 + len(regressors)
    em_crit = _ericsson_mackinnon_cv(k_vars, t_adj=None, trend=trend)
    em_rejected_5 = bool(-1.0 < lam < 0.0 and lam_t < em_crit["5%"])

    benchmark_target = -0.10
    if lam_se > 1e-12:
        bench_t = float((lam - benchmark_target) / lam_se)
        bench_p = float(2.0 * stats.norm.sf(abs(bench_t)))
    else:
        bench_t = None
        bench_p = None

    valid_conv = bool(-1.0 < lam < 0.0 and lam_t < em_crit["5%"])
    half_life = float(math.log(0.5) / math.log(1.0 + lam)) if -1.0 < lam < 0.0 else None

    sr_coeffs = _ols_to_coefficients(best_ecm_fit, best_ecm_names)
    ecm_dw = float(durbin_watson(best_ecm_fit.resid))
    lb_lag = min(4, max(1, len(best_ecm_fit.resid) // 5))
    lb_df = acorr_ljungbox(best_ecm_fit.resid, lags=[lb_lag], return_df=True)
    lb_p = float(lb_df["lb_pvalue"].iloc[0])

    return EngleGrangerResult(
        dependent_var=dependent_var,
        regressors=list(regressors),
        trend=trend,
        n_obs=n_obs,
        coint_t_stat=float(coint_t),
        coint_p_value=float(coint_p),
        critical_values=crit_dict,
        is_cointegrated_5pct=bool(coint_p < 0.05),
        integration_warnings=warnings_list,
        long_run_coefficients=lr_coeffs,
        ecm_lags=best_ecm_lag,
        ecm_speed_of_adjustment=lam,
        ecm_speed_se=lam_se,
        ecm_speed_t_stat=lam_t,
        ecm_speed_p_value=lam_p,
        ecm_ericsson_mackinnon_crit=em_crit,
        ecm_coint_rejected_5pct=em_rejected_5,
        ecm_benchmark_target=benchmark_target,
        ecm_benchmark_t_stat=bench_t,
        ecm_benchmark_p_value=bench_p,
        ecm_valid_convergence=valid_conv,
        half_life_periods=half_life,
        ecm_short_run_coefficients=sr_coeffs,
        ecm_r_squared=float(best_ecm_fit.rsquared),
        ecm_durbin_watson=ecm_dw,
        ecm_ljung_box_p_value=lb_p,
        ecm_breusch_godfrey_p_value=best_ecm_bg_p,
    )


def estimate_ardl_bounds_test(
    df_clean: pd.DataFrame,
    dependent_var: str,
    regressors: Sequence[str],
    stationarity_profiles: Optional[Dict[str, SeriesIntegrationProfile]] = None,
    max_ar_lags: int = 4,
    max_dl_lags: int = 4,
    ic: Literal["aic", "bic", "hqic"] = "bic",
    case: Literal[1, 2, 3, 4, 5] = 3,
    causal: bool = False,
    predeterminedness_violated: bool = False,
) -> ARDLBoundsTestResult:
    """
    Stima il modello ARDL ottimale, lo converte in Unrestricted ECM (UECM) ed esegue
    il Bounds Test di Pesaran, Shin & Smith (2001) con verifica dell'assenza di variabili I(2),
    estensione selettiva dei ritardi che toccano il bordo, filtro di consistenza Breusch-Godfrey,
    diagnostica di assorbimento outlier al lag 0 e moltiplicatori di lungo periodo delta-method.
    """
    y_series = df_clean[dependent_var].astype(float)
    X_df = df_clean[list(regressors)].astype(float)
    n_obs = len(y_series)

    i2_vars: List[str] = []
    if stationarity_profiles:
        for col in [dependent_var, *regressors]:
            prof = stationarity_profiles.get(col)
            if prof and prof.integration_order == "I(2)":
                i2_vars.append(col)
    i2_violation = bool(len(i2_vars) > 0)

    trend_map: Dict[int, Literal["n", "c", "ct"]] = {1: "n", 2: "c", 3: "c", 4: "ct", 5: "ct"}
    trend = trend_map[case]

    k = len(regressors)
    safe_cap = max(1, min(max_ar_lags, (n_obs - 8) // (k + 2)))
    safe_dl = max(1, min(max_dl_lags, safe_cap))
    hard_cap = max(safe_cap, safe_dl, min(10, (n_obs - 14) // (k + 2)))

    eff_ar_max = safe_cap
    eff_dl_max: Dict[str, int] = {str(col): safe_dl for col in regressors}

    # Estende selettivamente la griglia solo per le variabili il cui ritardo ottimale tocca il tetto,
    # evitando l'esplosione combinatoria sulle dimensioni già interne alla griglia.
    for _ in range(2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sel = ardl_select_order(
                endog=y_series,
                maxlag=eff_ar_max,
                exog=X_df,
                maxorder=eff_dl_max,
                trend=trend,
                causal=causal,
                ic=ic,
                glob=False,
            )
        sel_ar = [int(v) for v in (sel.ar_lags or [1])]
        sel_dl = {str(col): [int(v) for v in lags] for col, lags in (sel.dl_lags or {}).items()}

        expanded = False
        if max(sel_ar, default=0) >= eff_ar_max and eff_ar_max < hard_cap:
            eff_ar_max = min(hard_cap, eff_ar_max + 2)
            expanded = True
        for col in regressors:
            c_key = str(col)
            if max(sel_dl.get(c_key, [0]), default=0) >= eff_dl_max[c_key] and eff_dl_max[c_key] < hard_cap:
                eff_dl_max[c_key] = min(hard_cap, eff_dl_max[c_key] + 2)
                expanded = True
        if not expanded:
            break

    on_boundary = bool(
        max(sel_ar, default=0) >= eff_ar_max
        or any(max(sel_dl.get(str(c), [0]), default=0) >= eff_dl_max[str(c)] for c in regressors)
    )
    effective_grid_max: Dict[str, int] = {str(dependent_var): eff_ar_max, **eff_dl_max}

    # La forma UECM richiede almeno lag 1 sia per la dipendente che per ciascun regressore in livello
    uecm_ar = max(1, max(sel_ar, default=1))
    uecm_order = {str(col): max(1, max(sel_dl.get(str(col)) or [1])) for col in regressors}

    def _fit_uecm_with_bg(ar_p: int, dl_ord: Dict[str, int]) -> Tuple[Any, Any, Any, float, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = UECM(endog=y_series, lags=ar_p, exog=X_df, order=dl_ord, causal=causal, trend=trend)
            r = m.fit()
        ex_m = np.asarray(m._x, dtype=float)
        en_y = np.asarray(m._y, dtype=float)
        ols_eq = OLS(en_y, ex_m).fit()
        res_v = np.asarray(ols_eq.resid, dtype=float)
        b_lags = min(4, max(1, len(res_v) // 8))
        b_lm, b_p, _, _ = acorr_breusch_godfrey(ols_eq, nlags=b_lags)
        return m, r, ols_eq, float(b_lm), float(b_p)

    uecm_mod, uecm_res, ols_equiv, bg_lm, bg_p = _fit_uecm_with_bg(uecm_ar, uecm_order)
    bg_filtered = False

    # Se il vincitore IC lascia autocorrelazione residua (che rende OLS inconsistente in presenza
    # di ritardi della dipendente), promuove l'estensione più parsimoniosa che supera Breusch-Godfrey.
    if bg_p < 0.05:
        for step in (1, 2, 3):
            cand_ar = min(hard_cap, uecm_ar + step)
            cand_dl = {c: min(hard_cap, uecm_order[c] + step) for c in uecm_order}
            if cand_ar == uecm_ar and cand_dl == uecm_order:
                continue
            try:
                c_mod, c_res, c_ols, c_lm, c_p = _fit_uecm_with_bg(cand_ar, cand_dl)
                if c_p >= 0.05:
                    uecm_mod, uecm_res, ols_equiv, bg_lm, bg_p = c_mod, c_res, c_ols, c_lm, c_p
                    sel_ar = list(range(1, cand_ar + 1))
                    sel_dl = {c: list(range(0 if not causal else 1, cand_dl[c] + 1)) for c in cand_dl}
                    bg_filtered = True
                    break
            except Exception:
                continue

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bt = uecm_res.bounds_test(case=case)

    f_stat = float(bt.stat)
    p_low = float(bt.p_values["lower"])
    p_high = float(bt.p_values["upper"])
    f_crit_dict: Dict[str, Dict[str, float]] = {}
    for pct, label in [(90, "10%"), (95, "5%"), (99, "1%")]:
        if pct in bt.crit_vals.index:
            f_crit_dict[label] = {
                "lower": float(bt.crit_vals.loc[pct, "lower"]),
                "upper": float(bt.crit_vals.loc[pct, "upper"]),
            }

    # Identificazione deterministica del termine Y_{t-1} nella UECM
    ndet = uecm_mod._blocks["deterministic"].shape[1]
    y_l1_idx = ndet
    speed = float(uecm_res.params.iloc[y_l1_idx])
    speed_se = float(uecm_res.bse.iloc[y_l1_idx])
    speed_t = float(uecm_res.tvalues.iloc[y_l1_idx])
    speed_p = float(uecm_res.pvalues.iloc[y_l1_idx])
    half_life = float(math.log(0.5) / math.log(1.0 + speed)) if -1.0 < speed < 0.0 else None

    t_crit_dict = PSS_T_BOUNDS_CASE3.get(k) if case == 3 else None

    f_5_low = f_crit_dict["5%"]["lower"]
    f_5_high = f_crit_dict["5%"]["upper"]

    # Step 2 (PSS t-bounds sul livello ritardato della dipendente) e Step 3 (Wald sulle pendenze LR)
    nlvl = uecm_mod._blocks["levels"].shape[1]
    x_lvl_indices = [idx for idx in range(ndet, ndet + nlvl) if idx != y_l1_idx]

    long_run_wald_stat: Optional[float] = None
    long_run_wald_p: Optional[float] = None
    if abs(speed) > 1e-12 and x_lvl_indices:
        try:
            cov_full = np.asarray(uecm_res.cov_params(), dtype=float)
            sub_idx = [y_l1_idx, *x_lvl_indices]
            v_sub = cov_full[np.ix_(sub_idx, sub_idx)]
            m_reg = len(x_lvl_indices)
            pi_x = np.array([float(uecm_res.params.iloc[j]) for j in x_lvl_indices], dtype=float)
            theta_vec = -pi_x / speed
            jac = np.zeros((m_reg, 1 + m_reg), dtype=float)
            jac[:, 0] = pi_x / (speed ** 2)
            for r_idx in range(m_reg):
                jac[r_idx, 1 + r_idx] = -1.0 / speed
            v_theta = jac @ v_sub @ jac.T
            w_val = float(theta_vec.T @ np.linalg.pinv(v_theta) @ theta_vec)
            if np.isfinite(w_val) and w_val >= 0.0:
                long_run_wald_stat = w_val
                long_run_wald_p = float(stats.chi2.sf(w_val, df=m_reg))
        except Exception:
            long_run_wald_stat = None
            long_run_wald_p = None

    if t_crit_dict is not None:
        t_5_low = t_crit_dict["5%"]["lower"]
        t_5_high = t_crit_dict["5%"]["upper"]
        if speed >= 0.0 or speed_t > t_5_low:
            t_verdict: Literal["REJECT_H0", "INCONCLUSIVE", "FAIL_TO_REJECT_H0"] = "FAIL_TO_REJECT_H0"
        elif speed_t < t_5_high:
            t_verdict = "REJECT_H0"
        else:
            t_verdict = "INCONCLUSIVE"
    else:
        t_verdict = "REJECT_H0" if (speed < 0.0 and speed_p < 0.05) else "FAIL_TO_REJECT_H0"

    degenerate_case: Literal[
        "NONE",
        "DEGENERATE_DEPENDENT_PI_Y_ZERO",
        "DEGENERATE_REGRESSORS_PI_X_ZERO",
    ] = "NONE"

    if i2_violation:
        verdict: Literal[
            "COINTEGRATED",
            "NO_COINTEGRATION",
            "INCONCLUSIVE",
            "DEGENERATE_LEVEL_RELATION",
            "INVALID_I2_SERIES",
        ] = "INVALID_I2_SERIES"
    elif f_stat < f_5_low:
        verdict = "NO_COINTEGRATION"
    elif f_stat > f_5_high:
        if t_verdict == "FAIL_TO_REJECT_H0":
            verdict = "DEGENERATE_LEVEL_RELATION"
            degenerate_case = "DEGENERATE_DEPENDENT_PI_Y_ZERO"
        elif t_verdict == "INCONCLUSIVE":
            verdict = "INCONCLUSIVE"
        elif long_run_wald_p is not None and long_run_wald_p >= 0.05:
            verdict = "DEGENERATE_LEVEL_RELATION"
            degenerate_case = "DEGENERATE_REGRESSORS_PI_X_ZERO"
        else:
            verdict = "COINTEGRATED"
    else:
        verdict = "INCONCLUSIVE"

    lr_multipliers_valid = bool(verdict == "COINTEGRATED" and abs(speed) >= 0.01)

    # Estrazione dei moltiplicatori di lungo periodo: statsmodels ci_params normalizza per pi_yy,
    # quindi per i regressori X l'effetto di equilibrio Y* = theta * X* equivale a -ci_params[X].
    ci_p = uecm_res.ci_params
    ci_se = uecm_res.ci_bse
    ci_names = list(ci_p.index)
    lr_coeffs: List[RegressionCoefficient] = []
    regressor_stds: Dict[str, float] = {}
    scaled_long_run_effects: Dict[str, float] = {}
    dof_resid = max(1, int(uecm_res.df_resid))
    t_crit_95 = float(stats.t.ppf(0.975, dof_resid))

    for idx, term_name in enumerate(ci_names):
        if idx == y_l1_idx:
            continue
        raw_val = float(ci_p.iloc[idx])
        se_val = float(ci_se.iloc[idx]) if np.isfinite(ci_se.iloc[idx]) else 0.0
        est = -raw_val
        tval = est / se_val if se_val > 1e-12 else 0.0
        pval = float(2.0 * stats.t.sf(abs(tval), dof_resid))
        clean_term = str(term_name).replace(".L1", "")
        col_std = float(X_df[clean_term].std(ddof=1)) if clean_term in X_df.columns else 1.0
        if not np.isfinite(col_std) or col_std <= 0.0:
            col_std = 1.0
        regressor_stds[clean_term] = col_std
        scaled_long_run_effects[clean_term] = float(est * col_std)
        lr_coeffs.append(
            RegressionCoefficient(
                term=clean_term,
                estimate=est,
                std_error=se_val,
                t_stat=tval,
                p_value=pval,
                ci95_low=est - t_crit_95 * se_val,
                ci95_high=est + t_crit_95 * se_val,
            )
        )

    # Coefficienti di dinamica di breve periodo (differenze e termini deterministici)
    sr_start = ndet + nlvl
    sr_ci = uecm_res.conf_int(alpha=0.05)
    sr_coeffs: List[RegressionCoefficient] = []
    for idx in range(sr_start, len(uecm_res.params)):
        sr_coeffs.append(
            RegressionCoefficient(
                term=str(uecm_res.params.index[idx]),
                estimate=float(uecm_res.params.iloc[idx]),
                std_error=float(uecm_res.bse.iloc[idx]),
                t_stat=float(uecm_res.tvalues.iloc[idx]),
                p_value=float(uecm_res.pvalues.iloc[idx]),
                ci95_low=float(sr_ci.iloc[idx, 0]),
                ci95_high=float(sr_ci.iloc[idx, 1]),
            )
        )

    # Diagnostica post-stima sui residui effettivi della UECM (ols_equiv e Breusch-Godfrey già calcolati)
    exog_mat = np.asarray(uecm_mod._x, dtype=float)
    endog_eff = np.asarray(uecm_mod._y, dtype=float)
    resid = np.asarray(ols_equiv.resid, dtype=float)
    exog_bp = exog_mat if case != 1 else np.column_stack([np.ones(len(resid)), exog_mat])
    _, bp_p, _, _ = het_breuschpagan(resid, exog_bp)
    _, jb_p = stats.jarque_bera(resid)

    # Misura leva e assorbimento outlier al lag 0 senza inserire break dummy automatiche
    # che invaliderebbero le distribuzioni asintotiche tabulate di Pesaran-Shin-Smith.
    lag0_max_cooks_d: Optional[float] = None
    lag0_abs_ratio: Optional[float] = None
    lag0_abs_warn = False
    try:
        q_mat, _ = np.linalg.qr(exog_mat)
        h_diag = np.clip(np.sum(q_mat ** 2, axis=1), 0.0, 1.0 - 1e-9)
        p_cols = exog_mat.shape[1]
        mse = float(np.sum(resid ** 2)) / max(1, len(resid) - p_cols)
        cooks_d = (resid ** 2 / max(1e-12, p_cols * mse)) * (h_diag / ((1.0 - h_diag) ** 2))
        lag0_max_cooks_d = float(np.max(cooks_d)) if len(cooks_d) > 0 else 0.0

        if not causal:
            p_names = [str(nm) for nm in uecm_res.params.index]
            lag0_cols = [
                idx for idx, nm in enumerate(p_names)
                if nm.startswith("D.") and (nm.endswith(".L0") or ".L" not in nm)
            ]
            keep_cols = [idx for idx in range(exog_mat.shape[1]) if idx not in lag0_cols]
            if lag0_cols and len(keep_cols) >= 1 and len(resid) > len(keep_cols) + 2:
                res_no_l0 = np.asarray(OLS(endog_eff, exog_mat[:, keep_cols]).fit().resid, dtype=float)
                max_with = float(np.max(np.abs(resid)))
                max_without = float(np.max(np.abs(res_no_l0)))
                if max_with > 1e-12:
                    lag0_abs_ratio = float(max_without / max_with)
                    lag0_abs_warn = bool(
                        predeterminedness_violated
                        and lag0_max_cooks_d > 0.5
                        and lag0_abs_ratio > 2.0
                    )
    except Exception:
        pass

    cusum_stat: Optional[float] = None
    cusum_p: Optional[float] = None
    if len(resid) > exog_mat.shape[1] + 5:
        try:
            c_stat, c_p, _ = breaks_cusumolsresid(resid, ddof=exog_mat.shape[1])
            cusum_stat = float(c_stat)
            cusum_p = float(c_p)
        except Exception:
            pass

    diag_ok = bool(bg_p >= 0.05 and bp_p >= 0.05 and (cusum_p is None or cusum_p >= 0.05))

    return ARDLBoundsTestResult(
        dependent_var=dependent_var,
        regressors=list(regressors),
        selected_ar_lags=sel_ar,
        selected_dl_lags=sel_dl,
        winner_on_grid_boundary=on_boundary,
        effective_grid_max=effective_grid_max,
        bg_filtered_selection=bg_filtered,
        selection_criterion=ic,
        case=case,
        trend=trend,
        n_obs=len(resid),
        i2_violation_detected=i2_violation,
        i2_variables=i2_vars,
        bounds_f_stat=f_stat,
        bounds_f_p_value_lower=p_low,
        bounds_f_p_value_upper=p_high,
        bounds_f_crit_vals=f_crit_dict,
        bounds_t_stat=speed_t,
        bounds_t_crit_vals=t_crit_dict,
        bounds_t_verdict=t_verdict,
        long_run_wald_stat=long_run_wald_stat,
        long_run_wald_p_value=long_run_wald_p,
        degenerate_case_type=degenerate_case,
        long_run_multipliers_valid=lr_multipliers_valid,
        cointegration_verdict=verdict,
        speed_of_adjustment=speed,
        speed_of_adjustment_se=speed_se,
        speed_of_adjustment_t_stat=speed_t,
        speed_of_adjustment_p_value=speed_p,
        half_life_periods=half_life,
        long_run_coefficients=lr_coeffs,
        regressor_stds=regressor_stds,
        scaled_long_run_effects=scaled_long_run_effects,
        short_run_coefficients=sr_coeffs,
        uecm_r_squared=float(ols_equiv.rsquared),
        uecm_adj_r_squared=float(ols_equiv.rsquared_adj),
        uecm_aic=float(uecm_res.aic),
        uecm_bic=float(uecm_res.bic),
        breusch_godfrey_lm_stat=float(bg_lm),
        breusch_godfrey_p_value=float(bg_p),
        breusch_pagan_p_value=float(bp_p),
        jarque_bera_p_value=float(jb_p),
        cusum_stability_stat=cusum_stat,
        cusum_stability_p_value=cusum_p,
        lag0_max_cooks_d=lag0_max_cooks_d,
        lag0_outlier_absorption_ratio=lag0_abs_ratio,
        lag0_absorption_warning=lag0_abs_warn,
        diagnostics_passed=diag_ok,
    )


def run_johansen_test(
    df_clean: pd.DataFrame,
    variables: Sequence[str],
    det_order: int = 0,
    k_ar_diff: int = 1,
) -> Optional[JohansenCointegrationResult]:
    """
    Esegue il test multivariato di Johansen (Trace e Max-Eigenvalue) per determinare
    il numero di vettori di cointegrazione linearmente indipendenti (rango r).
    """
    if len(variables) < 2 or len(df_clean) < 25:
        return None

    mat = df_clean[list(variables)].values.astype(float)
    try:
        jres = coint_johansen(mat, det_order=det_order, k_ar_diff=k_ar_diff)
    except Exception:
        return None

    rows: List[JohansenRankRow] = []
    rank_trace = 0
    rank_max = 0
    trace_stopped = False
    max_stopped = False

    for r in range(len(variables)):
        t_stat = float(jres.lr1[r])
        t_crit = float(jres.cvt[r, 1])  # Indice 1 corrisponde al livello di significatività del 5%
        t_rej = bool(t_stat > t_crit)

        m_stat = float(jres.lr2[r])
        m_crit = float(jres.cvm[r, 1])
        m_rej = bool(m_stat > m_crit)

        if not trace_stopped and t_rej:
            rank_trace += 1
        else:
            trace_stopped = True

        if not max_stopped and m_rej:
            rank_max += 1
        else:
            max_stopped = True

        rows.append(
            JohansenRankRow(
                rank_h0=f"r <= {r}",
                trace_stat=t_stat,
                trace_crit_95=t_crit,
                trace_reject_5pct=t_rej,
                max_eig_stat=m_stat,
                max_eig_crit_95=m_crit,
                max_eig_reject_5pct=m_rej,
            )
        )

    return JohansenCointegrationResult(
        variables=list(variables),
        det_order=det_order,
        k_ar_diff=k_ar_diff,
        n_obs=len(df_clean),
        cointegrating_rank_trace=rank_trace,
        cointegrating_rank_max_eig=rank_max,
        rank_tests=rows,
    )


