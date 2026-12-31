"""Modelli univariati Box-Jenkins ARMA/ARIMA e validazione walk-forward."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    breaks_cusumolsresid,
    het_arch,
)
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf

from worker.contracts.econometrics import RegressionCoefficient
from worker.contracts.timeseries_econometrics import (
    ARMAModelCandidate,
    UnivariateARMAResult,
    UnivariateResidualDiagnostics,
    WalkForwardEvaluationResult,
)

from worker.timeseries.stationarity import diagnose_stationarity, prepare_time_series_frame


def _extract_arima_coefficients(res: Any) -> List[RegressionCoefficient]:
    """Converte i parametri stimati di statsmodels ARIMA in RegressionCoefficient tipizzati."""
    ci = res.conf_int(alpha=0.05)
    coeffs: List[RegressionCoefficient] = []
    for idx, term in enumerate(res.param_names):
        est = float(res.params[idx])
        se = float(res.bse[idx]) if np.isfinite(res.bse[idx]) else 0.0
        tval = float(res.tvalues[idx]) if np.isfinite(res.tvalues[idx]) else 0.0
        pval = float(res.pvalues[idx]) if np.isfinite(res.pvalues[idx]) else 1.0
        low = float(ci[idx, 0]) if isinstance(ci, np.ndarray) else float(ci.iloc[idx, 0])
        high = float(ci[idx, 1]) if isinstance(ci, np.ndarray) else float(ci.iloc[idx, 1])
        coeffs.append(
            RegressionCoefficient(
                term=str(term),
                estimate=est,
                std_error=se,
                t_stat=tval,
                p_value=pval,
                ci95_low=low,
                ci95_high=high,
            )
        )
    return coeffs


def run_univariate_arma(
    df: pd.DataFrame,
    time_col: str,
    target_col: str,
    max_p: int = 3,
    max_q: int = 3,
    d: Optional[int] = None,
    trend: Optional[str] = None,
    ic: Literal["aic", "bic", "hqic"] = "bic",
    test_ratio: float = 0.2,
    forecast_steps: int = 6,
    freq: Optional[str] = None,
) -> UnivariateARMAResult:
    """
    Pipeline univariata completa Box-Jenkins: diagnostica ADF/KPSS, funzioni ACF/PACF,
    selezione automatica su griglia ARMA/ARIMA(p, d, q), audit dei residui (Ljung-Box con
    correzione dei gradi di libertà, ARCH-LM, Jarque-Bera) e valutazione out-of-sample
    walk-forward a finestra espandibile rispetto al benchmark Random Walk.
    """
    clean_df, time_labels, freq_label = prepare_time_series_frame(
        df, time_col=time_col, value_cols=[target_col], freq=freq, min_obs=18
    )
    y = clean_df[target_col].values.astype(float)
    n_obs = len(y)

    stationarity = diagnose_stationarity(y, name=target_col)
    if d is None:
        if stationarity.integration_order == "I(0)":
            d_used = 0
        elif stationarity.integration_order == "I(2)":
            d_used = 2
        elif stationarity.integration_order == "Trend-Stationary":
            d_used = 0
        else:
            d_used = 1
    else:
        d_used = int(d)

    if trend is None:
        if d_used == 0 and stationarity.integration_order == "Trend-Stationary":
            trend_used = "ct"
        elif d_used == 0:
            trend_used = "c"
        else:
            trend_used = "n"
    else:
        trend_used = trend

    series_for_acf = np.diff(y, n=d_used) if d_used > 0 else y
    nlags_acf = max(2, min(20, (len(series_for_acf) // 2) - 1))
    if float(np.std(series_for_acf)) < 1e-12:
        acf_vals = [1.0] + [0.0] * nlags_acf
        pacf_vals = [1.0] + [0.0] * nlags_acf
    else:
        acf_vals = [float(v) for v in acf(series_for_acf, nlags=nlags_acf, fft=False)]
        pacf_vals = [float(v) for v in pacf(series_for_acf, nlags=nlags_acf, method="ywm")]

    candidates: List[ARMAModelCandidate] = []
    fitted_models: Dict[Tuple[int, int, int], Any] = {}

    def _evaluate_arma_grid(p_lim: int, q_lim: int) -> None:
        for p in range(0, p_lim + 1):
            for q in range(0, q_lim + 1):
                order = (p, d_used, q)
                if order in fitted_models or any(c.order == order for c in candidates):
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=ConvergenceWarning)
                        warnings.simplefilter("ignore", category=UserWarning)
                        mod = ARIMA(
                            y,
                            order=order,
                            trend=trend_used,
                            enforce_stationarity=True,
                            enforce_invertibility=True,
                        )
                        res = mod.fit()

                    converged = True
                    if getattr(res, "mle_retvals", None) is not None and "converged" in res.mle_retvals:
                        converged = bool(res.mle_retvals["converged"])

                    ar_roots = np.asarray(res.arroots)
                    ma_roots = np.asarray(res.maroots)
                    stat_ar = bool(len(ar_roots) == 0 or np.all(np.abs(ar_roots) > 1.0 + 1e-6))
                    inv_ma = bool(len(ma_roots) == 0 or np.all(np.abs(ma_roots) > 1.0 + 1e-6))

                    if np.isfinite(res.aic) and np.isfinite(res.bic):
                        candidates.append(
                            ARMAModelCandidate(
                                order=order,
                                aic=float(res.aic),
                                bic=float(res.bic),
                                hqic=float(res.hqic),
                                log_likelihood=float(res.llf),
                                converged=converged,
                                is_stationary_ar=stat_ar,
                                is_invertible_ma=inv_ma,
                            )
                        )
                        fitted_models[order] = res
                except Exception:
                    continue

    eff_max_p, eff_max_q = int(max_p), int(max_q)
    _evaluate_arma_grid(eff_max_p, eff_max_q)

    if not candidates:
        raise RuntimeError(f"Nessun modello ARMA/ARIMA convergibile su '{target_col}'.")

    valid_pool = [c for c in candidates if c.converged and c.is_stationary_ar and c.is_invertible_ma]
    pool = valid_pool if valid_pool else candidates
    best_cand = min(pool, key=lambda c: getattr(c, ic))

    # Se il vincitore cade sul bordo della griglia e il campione lo consente, espande la ricerca
    # per garantire che il minimo del criterio informativo sia interno e non troncato artificialmente.
    hit_p_edge = eff_max_p > 0 and best_cand.order[0] == eff_max_p
    hit_q_edge = eff_max_q > 0 and best_cand.order[2] == eff_max_q
    if (hit_p_edge or hit_q_edge) and n_obs >= 80:
        cap_order = min(6, max(eff_max_p, eff_max_q) + 2, max(1, (n_obs // 25)))
        new_p = max(eff_max_p, min(cap_order, eff_max_p + 2)) if hit_p_edge else eff_max_p
        new_q = max(eff_max_q, min(cap_order, eff_max_q + 2)) if hit_q_edge else eff_max_q
        if new_p > eff_max_p or new_q > eff_max_q:
            eff_max_p, eff_max_q = new_p, new_q
            _evaluate_arma_grid(eff_max_p, eff_max_q)
            valid_pool = [c for c in candidates if c.converged and c.is_stationary_ar and c.is_invertible_ma]
            pool = valid_pool if valid_pool else candidates
            best_cand = min(pool, key=lambda c: getattr(c, ic))

    best_order = best_cand.order
    best_res = fitted_models[best_order]
    on_boundary = bool(
        (eff_max_p > 0 and best_order[0] == eff_max_p)
        or (eff_max_q > 0 and best_order[2] == eff_max_q)
    )

    # Rimozione del burn-in iniziale pari a d_used per evitare che la fase diffusa alteri Ljung-Box e Jarque-Bera
    raw_resid = np.asarray(best_res.resid, dtype=float)
    burn = min(max(d_used, 1), max(0, len(raw_resid) - 10))
    clean_resid = raw_resid[burn:] if len(raw_resid) > burn + 8 else raw_resid

    n_params_arma = best_order[0] + best_order[2]
    base_lags = [5, 10, 15, 20]
    lb_lags = [lag for lag in base_lags if n_params_arma < lag < len(clean_resid) - 1]
    if not lb_lags and len(clean_resid) > n_params_arma + 2:
        lb_lags = [min(len(clean_resid) - 2, n_params_arma + 2)]

    if lb_lags:
        lb_df = acorr_ljungbox(clean_resid, lags=lb_lags, model_df=n_params_arma, return_df=True)
        q_stats = [float(v) for v in lb_df["lb_stat"].values]
        q_pvals = [float(v) for v in lb_df["lb_pvalue"].values]
        white_noise_passed = bool(all(pv >= 0.05 for pv in q_pvals))
    else:
        q_stats, q_pvals, white_noise_passed = [], [], True

    # Nei modelli con termini AR, l'autocorrelazione residua correla l'innovazione corrente coi ritardi
    # della dipendente, rendendo inconsistente lo stimatore oltre a distorcere gli errori standard.
    ar_inconsistency = bool(not white_noise_passed and best_order[0] > 0)

    cusum_stat_u: Optional[float] = None
    cusum_pval_u: Optional[float] = None
    cusum_peak_idx: Optional[int] = None
    sub_shift_p: Optional[float] = None
    if len(clean_resid) > n_params_arma + 8:
        try:
            c_s, c_p, _ = breaks_cusumolsresid(clean_resid, ddof=max(1, n_params_arma + 1))
            cusum_stat_u = float(c_s)
            cusum_pval_u = float(c_p)
            dem_res = clean_resid - float(np.mean(clean_resid))
            cs_path = np.cumsum(dem_res)
            trim_u = max(4, int(0.15 * len(clean_resid)))
            if len(clean_resid) > 2 * trim_u + 2:
                rel_pk = int(np.argmax(np.abs(cs_path[trim_u : len(clean_resid) - trim_u])))
                cusum_peak_idx = int(burn + trim_u + rel_pk)
                r1, r2 = clean_resid[: trim_u + rel_pk], clean_resid[trim_u + rel_pk :]
                if len(r1) >= 5 and len(r2) >= 5:
                    _, p_sub = stats.ttest_ind(r1, r2, equal_var=False)
                    if np.isfinite(p_sub):
                        sub_shift_p = float(p_sub)
        except Exception:
            pass

    arch_stat: Optional[float] = None
    arch_pval: Optional[float] = None
    arch_detected = False
    arch_lags = min(4, max(1, len(clean_resid) // 6))
    if len(clean_resid) > arch_lags + 5:
        try:
            lm_s, lm_p, _, _ = het_arch(clean_resid, nlags=arch_lags)
            arch_stat = float(lm_s)
            arch_pval = float(lm_p)
            arch_detected = bool(lm_p < 0.05)
        except Exception:
            pass

    jb_stat, jb_pval = stats.jarque_bera(clean_resid)
    resid_diag = UnivariateResidualDiagnostics(
        ljung_box_lags=lb_lags,
        ljung_box_q_stats=q_stats,
        ljung_box_p_values=q_pvals,
        white_noise_passed=white_noise_passed,
        ar_inconsistency_risk=ar_inconsistency,
        cusum_stat=cusum_stat_u,
        cusum_p_value=cusum_pval_u,
        cusum_peak_index=cusum_peak_idx,
        subsample_mean_shift_p_value=sub_shift_p,
        arch_lm_stat=arch_stat,
        arch_lm_p_value=arch_pval,
        arch_effects_detected=arch_detected,
        jarque_bera_stat=float(jb_stat),
        jarque_bera_p_value=float(jb_pval),
        residuals_normal_5pct=bool(jb_pval >= 0.05),
    )

    # Valutazione cronologica walk-forward a 1 passo avanti senza data leakage
    oos_eval: Optional[WalkForwardEvaluationResult] = None
    n_test = max(3, int(round(n_obs * test_ratio)))
    n_train = n_obs - n_test
    min_train_req = max(14, best_order[0] + best_order[2] + d_used + 5)

    if 0.0 < test_ratio < 0.5 and n_train >= min_train_req and n_test >= 3:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wf_mod = ARIMA(
                    y[:n_train],
                    order=best_order,
                    trend=trend_used,
                    enforce_stationarity=True,
                    enforce_invertibility=True,
                ).fit()

                preds, actuals, naive_preds, wf_rows = [], [], [], []
                for idx in range(n_train, n_obs):
                    fc = wf_mod.get_forecast(steps=1)
                    y_hat = float(fc.predicted_mean[0])
                    ci_arr = np.asarray(fc.conf_int(alpha=0.05))
                    y_true = float(y[idx])
                    y_naive = float(y[idx - 1])

                    preds.append(y_hat)
                    actuals.append(y_true)
                    naive_preds.append(y_naive)
                    wf_rows.append(
                        {
                            "period": time_labels[idx],
                            "actual": round(y_true, 6),
                            "forecast": round(y_hat, 6),
                            "lower_95": round(float(ci_arr[0, 0]), 6),
                            "upper_95": round(float(ci_arr[0, 1]), 6),
                        }
                    )
                    wf_mod = wf_mod.append([y_true], refit=False)

            err = np.asarray(actuals) - np.asarray(preds)
            err_naive = np.asarray(actuals) - np.asarray(naive_preds)
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
            naive_rmse = float(np.sqrt(np.mean(err_naive ** 2)))
            theil_u2 = float(rmse / naive_rmse) if naive_rmse > 1e-12 else 1.0

            act_arr = np.asarray(actuals)
            mape_pct: Optional[float] = None
            if np.all(np.abs(act_arr) > 1e-12):
                mape_pct = float(np.mean(np.abs(err) / np.abs(act_arr)) * 100.0)
            denom = np.abs(act_arr) + np.abs(np.asarray(preds))
            smape_pct = float(
                np.mean(np.where(denom > 1e-12, 2.0 * np.abs(err) / denom, 0.0)) * 100.0
            )

            oos_eval = WalkForwardEvaluationResult(
                n_train=n_train,
                n_test=n_test,
                horizon=1,
                rmse=rmse,
                mae=mae,
                mape_pct=mape_pct,
                smape_pct=smape_pct,
                naive_rw_rmse=naive_rmse,
                theil_u2=theil_u2,
                beats_naive_benchmark=bool(rmse < naive_rmse),
                actual_vs_forecast=wf_rows,
            )
        except Exception:
            oos_eval = None

    # Previsione prospettica dal modello completo
    fc_out: List[Dict[str, Any]] = []
    if forecast_steps > 0:
        fc_obj = best_res.get_forecast(steps=forecast_steps)
        mean_fc = np.asarray(fc_obj.predicted_mean)
        ci_fc = np.asarray(fc_obj.conf_int(alpha=0.05))
        for step_idx in range(forecast_steps):
            fc_out.append(
                {
                    "horizon": step_idx + 1,
                    "forecast": round(float(mean_fc[step_idx]), 6),
                    "lower_95": round(float(ci_fc[step_idx, 0]), 6),
                    "upper_95": round(float(ci_fc[step_idx, 1]), 6),
                }
            )

    sigma2 = float(best_res.params[-1]) if "sigma2" in best_res.param_names else float(np.var(clean_resid, ddof=1))
    lb_verdict = (
        "nessuna evidenza di autocorrelazione residua ai ritardi testati"
        if white_noise_passed
        else (
            "autocorrelazione residua rilevata (rischio inconsistenza stimatore AR)"
            if ar_inconsistency
            else "autocorrelazione residua rilevata"
        )
    )
    summary = (
        f"Serie '{target_col}' ({n_obs} osservazioni, frequenza {freq_label}) classificata come "
        f"{stationarity.integration_order}. Modello selezionato ({ic.upper()}): ARIMA{best_order} "
        f"(AIC={best_cand.aic:.2f}, BIC={best_cand.bic:.2f}). "
        f"Residui Ljung-Box: {lb_verdict}."
    )
    if oos_eval is not None:
        summary += (
            f" Walk-forward OOS (n={oos_eval.n_test}): RMSE={oos_eval.rmse:.4f}, "
            f"Theil U2={oos_eval.theil_u2:.3f}."
        )

    return UnivariateARMAResult(
        target_col=target_col,
        time_col=time_col,
        frequency=freq_label,
        n_obs=n_obs,
        stationarity=stationarity,
        acf_values=acf_vals,
        pacf_values=pacf_vals,
        selection_criterion=ic,
        selected_order=best_order,
        winner_on_grid_boundary=on_boundary,
        effective_grid_max=(eff_max_p, eff_max_q),
        trend_used=trend_used,
        candidates_evaluated=candidates,
        coefficients=_extract_arima_coefficients(best_res),
        aic=best_cand.aic,
        bic=best_cand.bic,
        hqic=best_cand.hqic,
        sigma2=sigma2,
        residual_diagnostics=resid_diag,
        out_of_sample_evaluation=oos_eval,
        forecast_next_steps=fc_out,
        summary_text=summary,
    )


