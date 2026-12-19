"""Diagnostica di regressione spuria, predeterminazione e helper OLS."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import coint

from worker.contracts.econometrics import RegressionCoefficient
from worker.contracts.timeseries_econometrics import (
    ADFTestSpecResult,
    PredeterminednessCheckResult,
    SeriesIntegrationProfile,
    SpuriousRegressionDiagnostic,
)

from worker.timeseries.stationarity import _safe_adf


def diagnose_spurious_regression(
    df_clean: pd.DataFrame,
    dependent_var: str,
    regressors: Sequence[str],
    stationarity_profiles: Optional[Dict[str, SeriesIntegrationProfile]] = None,
) -> SpuriousRegressionDiagnostic:
    """
    Stima la regressione statica in livelli e verifica il criterio di Granger-Newbold (R^2 > DW)
    combinato al test ADF sui residui per isolare relazioni spurie da legami cointegrati.
    """
    y = df_clean[dependent_var].values.astype(float)
    X_raw = df_clean[list(regressors)].values.astype(float)
    X = np.column_stack([np.ones(len(y)), X_raw])

    ols_fit = OLS(y, X).fit()
    r2 = float(ols_fit.rsquared)
    adj_r2 = float(ols_fit.rsquared_adj)
    dw = float(durbin_watson(ols_fit.resid))
    r2_gt_dw = bool(r2 > dw)

    all_i0 = False
    if stationarity_profiles is not None:
        orders = [stationarity_profiles[c].integration_order for c in [dependent_var, *regressors] if c in stationarity_profiles]
        all_i0 = bool(orders and all(o in ("I(0)", "Trend-Stationary") for o in orders))

    # Sui residui OLS stimati la media è nulla per costruzione (spec="n"); quando entrano serie
    # non stazionarie, i valori critici standard di Dickey-Fuller sovra-rigettano H0 e vanno
    # sostituiti con la superficie di risposta di MacKinnon (2010) calibrata su K variabili.
    res_adf = _safe_adf(ols_fit.resid, spec="n")
    if not all_i0 and len(y) >= 15:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c_stat, c_pval, c_crit = coint(y, X_raw, trend="c", autolag="AIC")
            res_adf = ADFTestSpecResult(
                spec="n",
                statistic=float(c_stat),
                p_value=float(c_pval),
                lags_used=res_adf.lags_used,
                n_obs=res_adf.n_obs,
                critical_values={
                    "1%": float(c_crit[0]),
                    "5%": float(c_crit[1]),
                    "10%": float(c_crit[2]),
                },
                reject_unit_root_5pct=bool(c_pval < 0.05),
            )
        except Exception:
            pass
    res_stationary = bool(res_adf.reject_unit_root_5pct)

    spurious = False
    if all_i0 and res_stationary:
        classification: Literal[
            "SPURIOUS_REGRESSION",
            "COINTEGRATING_LEVEL_RELATION",
            "STATIONARY_LEVEL_REGRESSION",
            "INCONCLUSIVE",
        ] = "STATIONARY_LEVEL_REGRESSION"
        rationale = (
            f"Le serie sono stazionarie in livello e i residui OLS superano il test ADF "
            f"(p={res_adf.p_value:.4f}, DW={dw:.3f})."
        )
    elif not res_stationary and (r2_gt_dw or dw < 0.7):
        classification = "SPURIOUS_REGRESSION"
        spurious = True
        rationale = (
            f"Allarme regressione spuria: residui OLS non stazionari contro valori critici di MacKinnon "
            f"(p={res_adf.p_value:.4f}), R^2={r2:.3f} e Durbin-Watson={dw:.3f}. "
            "Senza cointegrazione lo stimatore OLS della pendenza è inconsistente e gli standard error divergono."
        )
    elif res_stationary:
        classification = "COINTEGRATING_LEVEL_RELATION"
        rationale = (
            f"Residui della regressione statica stazionari secondo MacKinnon (p={res_adf.p_value:.4f}, DW={dw:.3f}), "
            "coerenti con potenziale equilibrio di lungo periodo (OLS super-consistente, t statici non standard)."
        )
    else:
        classification = "INCONCLUSIVE"
        rationale = (
            f"Residui non stazionari secondo MacKinnon (p={res_adf.p_value:.4f}) con R^2={r2:.3f} e DW={dw:.3f}; "
            "necessaria verifica dinamica con ECM o ARDL Bounds Test."
        )

    return SpuriousRegressionDiagnostic(
        dependent_var=dependent_var,
        regressors=list(regressors),
        n_obs=len(y),
        r_squared=r2,
        adj_r_squared=adj_r2,
        durbin_watson=dw,
        r2_exceeds_dw=r2_gt_dw,
        residual_adf=res_adf,
        residuals_stationary=res_stationary,
        spurious_regression_detected=spurious,
        classification=classification,
        rationale=rationale,
    )




def check_predeterminedness(
    df_clean: pd.DataFrame,
    dependent_var: str,
    regressors: Sequence[str],
    stationarity_profiles: Dict[str, SeriesIntegrationProfile],
    lag_conditioning: int = 6,
) -> PredeterminednessCheckResult:
    """
    Verifica empirica dell'ipotesi di regressori predeterminati (esogeneità debole al lag 0).
    Condiziona ciascuna variabile (trasformata a I(0)) su lag_conditioning ritardi di tutto il sistema
    e misura le correlazioni contemporanee tra le innovazioni in forma ridotta.
    """
    all_vars = [dependent_var, *regressors]
    max_diff = 0
    transformed: Dict[str, np.ndarray] = {}
    for col in all_vars:
        vals = df_clean[col].values.astype(float)
        prof = stationarity_profiles.get(col)
        order = prof.integration_order if prof else "I(0)"
        if order == "I(2)":
            d_vals = np.diff(vals, n=2)
            max_diff = max(max_diff, 2)
        elif order == "I(1)":
            d_vals = np.diff(vals, n=1)
            max_diff = max(max_diff, 1)
        else:
            d_vals = vals
        transformed[col] = d_vals

    # Allineamento cronologico sulla lunghezza comune dopo le differenziazioni
    common_len = min(len(arr) for arr in transformed.values())
    aligned = {col: arr[-common_len:] for col, arr in transformed.items()}

    n_vars = len(all_vars)
    eff_lags = min(lag_conditioning, max(1, (common_len - 8) // (2 * n_vars)))
    if common_len <= eff_lags + n_vars + 3:
        return PredeterminednessCheckResult(
            lag_conditioning=0,
            n_obs=common_len,
            innovation_correlations={r: 0.0 for r in regressors},
            innovation_p_values={r: 1.0 for r in regressors},
            max_abs_correlation=0.0,
            predeterminedness_violated=False,
            rationale="Campione insufficiente per condizionamento VAR preliminare.",
        )

    n_eff = common_len - eff_lags
    cond_cols: List[np.ndarray] = [np.ones(n_eff)]
    for col in all_vars:
        arr = aligned[col]
        for lag in range(1, eff_lags + 1):
            cond_cols.append(arr[eff_lags - lag : common_len - lag])
    Z = np.column_stack(cond_cols)

    e_y = np.asarray(OLS(aligned[dependent_var][eff_lags:], Z).fit().resid, dtype=float)
    corrs: Dict[str, float] = {}
    pvals: Dict[str, float] = {}
    for reg in regressors:
        e_x = np.asarray(OLS(aligned[reg][eff_lags:], Z).fit().resid, dtype=float)
        if float(np.std(e_y)) < 1e-12 or float(np.std(e_x)) < 1e-12:
            corrs[reg] = 0.0
            pvals[reg] = 1.0
        else:
            r_val, p_val = stats.pearsonr(e_y, e_x)
            corrs[reg] = float(r_val)
            pvals[reg] = float(p_val)

    max_abs = max((abs(v) for v in corrs.values()), default=0.0)
    violated = bool(max_abs > 0.25 or any(p < 0.05 for p in pvals.values()))
    if violated:
        top_reg = max(corrs, key=lambda k: abs(corrs[k]))
        rationale = (
            f"Correlazione contemporanea significativa tra le innovazioni ({top_reg}: r={corrs[top_reg]:.3f}, "
            f"p={pvals[top_reg]:.4f}): i regressori al lag 0 violano la predeterminezza stretta. "
            "Interpretare i parametri ADL come associazioni in forma ridotta o stimare con causal=True / VAR."
        )
    else:
        rationale = (
            f"Nessuna evidenza di correlazione contemporanea marcata tra le innovazioni (max |r|={max_abs:.3f}): "
            "ipotesi di predeterminezza compatibile con la forma ridotta."
        )

    return PredeterminednessCheckResult(
        lag_conditioning=eff_lags,
        n_obs=n_eff,
        innovation_correlations=corrs,
        innovation_p_values=pvals,
        max_abs_correlation=max_abs,
        predeterminedness_violated=violated,
        rationale=rationale,
    )


def _ols_to_coefficients(ols_res: Any, names: Sequence[str]) -> List[RegressionCoefficient]:
    ci = ols_res.conf_int(alpha=0.05)
    out: List[RegressionCoefficient] = []
    for idx, name in enumerate(names):
        ci_low = float(ci[idx, 0]) if isinstance(ci, np.ndarray) else float(ci.iloc[idx, 0])
        ci_high = float(ci[idx, 1]) if isinstance(ci, np.ndarray) else float(ci.iloc[idx, 1])
        out.append(
            RegressionCoefficient(
                term=str(name),
                estimate=float(ols_res.params[idx]),
                std_error=float(ols_res.bse[idx]),
                t_stat=float(ols_res.tvalues[idx]),
                p_value=float(ols_res.pvalues[idx]),
                ci95_low=ci_low,
                ci95_high=ci_high,
            )
        )
    return out


