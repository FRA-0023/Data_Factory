"""Test di stazionarieta, rotture strutturali e preparazione serie storiche."""

from __future__ import annotations

import warnings
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

from worker.contracts.timeseries_econometrics import (
    ADFTestSpecResult,
    KPSSTestResult,
    SeriesIntegrationProfile,
)


def prepare_time_series_frame(
    df: pd.DataFrame,
    time_col: str,
    value_cols: Sequence[str],
    freq: Optional[str] = None,
    agg: Literal["mean", "sum", "last"] = "mean",
    min_obs: int = 15,
) -> Tuple[pd.DataFrame, List[str], str]:
    """
    Normalizza, ordina cronologicamente e allinea le serie storiche puntuali su un campione comune privo di NaN.
    Accetta sia colonne temporali datetime sia indici numerici progressivi (es. anni o periodi).
    """
    missing_cols = [c for c in [time_col, *value_cols] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Colonne mancanti nel dataset: {missing_cols}")

    work = df[[time_col, *value_cols]].copy()
    is_numeric_time = pd.api.types.is_numeric_dtype(work[time_col])

    if not is_numeric_time:
        parsed_dt = pd.to_datetime(work[time_col], errors="coerce")
        if parsed_dt.notna().sum() >= max(3, len(work) // 2):
            work[time_col] = parsed_dt
        else:
            work[time_col] = pd.to_numeric(work[time_col], errors="coerce")
            is_numeric_time = True

    work = work.dropna(subset=[time_col])
    for col in value_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    num_cols = list(value_cols)
    work[num_cols] = work[num_cols].replace([np.inf, -np.inf], np.nan)

    work = work.sort_values(time_col, ascending=True)

    # Aggregazione deterministica su timestamp duplicati per preservare l'unicità dell'indice temporale
    if work[time_col].duplicated().any():
        if agg == "sum":
            work = work.groupby(time_col, as_index=False)[list(value_cols)].sum(min_count=1)
        elif agg == "last":
            work = work.groupby(time_col, as_index=False)[list(value_cols)].last()
        else:
            work = work.groupby(time_col, as_index=False)[list(value_cols)].mean()

    if freq and not is_numeric_time:
        work = work.set_index(time_col)
        if agg == "sum":
            work = work[list(value_cols)].resample(freq).sum(min_count=1)
        elif agg == "last":
            work = work[list(value_cols)].resample(freq).last()
        else:
            work = work[list(value_cols)].resample(freq).mean()
        work = work.dropna().reset_index()
        freq_label = freq
    else:
        work = work.dropna(subset=list(value_cols)).reset_index(drop=True)
        if is_numeric_time:
            freq_label = "sequenziale"
        else:
            deltas = work[time_col].diff().dropna().dt.total_seconds() / 86400.0
            med = float(deltas.median()) if not deltas.empty else 0.0
            if med <= 1.5:
                freq_label = "giornaliera"
            elif med <= 10.0:
                freq_label = "settimanale"
            elif med <= 45.0:
                freq_label = "mensile"
            elif med <= 120.0:
                freq_label = "trimestrale"
            else:
                freq_label = "annuale"

    if len(work) < min_obs:
        raise ValueError(
            f"Osservazioni temporali valide insufficienti ({len(work)} < {min_obs}) dopo allineamento."
        )

    time_labels = [
        val.strftime("%Y-%m-%d") if isinstance(val, (pd.Timestamp,)) else str(val)
        for val in work[time_col]
    ]
    clean_df = work[list(value_cols)].reset_index(drop=True)
    return clean_df, time_labels, freq_label


def _safe_adf(
    values: np.ndarray,
    spec: Literal["n", "c", "ct"] = "c",
    max_lags: Optional[int] = None,
    autolag: Literal["AIC", "BIC", "t-stat"] = "AIC",
) -> ADFTestSpecResult:
    """Esegue il test ADF proteggendo i campioni ridotti o a varianza nulla da errori di rango."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 8 or float(np.std(arr)) < 1e-12:
        return ADFTestSpecResult(
            spec=spec,
            statistic=0.0,
            p_value=1.0,
            lags_used=0,
            n_obs=len(arr),
            critical_values={"1%": -3.43, "5%": -2.86, "10%": -2.57},
            reject_unit_root_5pct=False,
        )

    safe_cap = max(1, (len(arr) // 3) - 2)
    eff_maxlag = min(max_lags, safe_cap) if max_lags is not None else safe_cap
    eff_maxlag = max(0, min(eff_maxlag, len(arr) - 5))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pval, usedlag, nobs, crit, _ = adfuller(
            arr, maxlag=eff_maxlag, regression=spec, autolag=autolag
        )

    return ADFTestSpecResult(
        spec=spec,
        statistic=float(stat),
        p_value=float(pval),
        lags_used=int(usedlag),
        n_obs=int(nobs),
        critical_values={k: float(v) for k, v in crit.items()},
        reject_unit_root_5pct=bool(pval < 0.05),
    )


def _safe_kpss(
    values: np.ndarray,
    spec: Literal["c", "ct"] = "c",
) -> KPSSTestResult:
    """Esegue il test KPSS gestendo l'InterpolationWarning ai bordi della tavola asintotica."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 8 or float(np.std(arr)) < 1e-12:
        return KPSSTestResult(
            spec=spec,
            statistic=0.0,
            p_value=0.10,
            lags_used=0,
            critical_values={"10%": 0.347, "5%": 0.463, "1%": 0.739},
            reject_stationarity_5pct=False,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=InterpolationWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        stat, pval, lags, crit = kpss(arr, regression=spec, nlags="auto")

    if not (np.isfinite(stat) and np.isfinite(pval)):
        return KPSSTestResult(
            spec=spec,
            statistic=0.0,
            p_value=0.10,
            lags_used=int(lags) if np.isfinite(lags) else 0,
            critical_values={k: float(v) for k, v in crit.items()},
            reject_stationarity_5pct=False,
        )

    return KPSSTestResult(
        spec=spec,
        statistic=float(stat),
        p_value=float(pval),
        lags_used=int(lags),
        critical_values={k: float(v) for k, v in crit.items()},
        reject_stationarity_5pct=bool(pval < 0.05),
    )


def _za_intercept_break_rejects(dy: np.ndarray, lags: int, cv_5pct: float = -4.80) -> bool:
    """
    Verifica se l'apparente radice unitaria su Delta y_t sparisce controllando per uno shift
    endogeno nell'intercetta al picco CUSUM (Zivot & Andrews 1992, Model A, valore critico 5% = -4.80).
    Impedisce che una serie I(1) con forte cambio di drift venga confusa con una serie I(2).
    """
    if len(dy) < 25 or float(np.std(dy)) < 1e-12:
        return False
    centered = dy - float(np.mean(dy))
    cs = np.cumsum(centered)
    trim = max(5, int(0.15 * len(dy)))
    if len(dy) <= 2 * trim + 4:
        return False
    split_idx = trim + int(np.argmax(np.abs(cs[trim : len(dy) - trim])))
    d2y = np.diff(dy)
    k = max(0, min(int(lags), min(6, (len(d2y) - 8) // 3)))
    n_eff = len(d2y) - k
    if n_eff < 12:
        return False
    target = d2y[k:]
    dy_l1 = dy[k : len(dy) - 1]
    du = (np.arange(k + 1, len(dy)) >= split_idx).astype(float)
    cols = [np.ones(n_eff), du, dy_l1]
    for j in range(1, k + 1):
        cols.append(d2y[k - j : len(d2y) - j])
    try:
        fit = OLS(target, np.column_stack(cols)).fit()
        return bool(float(fit.tvalues[2]) < cv_5pct)
    except Exception:
        return False


def _check_deterministic_trend_sig(values: np.ndarray, lags: int) -> bool:
    """Verifica con t-test se il trend lineare deterministico è significativo nella regressione ADF con trend."""
    arr = np.asarray(values, dtype=float)
    dy = np.diff(arr)
    k = max(0, min(int(lags), len(dy) - 5))
    n_eff = len(dy) - k
    if n_eff < 8:
        return False
    y_dep = dy[k:]
    y_l1 = arr[k : len(arr) - 1]
    t_vec = np.arange(1, n_eff + 1, dtype=float)
    cols = [np.ones(n_eff), t_vec, y_l1]
    for j in range(1, k + 1):
        cols.append(dy[k - j : len(dy) - j])
    try:
        fit = OLS(y_dep, np.column_stack(cols)).fit()
        return bool(abs(float(fit.tvalues[1])) >= 1.96)
    except Exception:
        return False


def _impose_unit_root_drift_and_break(
    values: np.ndarray, lags_d1: int, alpha: float = 0.05
) -> Tuple[Optional[bool], bool, Optional[float]]:
    """
    Impone gamma = 0 stimando il modello in differenza prima con intercetta (Enders Ch.2 slide 90)
    per verificare la significatività del drift sotto radice unitaria, e controlla se un break
    strutturale nella media di Delta y_t attorno al picco CUSUM può indurre falsi rifiuti ADF.
    """
    dy = np.diff(np.asarray(values, dtype=float))
    if len(dy) < 16 or float(np.std(dy)) < 1e-12:
        return None, False, None
    k = max(0, min(int(lags_d1), (len(dy) - 6) // 2))

    # Individua il potenziale punto di svolta nella media al picco della somma cumulata centrata
    centered = dy - float(np.mean(dy))
    cs = np.cumsum(centered)
    trim = max(5, int(0.15 * len(dy)))
    has_break = False
    p_brk_out: Optional[float] = None
    split_idx = len(dy) // 2
    if len(dy) > 2 * trim + 2:
        rel_idx = int(np.argmax(np.abs(cs[trim : len(dy) - trim])))
        split_idx = trim + rel_idx
        seg1, seg2 = dy[:split_idx], dy[split_idx:]
        if len(seg1) >= 5 and len(seg2) >= 5:
            try:
                _, p_welch = stats.ttest_ind(seg1, seg2, equal_var=False)
                p_brk = float(p_welch) if np.isfinite(p_welch) else 1.0
                has_break = bool(p_brk < 0.01)
                p_brk_out = p_brk
            except Exception:
                pass

    # Sotto gamma = 0 (modello in differenze prime), se esiste una rottura nella media si include
    # la dummy di regime per evitare che i ritardi AR assorbano artificialmente il salto di drift,
    # testando congiuntamente l'assenza di drift in entrambi i regimi (H0: alpha_0 = theta = 0).
    eff_k = min(k, 4) if has_break else k
    n_eff = len(dy) - eff_k
    target = dy[eff_k:]
    cols = [np.ones(n_eff)]
    if has_break:
        du_g0 = (np.arange(eff_k, len(dy)) >= split_idx).astype(float)
        cols.append(du_g0)
    for j in range(1, eff_k + 1):
        cols.append(dy[eff_k - j : len(dy) - j])

    drift_sig: Optional[bool] = None
    try:
        fit_g0 = OLS(target, np.column_stack(cols)).fit()
        if has_break:
            r_mat = np.zeros((2, len(fit_g0.params)), dtype=float)
            r_mat[0, 0] = 1.0
            r_mat[1, 1] = 1.0
            f_drift = fit_g0.f_test(r_mat)
            drift_sig = bool(float(np.asarray(f_drift.pvalue).item()) < alpha)
        else:
            drift_sig = bool(float(fit_g0.pvalues[0]) < alpha)
    except Exception:
        drift_sig = None

    return drift_sig, has_break, p_brk_out


def diagnose_stationarity(
    series: Sequence[float] | pd.Series,
    name: str = "series",
    max_lags: Optional[int] = None,
    autolag: Literal["AIC", "BIC", "t-stat"] = "AIC",
    alpha: float = 0.05,
) -> SeriesIntegrationProfile:
    """
    Procedura sequenziale Top-Down (prima I(2) vs I(1) sulle differenze, poi gerarchia ct -> c -> n
    sui livelli con imposizione gamma = 0 per il drift e controllo di rottura del drift).
    """
    arr = np.asarray(series, dtype=float)
    arr = arr[np.isfinite(arr)]

    adf_c = _safe_adf(arr, spec="c", max_lags=max_lags, autolag=autolag)
    adf_ct = _safe_adf(arr, spec="ct", max_lags=max_lags, autolag=autolag)
    adf_n = _safe_adf(arr, spec="n", max_lags=max_lags, autolag=autolag)

    kpss_c = _safe_kpss(arr, spec="c")
    kpss_ct = _safe_kpss(arr, spec="ct")

    diff1 = np.diff(arr)
    adf_d1 = _safe_adf(diff1, spec="c", max_lags=max_lags, autolag=autolag) if len(diff1) >= 8 else None
    kpss_d1 = _safe_kpss(diff1, spec="c") if len(diff1) >= 8 else None

    diff2 = np.diff(diff1)
    adf_d2 = _safe_adf(diff2, spec="c", max_lags=max_lags, autolag=autolag) if len(diff2) >= 8 else None

    drift_sig, drift_break, drift_break_p = _impose_unit_root_drift_and_break(
        arr, lags_d1=adf_d1.lags_used if adf_d1 is not None else 0, alpha=alpha
    )

    adf_c_stat = adf_c.p_value < alpha
    kpss_c_stat = kpss_c.p_value >= alpha
    adf_ct_stat = adf_ct.p_value < alpha
    kpss_ct_stat = kpss_ct.p_value >= alpha
    trend_sig = _check_deterministic_trend_sig(arr, adf_ct.lags_used) if adf_ct_stat else False

    # Step 0: esclude prima radici unitarie multiple I(2) perché l'ADF in livello assume al massimo I(1),
    # distinguendo però una vera serie I(2) da una serie I(1) con rottura del drift su Delta y_t (Zivot-Andrews Model A).
    d1_stationary_with_break = bool(
        drift_break
        and adf_d1 is not None
        and _za_intercept_break_rejects(diff1, lags=adf_d1.lags_used)
    )
    is_i2 = bool(
        adf_d1 is not None
        and adf_d1.p_value >= alpha
        and not d1_stationary_with_break
        and (kpss_d1 is not None and kpss_d1.p_value < alpha)
        and adf_d2 is not None
        and adf_d2.p_value < alpha
    )

    if is_i2 and adf_d1 is not None and adf_d2 is not None:
        order: Literal["I(0)", "I(1)", "I(2)", "Trend-Stationary", "Inconclusive"] = "I(2)"
        rationale = (
            f"La differenza prima conserva una radice unitaria "
            f"(ADF d1 p={adf_d1.p_value:.4f}, KPSS d1 p={kpss_d1.p_value if kpss_d1 else 1.0:.4f}); "
            f"stazionarietà raggiunta alla differenza seconda (ADF d2 p={adf_d2.p_value:.4f})."
        )
    elif adf_ct_stat and kpss_ct_stat and trend_sig and not kpss_c_stat:
        order = "Trend-Stationary"
        rationale = (
            f"Gerarchia ct -> c: ADF con trend rigetta la radice unitaria (p={adf_ct.p_value:.4f}) "
            f"con trend deterministico significativo e KPSS attorno al trend non rigetta (p={kpss_ct.p_value:.4f})."
        )
    elif adf_c_stat and kpss_c_stat:
        order = "I(0)"
        rationale = (
            f"ADF con intercetta rigetta la radice unitaria (p={adf_c.p_value:.4f}) "
            f"e KPSS non rigetta la stazionarietà in livello (p={kpss_c.p_value:.4f})."
        )
    elif adf_ct_stat and kpss_ct_stat:
        order = "Trend-Stationary"
        rationale = (
            f"ADF con trend rigetta la radice unitaria (p={adf_ct.p_value:.4f}) "
            f"e KPSS attorno al trend non rigetta la stazionarietà (p={kpss_ct.p_value:.4f})."
        )
    elif adf_d1 is not None and (
        (adf_d1.p_value < alpha and (kpss_d1 is None or kpss_d1.p_value >= alpha))
        or d1_stationary_with_break
    ):
        order = "I(1)"
        drift_note = "con drift significativo" if drift_sig else "senza drift significativo"
        brk_note = " (rilevato rallentamento/break nella crescita media)" if drift_break else ""
        rationale = (
            f"Serie I(1) {drift_note}{brk_note} (ADF ct p={adf_ct.p_value:.4f}, ADF c p={adf_c.p_value:.4f}, "
            f"KPSS c p={kpss_c.p_value:.4f}); differenza prima stazionaria attorno al proprio regime."
        )
    elif (
        adf_d1 is not None
        and not d1_stationary_with_break
        and (adf_d1.p_value >= alpha or (kpss_d1 is not None and kpss_d1.p_value < alpha))
        and adf_d2 is not None
        and adf_d2.p_value < alpha
    ):
        order = "I(2)"
        rationale = (
            f"La differenza prima non risulta stabilmente stazionaria "
            f"(ADF d1 p={adf_d1.p_value:.4f}, KPSS d1 p={kpss_d1.p_value if kpss_d1 else 1.0:.4f}); "
            f"stazionarietà raggiunta alla differenza seconda (ADF d2 p={adf_d2.p_value:.4f})."
        )
    elif adf_d1 is not None and adf_d1.p_value < alpha:
        order = "I(1)"
        brk_note = " coerente con rottura del drift su Δy" if drift_break else ""
        rationale = (
            f"Conflitto in livello{brk_note} (ADF c p={adf_c.p_value:.4f}, KPSS c p={kpss_c.p_value:.4f}) "
            f"risolto con ADF in differenza prima (p={adf_d1.p_value:.4f})."
        )
    else:
        order = "Inconclusive"
        rationale = (
            f"Segnali contrastanti tra ADF (p={adf_c.p_value:.4f}) e KPSS (p={kpss_c.p_value:.4f}), "
            "coerenti con possibili rotture strutturali o memoria lunga."
        )

    return SeriesIntegrationProfile(
        variable=name,
        n_obs=len(arr),
        adf_levels=[adf_c, adf_ct, adf_n],
        kpss_levels=[kpss_c, kpss_ct],
        adf_first_diff=adf_d1,
        kpss_first_diff=kpss_d1,
        adf_second_diff=adf_d2,
        drift_significant_under_unit_root=drift_sig,
        drift_break_detected=drift_break,
        drift_break_p_value=drift_break_p,
        integration_order=order,
        decision_rationale=rationale,
    )


