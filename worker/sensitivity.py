"""
Motore deterministico di analisi di sensibilita strutturale: Curva delle Specificazioni
(Simonsohn, Simmons e Nelson 2020) e limiti di stabilita ai confondenti non osservati di Oster (2019).
"""

from __future__ import annotations

from itertools import combinations
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from worker.contracts import SingleSpecificationRun, SpecificationCurveResult
from worker.econometric_advanced import compute_ols_robust


def compute_oster_bounds(
    beta_uncontrolled: float,
    r2_uncontrolled: float,
    beta_controlled: float,
    r2_controlled: float,
    r_max_multiplier: float = 1.3,
) -> Tuple[float, Optional[float], Optional[float], bool]:
    """
    Calcola lo stimatore ristretto di Oster (2019, JBES) confrontando regressione corta e lunga
    sullo stesso campione effettivo. Restituisce (r_max, oster_delta, bias_adjusted_beta, zero_excluded).
    """
    r2_u = float(np.clip(r2_uncontrolled, 0.0, 1.0))
    r2_c = float(np.clip(r2_controlled, 0.0, 1.0))
    # La soglia empirica 1.3 * R2 calibrata da Oster su esperimenti randomizzati stima il tetto massimo
    # spiegabile al netto del rumore idiosincratico di misura della variabile dipendente.
    r_max = float(min(1.0, max(r2_c, r_max_multiplier * r2_c)))

    if r2_c <= r2_u + 1e-9 or r_max <= r2_c + 1e-9:
        shift = abs(beta_uncontrolled - beta_controlled)
        if shift < 1e-9:
            delta_val = 99.99 if (r2_c > r2_u + 1e-9 and abs(beta_controlled) > 1e-12) else None
            return round(r_max, 4), delta_val, round(beta_controlled, 6), abs(beta_controlled) > 1e-12
        if r2_c >= 1.0 - 1e-9 and abs(beta_controlled) > 1e-12:
            return round(r_max, 4), 99.99, round(beta_controlled, 6), True
        return round(r_max, 4), None, round(beta_controlled, 6), False

    r2_ratio = (r_max - r2_c) / (r2_c - r2_u)
    beta_star = float(beta_controlled - (beta_uncontrolled - beta_controlled) * r2_ratio)

    denom = (beta_uncontrolled - beta_controlled) * (r_max - r2_c)
    if abs(denom) < 1e-12:
        delta: Optional[float] = 99.99 if abs(beta_controlled) > 1e-12 else 0.0
    else:
        raw_delta = (beta_controlled * (r2_c - r2_u)) / denom
        delta = round(float(np.sign(raw_delta) * min(abs(raw_delta), 99.99)), 4)

    # Se l'intervallo identificato [beta_controlled, beta_star] non attraversa lo zero,
    # un confondente omesso di forza pari a tutte le covariate osservate non ribalta il segno economico.
    zero_excluded = bool(
        (beta_controlled > 0.0 and beta_star > 0.0) or (beta_controlled < 0.0 and beta_star < 0.0)
    )
    return round(r_max, 4), delta, round(beta_star, 6), zero_excluded


def _generate_control_subsets(controls: List[str], max_subsets: int = 16) -> List[List[str]]:
    """Costruisce una griglia deterministica di sottoinsiemi includendo sempre modello vuoto e modello saturo."""
    if not controls:
        return [[]]
    k = len(controls)
    if k <= 4:
        all_subs = [list(c) for r in range(k + 1) for c in combinations(controls, r)]
        if len(all_subs) <= max_subsets:
            return all_subs
        trimmed = all_subs[: max(1, max_subsets - 1)]
        if list(controls) not in trimmed:
            trimmed.append(list(controls))
        return trimmed

    subsets: List[List[str]] = [[]]
    for c in controls:
        if len(subsets) < max_subsets - 1:
            subsets.append([c])
    for c in controls:
        if len(subsets) < max_subsets - 1:
            leave_one = [x for x in controls if x != c]
            if leave_one not in subsets:
                subsets.append(leave_one)
    if controls not in subsets:
        subsets.append(list(controls))
    return subsets


def _winsorize_frame(df: pd.DataFrame, cols: Sequence[str], level: float) -> pd.DataFrame:
    """Applica winsorization simmetrica alle sole variabili continue, lasciando intatti gli indicatori binari."""
    if level <= 0.0:
        return df
    out = df.copy()
    for col in cols:
        if col not in out.columns or not np.issubdtype(out[col].dtype, np.number):
            continue
        series = out[col].dropna()
        if series.nunique() <= 2:
            continue
        lo = float(np.percentile(series, level * 100.0))
        hi = float(np.percentile(series, (1.0 - level) * 100.0))
        out[col] = out[col].clip(lower=lo, upper=hi)
    return out


def compute_specification_curve(
    df: pd.DataFrame,
    dependent_var: str,
    treatment_var: str,
    candidate_controls: Optional[Sequence[str]] = None,
    forbidden_controls: Optional[Sequence[str]] = None,
    cluster_col: Optional[str] = None,
    winsor_levels: Sequence[float] = (0.0, 0.01, 0.025),
    r_max_multiplier: float = 1.3,
    max_control_subsets: int = 16,
) -> Optional[SpecificationCurveResult]:
    """
    Esegue la curva delle specificazioni combinando sottoinsiemi di controlli ammissibili,
    taglio simmetrico delle code estreme e struttura di covarianza degli errori standard.
    """
    if dependent_var not in df.columns or treatment_var not in df.columns:
        return None

    forbidden = {c.lower() for c in (forbidden_controls or [])}
    excluded = {dependent_var.lower(), treatment_var.lower()} | forbidden
    if cluster_col:
        excluded.add(cluster_col.lower())

    valid_controls = [
        c for c in (candidate_controls or [])
        if c in df.columns
        and c.lower() not in excluded
        and np.issubdtype(df[c].dtype, np.number)
    ]

    # Fissiamo il campione comune non mancante per il confronto di Oster tra modello corto e modello lungo:
    # questo evita che variazioni di composizione campionaria dovute ai missing simulino un bias da variabile omessa.
    core_cols = [dependent_var, treatment_var] + valid_controls + ([cluster_col] if cluster_col and cluster_col in df.columns else [])
    common_df = df[core_cols].dropna()
    if len(common_df) < len(valid_controls) + 6:
        return None

    uncontrolled_ols = compute_ols_robust(common_df, dependent_var, [treatment_var])
    controlled_ols = compute_ols_robust(common_df, dependent_var, [treatment_var] + valid_controls)
    if uncontrolled_ols is None or controlled_ols is None:
        return None

    u_coef = next((c for c in uncontrolled_ols.coefficients if c.term == treatment_var), None)
    c_coef = next((c for c in controlled_ols.coefficients if c.term == treatment_var), None)
    if u_coef is None or c_coef is None:
        return None

    r_max, oster_delta, oster_beta_star, zero_excl = compute_oster_bounds(
        beta_uncontrolled=u_coef.estimate,
        r2_uncontrolled=uncontrolled_ols.r_squared,
        beta_controlled=c_coef.estimate,
        r2_controlled=controlled_ols.r_squared,
        r_max_multiplier=r_max_multiplier,
    )

    subsets = _generate_control_subsets(valid_controls, max_subsets=max_control_subsets)
    has_clusters = bool(cluster_col and cluster_col in common_df.columns and common_df[cluster_col].dropna().nunique() >= 5)
    se_modes: List[Optional[str]] = [None, cluster_col] if has_clusters else [None]

    runs: List[SingleSpecificationRun] = []
    idx = 1
    for w_lvl in winsor_levels:
        work_df = _winsorize_frame(common_df, [dependent_var, treatment_var] + valid_controls, w_lvl)
        for ctrl_sub in subsets:
            for cl_arg in se_modes:
                res = compute_ols_robust(work_df, dependent_var, [treatment_var] + ctrl_sub, cluster_col=cl_arg)
                if res is None:
                    continue
                t_coef = next((c for c in res.coefficients if c.term == treatment_var), None)
                if t_coef is None:
                    continue
                runs.append(
                    SingleSpecificationRun(
                        spec_id=f"SPEC_{idx:03d}",
                        controls=list(ctrl_sub),
                        winsor_level=float(w_lvl),
                        se_type=res.se_type,
                        estimate=round(t_coef.estimate, 6),
                        std_error=round(t_coef.std_error, 6),
                        p_value=round(t_coef.p_value, 6),
                        ci95_low=round(t_coef.ci95_low, 6),
                        ci95_high=round(t_coef.ci95_high, 6),
                        r_squared=round(res.r_squared, 4),
                        n_obs=res.n_obs,
                    )
                )
                idx += 1

    if not runs:
        return None

    runs.sort(key=lambda r: r.estimate)
    ests = np.array([r.estimate for r in runs], dtype=float)
    median_est = float(np.median(ests))
    iqr_est = float(np.percentile(ests, 75) - np.percentile(ests, 25))

    ref_sign = np.sign(c_coef.estimate) if abs(c_coef.estimate) > 1e-12 else np.sign(median_est)
    if ref_sign == 0:
        same_sign_mask = np.ones(len(runs), dtype=bool)
    else:
        same_sign_mask = np.sign(ests) == ref_sign

    share_same_sign = float(100.0 * np.mean(same_sign_mask))
    sig_mask = np.array([r.p_value < 0.05 for r in runs], dtype=bool) & same_sign_mask
    share_sig = float(100.0 * np.mean(sig_mask))

    if share_same_sign < 80.0:
        verdict = "FRAGILE_SIGN_FLIP"
    elif valid_controls and (not zero_excl or (oster_delta is not None and abs(oster_delta) < 1.0)):
        verdict = "UNOBSERVABLE_VULNERABLE"
    elif share_sig < 70.0:
        verdict = "SENSITIVE_TO_CONTROLS"
    else:
        verdict = "ROBUST"

    return SpecificationCurveResult(
        dependent_var=dependent_var,
        treatment_var=treatment_var,
        n_specifications=len(runs),
        median_estimate=round(median_est, 6),
        min_estimate=round(float(np.min(ests)), 6),
        max_estimate=round(float(np.max(ests)), 6),
        iqr_estimate=round(iqr_est, 6),
        share_same_sign_pct=round(share_same_sign, 1),
        share_significant_pct=round(share_sig, 1),
        uncontrolled_beta=round(u_coef.estimate, 6),
        uncontrolled_r2=round(uncontrolled_ols.r_squared, 4),
        controlled_beta=round(c_coef.estimate, 6),
        controlled_r2=round(controlled_ols.r_squared, 4),
        r_max_assumed=r_max,
        oster_delta=oster_delta,
        oster_bias_adjusted_beta=oster_beta_star,
        zero_excluded_from_identified_set=zero_excl,
        robustness_verdict=verdict,
        specifications=runs,
    )
