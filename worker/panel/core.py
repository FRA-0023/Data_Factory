"""Helper matriciali OLS, covarianza cluster Arellano e preparazione frame panel."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from worker.contracts.econometrics import RegressionCoefficient
from worker.contracts.panel_econometrics import (
    PanelStructureSummary,
)


def _interp_table(val: float, table: Dict[int, Any]) -> Any:
    keys = sorted(table.keys())
    if val <= keys[0]:
        return table[keys[0]]
    if val >= keys[-1]:
        return table[keys[-1]]
    for i in range(len(keys) - 1):
        k0, k1 = keys[i], keys[i + 1]
        if k0 <= val <= k1:
            w = (val - k0) / float(k1 - k0)
            v0, v1 = table[k0], table[k1]
            if isinstance(v0, tuple):
                return tuple(v0[j] * (1.0 - w) + v1[j] * w for j in range(len(v0)))
            return float(v0 * (1.0 - w) + v1 * w)
    return table[keys[-1]]


def _solve_ols_matrices(
    X: np.ndarray,
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Risolve OLS con guardia su rango e numero di condizionamento prima del fallback pseudo-inverso."""
    xtx = X.T @ X
    k = X.shape[1]
    rank = int(np.linalg.matrix_rank(X))
    cond = float(np.linalg.cond(X)) if k > 0 else 1.0
    rank_ok = bool(rank == k and math.isfinite(cond) and cond < 1e10)
    if rank_ok:
        try:
            xtx_inv = np.linalg.inv(xtx)
        except np.linalg.LinAlgError:
            rank_ok = False
            xtx_inv = np.linalg.pinv(xtx)
    else:
        xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    return beta, xtx_inv, resid, rank_ok


def _arellano_cluster_cov(
    X: np.ndarray,
    resid: np.ndarray,
    entities: np.ndarray,
    xtx_inv: np.ndarray,
    df_resid: int,
) -> Tuple[np.ndarray, int]:
    """
    Covarianza sandwich clusterizzata per entità di Arellano (1987) / Cameron-Miller CR1:
    assorbe sia eteroschedasticità sia autocorrelazione seriale arbitraria intra-individuo.
    """
    unique_entities = np.unique(entities)
    n_ent = len(unique_entities)
    n_obs, k = X.shape
    meat = np.zeros((k, k), dtype=float)
    for ent in unique_entities:
        idx = entities == ent
        score = X[idx].T @ resid[idx]
        meat += np.outer(score, score)
    # Fattore di correzione per piccoli campioni allineato a Cameron-Miller CR1
    scale = (n_ent / max(n_ent - 1, 1)) * ((n_obs - 1.0) / max(df_resid, 1))
    cov = scale * (xtx_inv @ meat @ xtx_inv)
    return cov, max(n_ent - 1, 1)


def _build_coefficients(
    terms: Sequence[str],
    beta: np.ndarray,
    cov: np.ndarray,
    dof: int,
) -> List[RegressionCoefficient]:
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    t_crit = float(stats.t.ppf(0.975, max(dof, 1)))
    coefs: List[RegressionCoefficient] = []
    for j, term in enumerate(terms):
        b = float(beta[j])
        s = float(se[j])
        t_val = float(b / s) if s > 1e-15 else 0.0
        p_val = float(2.0 * stats.t.sf(abs(t_val), max(dof, 1))) if s > 1e-15 else 1.0
        coefs.append(
            RegressionCoefficient(
                term=str(term),
                estimate=b,
                std_error=s,
                t_stat=t_val,
                p_value=p_val,
                ci95_low=float(b - t_crit * s),
                ci95_high=float(b + t_crit * s),
            )
        )
    return coefs


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if sst <= 1e-15:
        return 0.0
    sse = float(np.sum((y_true - y_pred) ** 2))
    return float(1.0 - sse / sst)


def _safe_corr_sq(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return float(r * r) if math.isfinite(r) else 0.0


def prepare_panel_frame(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    dependent_var: str,
    regressors: Sequence[str],
) -> Tuple[pd.DataFrame, PanelStructureSummary]:
    """
    Valida l'unicità degli indici (entity, time), classifica il pannello (balanced vs unbalanced)
    e separa automaticamente le covariate costanti nel tempo da quelle tempo-varianti.
    """
    needed = [entity_col, time_col, dependent_var, *regressors]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Colonne mancanti nel dataset panel: {missing}")
    if not regressors:
        raise ValueError("Specificare almeno un regressore per la stima panel.")

    work = df[needed].copy()
    for col in [dependent_var, *regressors]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    num_cols = [dependent_var, *regressors]
    work[num_cols] = work[num_cols].replace([np.inf, -np.inf], np.nan)
    work = work.dropna(subset=needed).copy()
    if work.empty:
        raise ValueError("Nessuna osservazione valida disponibile dopo la rimozione dei missing.")

    dup_mask = work.duplicated(subset=[entity_col, time_col], keep=False)
    if dup_mask.any():
        n_dup = int(dup_mask.sum())
        raise ValueError(
            f"Indice panel ({entity_col}, {time_col}) non univoco: rilevate {n_dup} righe duplicate."
        )

    work = work.sort_values([entity_col, time_col], ascending=[True, True]).reset_index(drop=True)
    counts = work.groupby(entity_col)[time_col].count()
    n_entities = int(len(counts))
    if n_entities < 2:
        raise ValueError("Servono almeno 2 entità distinte per l'analisi panel.")

    min_t = int(counts.min())
    max_t = int(counts.max())
    mean_t = float(counts.mean())
    n_periods = int(work[time_col].nunique())
    is_balanced = bool(min_t == max_t and len(work) == n_entities * n_periods)

    # Identifica covariate costanti nel tempo dentro tutte le entità per prevenire collinearità in FE
    time_inv: List[str] = []
    time_var: List[str] = []
    for col in regressors:
        within_dev = work[col] - work.groupby(entity_col)[col].transform("mean")
        if float(np.max(np.abs(within_dev.values))) < 1e-10:
            time_inv.append(col)
        else:
            time_var.append(col)

    summary = PanelStructureSummary(
        entity_col=entity_col,
        time_col=time_col,
        n_entities=n_entities,
        n_periods=n_periods,
        min_periods=min_t,
        max_periods=max_t,
        mean_periods=round(mean_t, 3),
        n_obs=int(len(work)),
        is_balanced=is_balanced,
        time_invariant_regressors=time_inv,
        time_varying_regressors=time_var,
    )
    return work, summary


def _compute_three_r2(
    df: pd.DataFrame,
    entity_col: str,
    dependent_var: str,
    used_regressors: Sequence[str],
    beta_slopes: np.ndarray,
    intercept: float,
) -> Tuple[float, float, float]:
    y = df[dependent_var].values.astype(float)
    X_sl = df[list(used_regressors)].values.astype(float)
    xb = X_sl @ beta_slopes

    y_bar_i = df.groupby(entity_col)[dependent_var].transform("mean").values.astype(float)
    xb_bar_i = (
        pd.Series(xb, index=df.index).groupby(df[entity_col]).transform("mean").values.astype(float)
    )
    r2_within = _safe_corr_sq(y - y_bar_i, xb - xb_bar_i)
    entity_means_y = df.groupby(entity_col)[dependent_var].mean().values.astype(float)
    entity_means_xb = pd.Series(xb, index=df.index).groupby(df[entity_col]).mean().values.astype(float)
    r2_between = _safe_corr_sq(entity_means_y, entity_means_xb)
    r2_overall = _safe_corr_sq(y, intercept + xb)
    return r2_within, r2_between, r2_overall


