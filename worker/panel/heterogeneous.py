"""Stimatori panel eterogenei (MG, CCEP, CCEMG) e test di omogeneita delle pendenze Pesaran-Yamagata."""

from __future__ import annotations

import math
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from worker.contracts.panel_econometrics import (
    PanelEstimatorResult,
    PanelStructureSummary,
    SlopeHomogeneityResult,
)

from worker.panel.core import _build_coefficients, _safe_r2, _solve_ols_matrices
from worker.panel.estimators import estimate_within_fe


def _cce_project_entity(
    df_ent: pd.DataFrame,
    dependent_var: str,
    tv_regs: Sequence[str],
    cs_means: pd.DataFrame,
    time_col: str,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    merged = df_ent[[time_col, dependent_var, *tv_regs]].merge(cs_means, on=time_col, how="inner")
    h_cols = [c for c in cs_means.columns if c != time_col]
    # Servono almeno (1 + len(h_cols) + len(tv_regs) + 1) osservazioni temporali per entità
    if len(merged) <= 1 + len(h_cols) + len(tv_regs) + 1:
        return None
    y_i = merged[dependent_var].values.astype(float)
    X_i = merged[list(tv_regs)].values.astype(float)
    H_i = np.column_stack([np.ones(len(merged)), merged[h_cols].values.astype(float)])
    h_pinv = np.linalg.pinv(H_i.T @ H_i)
    proj_coeff = h_pinv @ H_i.T
    return X_i - H_i @ (proj_coeff @ X_i), y_i - H_i @ (proj_coeff @ y_i)


def estimate_ccep(
    df: pd.DataFrame,
    structure: PanelStructureSummary,
    dependent_var: str,
    regressors: Sequence[str],
) -> Optional[PanelEstimatorResult]:
    """
    Common Correlated Effects Pooled (Pesaran, 2006): proietta fuori le medie cross-section
    (ybar_t, xbar_t) per ciascun individuo e calcola la stima pooled con varianza non parametrica.
    """
    tv_regs = [r for r in regressors if r in structure.time_varying_regressors]
    if not tv_regs:
        return None

    ent_col, time_col = structure.entity_col, structure.time_col
    cs_cols = [dependent_var, *tv_regs]
    cs_means = df.groupby(time_col)[cs_cols].mean().reset_index()
    cs_means.columns = [time_col] + [f"_cs_{c}" for c in cs_cols]

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    beta_indivs: List[np.ndarray] = []
    ent_used = 0
    k = len(tv_regs)

    for _, g in df.groupby(ent_col):
        proj = _cce_project_entity(g, dependent_var, tv_regs, cs_means, time_col)
        if proj is None:
            continue
        MX_i, My_i = proj
        if np.linalg.matrix_rank(MX_i) < k:
            continue
        X_list.append(MX_i)
        y_list.append(My_i)
        b_i, _, _, ok_i = _solve_ols_matrices(MX_i, My_i)
        if ok_i:
            beta_indivs.append(b_i)
        ent_used += 1

    if ent_used < 2:
        return None

    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    beta_ccep, xtx_inv, resid, _ = _solve_ols_matrices(X_all, y_all)
    df_resid = max(len(y_all) - ent_used * (2 + len(tv_regs)) - k, 1)

    if len(beta_indivs) >= 3:
        B = np.vstack(beta_indivs)
        diff = B - beta_ccep[None, :]
        cov = (diff.T @ diff) / (len(beta_indivs) * (len(beta_indivs) - 1))
        dof = len(beta_indivs) - 1
        se_type: Literal["classical", "nonparametric_mg"] = "nonparametric_mg"
    else:
        sigma2 = float(np.sum(resid ** 2)) / df_resid
        cov = sigma2 * xtx_inv
        dof = df_resid
        se_type = "classical"

    coefs = _build_coefficients(tv_regs, beta_ccep, cov, dof)
    r2_proj = _safe_r2(y_all, X_all @ beta_ccep)
    return PanelEstimatorResult(
        estimator="ccep",
        se_type=se_type,
        n_obs=len(y_all),
        n_entities=ent_used,
        n_periods=structure.n_periods,
        df_resid=df_resid,
        r_squared_within=round(r2_proj, 6),
        dropped_time_invariant=[r for r in regressors if r not in tv_regs],
        coefficients=coefs,
    )


def _estimate_mg_core(
    df: pd.DataFrame,
    structure: PanelStructureSummary,
    dependent_var: str,
    regressors: Sequence[str],
    augment_cce: bool,
) -> Optional[Tuple[PanelEstimatorResult, np.ndarray, List[np.ndarray]]]:
    tv_regs = [r for r in regressors if r in structure.time_varying_regressors]
    if not tv_regs:
        return None

    ent_col, time_col = structure.entity_col, structure.time_col
    cs_means: Optional[pd.DataFrame] = None
    if augment_cce:
        cs_cols = [dependent_var, *tv_regs]
        cs_means = df.groupby(time_col)[cs_cols].mean().reset_index()
        cs_means.columns = [time_col] + [f"_cs_{c}" for c in cs_cols]

    betas: List[np.ndarray] = []
    n_obs_used = 0
    k = len(tv_regs)

    for _, g in df.groupby(ent_col):
        if augment_cce and cs_means is not None:
            proj = _cce_project_entity(g, dependent_var, tv_regs, cs_means, time_col)
            if proj is None:
                continue
            X_i, y_i = proj
            if np.linalg.matrix_rank(X_i) < k:
                continue
            b_i, _, _, ok_i = _solve_ols_matrices(X_i, y_i)
            if ok_i:
                betas.append(b_i)
                n_obs_used += len(y_i)
        else:
            if len(g) <= k + 2:
                continue
            y_i = g[dependent_var].values.astype(float)
            X_i = np.column_stack([np.ones(len(g)), g[tv_regs].values.astype(float)])
            b_i, _, _, ok_i = _solve_ols_matrices(X_i, y_i)
            if ok_i:
                betas.append(b_i[1:])
                n_obs_used += len(y_i)

    if len(betas) < 2:
        return None

    B = np.vstack(betas)
    n_ent = len(betas)
    beta_mg = np.mean(B, axis=0)
    diff = B - beta_mg[None, :]
    cov = (diff.T @ diff) / (n_ent * (n_ent - 1))
    coefs = _build_coefficients(tv_regs, beta_mg, cov, n_ent - 1)

    res = PanelEstimatorResult(
        estimator="ccemg" if augment_cce else "mean_group",
        se_type="nonparametric_mg",
        n_obs=n_obs_used,
        n_entities=n_ent,
        n_periods=structure.n_periods,
        df_resid=max(n_obs_used - n_ent * (k + 1), 1),
        dropped_time_invariant=[r for r in regressors if r not in tv_regs],
        coefficients=coefs,
    )
    return res, beta_mg, betas


def estimate_mean_group(
    df: pd.DataFrame,
    structure: PanelStructureSummary,
    dependent_var: str,
    regressors: Sequence[str],
) -> Optional[PanelEstimatorResult]:
    """Mean Group Estimator (Pesaran & Smith, 1995): media non ponderata delle OLS individuali."""
    out = _estimate_mg_core(df, structure, dependent_var, regressors, augment_cce=False)
    return out[0] if out is not None else None


def estimate_ccemg(
    df: pd.DataFrame,
    structure: PanelStructureSummary,
    dependent_var: str,
    regressors: Sequence[str],
) -> Optional[PanelEstimatorResult]:
    """Common Correlated Effects Mean Group (Pesaran, 2006): MG su regressioni individuali aumentate con CCE."""
    out = _estimate_mg_core(df, structure, dependent_var, regressors, augment_cce=True)
    return out[0] if out is not None else None


def run_pesaran_yamagata_test(
    df: pd.DataFrame,
    structure: PanelStructureSummary,
    dependent_var: str,
    regressors: Sequence[str],
) -> Optional[SlopeHomogeneityResult]:
    """
    Test di omogeneità delle pendenze di Pesaran & Yamagata (2008):
    verifica H0: beta_i = beta per tutti gli individui confrontando le stime individuali con la stima WFE.
    """
    tv_regs = [r for r in regressors if r in structure.time_varying_regressors]
    if not tv_regs:
        return None

    ent_col = structure.entity_col
    k = len(tv_regs)

    # Stima preliminare pooled FE per ottenere le varianze individuali sigma_i^2
    fe_out = estimate_within_fe(df, structure, dependent_var, tv_regs, effect="oneway", cluster_se=False)
    if fe_out is None:
        return None
    fe_res = fe_out[0]
    fe_terms = [c.term for c in fe_res.coefficients]
    if not fe_terms:
        return None
    k = len(fe_terms)
    beta_fe = np.array([c.estimate for c in fe_res.coefficients], dtype=float)

    num_wfe = np.zeros((k, k), dtype=float)
    den_wfe = np.zeros(k, dtype=float)
    unit_mats: List[Tuple[np.ndarray, np.ndarray, float, int]] = []

    for _, g in df.groupby(ent_col):
        t_i = len(g)
        if t_i <= k + 2:
            continue
        y_i = g[dependent_var].values.astype(float)
        X_i = g[fe_terms].values.astype(float)
        M1_y = y_i - np.mean(y_i)
        M1_X = X_i - np.mean(X_i, axis=0)
        if np.linalg.matrix_rank(M1_X) < k:
            continue
        b_i, _, r_i, ok_i = _solve_ols_matrices(M1_X, M1_y)
        if not ok_i:
            continue
        e_fe_i = M1_y - M1_X @ beta_fe
        sigma2_i = max(float(np.sum(e_fe_i ** 2)) / max(t_i - k - 1, 1), 1e-12)
        xmx = M1_X.T @ M1_X
        num_wfe += xmx / sigma2_i
        den_wfe += (M1_X.T @ M1_y) / sigma2_i
        unit_mats.append((b_i, xmx, sigma2_i, t_i))

    if len(unit_mats) < 3 or np.linalg.matrix_rank(num_wfe) < k:
        return None

    beta_wfe = np.linalg.solve(num_wfe, den_wfe)
    s_stat = 0.0
    t_vals: List[int] = []
    for b_i, xmx, sigma2_i, t_i in unit_mats:
        d = b_i - beta_wfe
        s_stat += float(d @ (xmx / sigma2_i) @ d)
        t_vals.append(t_i)

    n_used = len(unit_mats)
    t_mean = float(np.mean(t_vals))
    delta = math.sqrt(n_used) * ((s_stat / n_used) - k) / math.sqrt(2.0 * k)
    var_adj = (2.0 * k * max(t_mean - k - 1.0, 1.0)) / (t_mean + 1.0)
    delta_adj = math.sqrt(n_used) * ((s_stat / n_used) - k) / math.sqrt(max(var_adj, 1e-12))
    p_val = float(2.0 * stats.norm.sf(abs(delta_adj)))
    reject = bool(p_val < 0.05)

    return SlopeHomogeneityResult(
        delta_stat=round(delta, 4),
        delta_adj_stat=round(delta_adj, 4),
        p_value=p_val,
        reject_homogeneity_5pct=reject,
        n_entities_used=n_used,
        rationale=(
            f"Pesaran-Yamagata Delta_adj = {delta_adj:.3f} (p = {p_val:.4e}): "
            + (
                "rifiuta H0 di pendenze omogenee; preferire stimatori eterogenei (MG/CCEMG)."
                if reject
                else "non rifiuta H0 di pendenze omogenee; stimatori pooled consistenti."
            )
        ),
    )


