"""Stimatori panel classici: Pooled OLS, Between, Within FE e Random Effects."""

from __future__ import annotations

import math
from typing import Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from worker.contracts.panel_econometrics import (
    PanelEstimatorResult,
    PanelStructureSummary,
)

from worker.panel.core import (
    _arellano_cluster_cov,
    _build_coefficients,
    _compute_three_r2,
    _safe_r2,
    _solve_ols_matrices,
)


def estimate_pooled_ols(
    df: pd.DataFrame,
    structure: PanelStructureSummary,
    dependent_var: str,
    regressors: Sequence[str],
    cluster_se: bool = True,
) -> Tuple[PanelEstimatorResult, np.ndarray, float]:
    """Stima Pooled OLS restituendo risultato tipizzato, residui e SSR per l'F-test."""
    y = df[dependent_var].values.astype(float)
    X = np.column_stack([np.ones(len(df)), df[list(regressors)].values.astype(float)])
    n_obs, k_full = X.shape
    df_resid = max(n_obs - k_full, 1)

    beta, xtx_inv, resid, _ = _solve_ols_matrices(X, y)
    ssr = float(np.sum(resid ** 2))
    sigma2 = ssr / df_resid

    if cluster_se and structure.n_entities >= 5:
        cov, dof = _arellano_cluster_cov(X, resid, df[structure.entity_col].values, xtx_inv, df_resid)
        se_type: Literal["classical", "arellano_cluster_entity"] = "arellano_cluster_entity"
    else:
        cov = sigma2 * xtx_inv
        dof = df_resid
        se_type = "classical"

    terms = ["intercept", *regressors]
    coefs = _build_coefficients(terms, beta, cov, dof)
    r2_ov = _safe_r2(y, X @ beta)
    adj_r2 = 1.0 - (1.0 - r2_ov) * (n_obs - 1.0) / df_resid if n_obs > k_full else r2_ov
    r2_w, r2_b, _ = _compute_three_r2(df, structure.entity_col, dependent_var, regressors, beta[1:], float(beta[0]))

    k_slopes = len(regressors)
    f_stat = ((r2_ov / max(k_slopes, 1)) / max((1.0 - r2_ov) / df_resid, 1e-15)) if k_slopes > 0 else 0.0
    f_pval = float(stats.f.sf(f_stat, max(k_slopes, 1), df_resid)) if k_slopes > 0 else 1.0

    res = PanelEstimatorResult(
        estimator="pooled_ols",
        se_type=se_type,
        n_obs=n_obs,
        n_entities=structure.n_entities,
        n_periods=structure.n_periods,
        df_resid=df_resid,
        r_squared_within=round(r2_w, 6),
        r_squared_between=round(r2_b, 6),
        r_squared_overall=round(r2_ov, 6),
        adj_r_squared=round(adj_r2, 6),
        sigma_epsilon=round(math.sqrt(max(sigma2, 0.0)), 6),
        coefficients=coefs,
        f_stat_overall=round(float(f_stat), 4),
        f_pvalue_overall=f_pval,
    )
    return res, resid, ssr


def estimate_between(
    df: pd.DataFrame,
    structure: PanelStructureSummary,
    dependent_var: str,
    regressors: Sequence[str],
) -> Optional[Tuple[PanelEstimatorResult, float]]:
    """Stima Between Estimator sulle medie temporali individuali (usato anche nel passo EGLS)."""
    means = df.groupby(structure.entity_col)[[dependent_var, *regressors]].mean().reset_index(drop=True)
    n_ent = len(means)
    k_full = 1 + len(regressors)
    if n_ent <= k_full + 1:
        return None

    y_b = means[dependent_var].values.astype(float)
    X_b = np.column_stack([np.ones(n_ent), means[list(regressors)].values.astype(float)])
    df_resid = n_ent - k_full
    beta, xtx_inv, resid_b, _ = _solve_ols_matrices(X_b, y_b)
    ssr_b = float(np.sum(resid_b ** 2))
    sigma2_b = ssr_b / df_resid
    cov = sigma2_b * xtx_inv

    coefs = _build_coefficients(["intercept", *regressors], beta, cov, df_resid)
    r2_b = _safe_r2(y_b, X_b @ beta)
    adj_r2 = 1.0 - (1.0 - r2_b) * (n_ent - 1.0) / df_resid
    r2_w, _, r2_ov = _compute_three_r2(df, structure.entity_col, dependent_var, regressors, beta[1:], float(beta[0]))

    k_slopes = len(regressors)
    f_stat = (r2_b / max(k_slopes, 1)) / max((1.0 - r2_b) / df_resid, 1e-15)
    f_pval = float(stats.f.sf(f_stat, max(k_slopes, 1), df_resid))

    res = PanelEstimatorResult(
        estimator="between",
        se_type="classical",
        n_obs=n_ent,
        n_entities=structure.n_entities,
        n_periods=structure.n_periods,
        df_resid=df_resid,
        r_squared_within=round(r2_w, 6),
        r_squared_between=round(r2_b, 6),
        r_squared_overall=round(r2_ov, 6),
        adj_r_squared=round(adj_r2, 6),
        sigma_epsilon=round(math.sqrt(max(sigma2_b, 0.0)), 6),
        coefficients=coefs,
        f_stat_overall=round(float(f_stat), 4),
        f_pvalue_overall=f_pval,
    )
    return res, sigma2_b


def estimate_within_fe(
    df: pd.DataFrame,
    structure: PanelStructureSummary,
    dependent_var: str,
    regressors: Sequence[str],
    effect: Literal["oneway", "twoway"] = "oneway",
    cluster_se: bool = True,
) -> Optional[Tuple[PanelEstimatorResult, np.ndarray, float, float, np.ndarray]]:
    """
    Stima Within Fixed Effects (One-Way o Two-Way).
    Nel caso Two-Way applica la proiezione di Frisch-Waugh-Lovell sulle dummy temporali centrate
    per garantire identità matematica sia su pannelli bilanciati sia su pannelli sbilanciati.
    Restituisce (risultato, residui_within, SSR, sigma2_eps, cov_classica_per_hausman).
    """
    tv_regs = [r for r in regressors if r in structure.time_varying_regressors]
    dropped = [r for r in regressors if r not in tv_regs]
    if not tv_regs:
        return None

    ent_col = structure.entity_col
    time_col = structure.time_col
    n_obs = len(df)

    y_tilde = (df[dependent_var] - df.groupby(ent_col)[dependent_var].transform("mean")).values.astype(float)
    X_tilde = np.column_stack([
        (df[c] - df.groupby(ent_col)[c].transform("mean")).values.astype(float)
        for c in tv_regs
    ])

    extra_df = 0
    if effect == "twoway":
        if structure.n_periods < 2:
            return None
        # Proiezione FWL esatta sulle (T - 1) dummy temporali già centrate per entità
        t_dummies = pd.get_dummies(df[time_col], drop_first=True, dtype=float)
        if t_dummies.shape[1] == 0:
            return None
        D_tilde = (t_dummies - t_dummies.groupby(df[ent_col]).transform("mean")).values.astype(float)
        dtd_inv = np.linalg.pinv(D_tilde.T @ D_tilde)
        proj = D_tilde @ dtd_inv
        y_w = y_tilde - proj @ (D_tilde.T @ y_tilde)
        X_w = X_tilde - proj @ (D_tilde.T @ X_tilde)
        extra_df = D_tilde.shape[1]
    else:
        y_w = y_tilde
        X_w = X_tilde

    # Rimozione di eventuali regressori collineari dopo il double-demeaning two-way
    kept_idx = [j for j in range(X_w.shape[1]) if float(np.std(X_w[:, j])) > 1e-10]
    if not kept_idx:
        return None
    if len(kept_idx) < len(tv_regs):
        dropped.extend([tv_regs[j] for j in range(len(tv_regs)) if j not in kept_idx])
        tv_regs = [tv_regs[j] for j in kept_idx]
        X_w = X_w[:, kept_idx]

    df_resid = n_obs - structure.n_entities - extra_df - len(tv_regs)
    if df_resid < 2:
        return None

    beta, xtx_inv, resid, _ = _solve_ols_matrices(X_w, y_w)
    ssr = float(np.sum(resid ** 2))
    sigma2_eps = ssr / df_resid
    cov_classical = sigma2_eps * xtx_inv

    if cluster_se and structure.n_entities >= 5:
        cov_rep, dof_rep = _arellano_cluster_cov(X_w, resid, df[ent_col].values, xtx_inv, df_resid)
        se_type: Literal["classical", "arellano_cluster_entity"] = "arellano_cluster_entity"
    else:
        cov_rep, dof_rep = cov_classical, df_resid
        se_type = "classical"

    coefs = _build_coefficients(tv_regs, beta, cov_rep, dof_rep)
    r2_within_model = _safe_r2(y_w, X_w @ beta)
    adj_r2 = 1.0 - (1.0 - r2_within_model) * (n_obs - 1.0) / df_resid

    mean_y = float(df[dependent_var].mean())
    mean_xb = float((df[tv_regs].values.astype(float) @ beta).mean())
    r2_w, r2_b, r2_ov = _compute_three_r2(df, ent_col, dependent_var, tv_regs, beta, mean_y - mean_xb)

    k_tv = len(tv_regs)
    f_stat = (r2_within_model / k_tv) / max((1.0 - r2_within_model) / df_resid, 1e-15)
    f_pval = float(stats.f.sf(f_stat, k_tv, df_resid))

    res = PanelEstimatorResult(
        estimator="within_twoway" if effect == "twoway" else "within_oneway",
        se_type=se_type,
        n_obs=n_obs,
        n_entities=structure.n_entities,
        n_periods=structure.n_periods,
        df_resid=df_resid,
        r_squared_within=round(r2_within_model if effect == "oneway" else r2_w, 6),
        r_squared_between=round(r2_b, 6),
        r_squared_overall=round(r2_ov, 6),
        adj_r_squared=round(adj_r2, 6),
        sigma_epsilon=round(math.sqrt(max(sigma2_eps, 0.0)), 6),
        theta_mean=1.0,
        theta_min=1.0,
        theta_max=1.0,
        dropped_time_invariant=dropped,
        coefficients=coefs,
        f_stat_overall=round(float(f_stat), 4),
        f_pvalue_overall=f_pval,
    )
    return res, resid, ssr, sigma2_eps, cov_classical


def estimate_random_effects(
    df: pd.DataFrame,
    structure: PanelStructureSummary,
    dependent_var: str,
    regressors: Sequence[str],
    sigma2_eps: float,
    sigma2_between: Optional[float],
    effect: Literal["oneway", "twoway"] = "oneway",
    cluster_se: bool = True,
) -> Optional[Tuple[PanelEstimatorResult, np.ndarray]]:
    """
    Stima Random Effects EGLS (Swamy-Arora 1972 per One-Way, Fuller-Battese 1974 per Two-Way).
    Restituisce (risultato, covarianza_classica_per_hausman).
    """
    if sigma2_between is None or sigma2_eps <= 0:
        return None

    ent_col = structure.entity_col
    time_col = structure.time_col
    n_obs = len(df)
    t_i = df.groupby(ent_col)[time_col].transform("count").values.astype(float)

    # In pannelli sbilanciati, Swamy-Arora usa la media armonica delle lunghezze individuali T_i
    inv_t_mean = float(np.mean(1.0 / df.groupby(ent_col)[time_col].count().values.astype(float)))
    sigma2_alpha = max(0.0, float(sigma2_between - inv_t_mean * sigma2_eps))

    y = df[dependent_var].values.astype(float)
    X_raw = df[list(regressors)].values.astype(float)
    y_bar_i = df.groupby(ent_col)[dependent_var].transform("mean").values.astype(float)
    X_bar_i = np.column_stack([
        df.groupby(ent_col)[c].transform("mean").values.astype(float) for c in regressors
    ])

    sigma2_lambda: Optional[float] = None
    if effect == "twoway" and structure.is_balanced and structure.n_periods >= 2:
        # Stima della componente temporale via varianza dei residui medi per periodo
        t_means = df.groupby(time_col)[[dependent_var, *regressors]].mean().reset_index(drop=True)
        if len(t_means) > len(regressors) + 2:
            yt_b = t_means[dependent_var].values.astype(float)
            Xt_b = np.column_stack([np.ones(len(t_means)), t_means[list(regressors)].values.astype(float)])
            _, _, res_t, _ = _solve_ols_matrices(Xt_b, yt_b)
            sigma2_bt = float(np.sum(res_t ** 2)) / max(len(t_means) - len(regressors) - 1, 1)
            sigma2_lambda = max(0.0, sigma2_bt - sigma2_eps / float(structure.n_entities))
        else:
            sigma2_lambda = 0.0

        N_e = float(structure.n_entities)
        T_p = float(structure.n_periods)
        theta_1 = 1.0 - math.sqrt(sigma2_eps / (sigma2_eps + T_p * sigma2_alpha))
        theta_2 = 1.0 - math.sqrt(sigma2_eps / (sigma2_eps + N_e * sigma2_lambda))
        denom_3 = sigma2_eps + T_p * sigma2_alpha + N_e * sigma2_lambda
        theta_3 = theta_1 + theta_2 - 1.0 + math.sqrt(sigma2_eps / denom_3)

        y_bar_t = df.groupby(time_col)[dependent_var].transform("mean").values.astype(float)
        X_bar_t = np.column_stack([
            df.groupby(time_col)[c].transform("mean").values.astype(float) for c in regressors
        ])
        y_bar_all = float(np.mean(y))
        X_bar_all = np.mean(X_raw, axis=0)

        y_star = y - theta_1 * y_bar_i - theta_2 * y_bar_t + theta_3 * y_bar_all
        X_star = X_raw - theta_1 * X_bar_i - theta_2 * X_bar_t + theta_3 * X_bar_all
        c_star = np.full((n_obs, 1), 1.0 - theta_1 - theta_2 + theta_3)
        theta_vec = np.full(n_obs, theta_1)
    else:
        # One-way Swamy-Arora (esatto anche su pannelli sbilanciati tramite theta_i = 1 - sqrt(Psi_i))
        theta_vec = 1.0 - np.sqrt(sigma2_eps / (sigma2_eps + t_i * sigma2_alpha))
        y_star = y - theta_vec * y_bar_i
        X_star = X_raw - theta_vec[:, None] * X_bar_i
        c_star = (1.0 - theta_vec)[:, None]

        # Se richiesto Two-Way su pannello sbilanciato, aggiunge dummy temporali nella specifica RE
        if effect == "twoway" and structure.n_periods >= 2:
            t_dummies = pd.get_dummies(df[time_col], drop_first=True, dtype=float)
            td_mean_i = t_dummies.groupby(df[ent_col]).transform("mean").values.astype(float)
            td_star = t_dummies.values.astype(float) - theta_vec[:, None] * td_mean_i
            X_star = np.hstack([X_star, td_star])

    X_design = np.hstack([c_star, X_star])
    df_resid = n_obs - X_design.shape[1]
    if df_resid < 2:
        return None

    beta, xtx_inv, resid_star, _ = _solve_ols_matrices(X_design, y_star)
    sigma2_gls = float(np.sum(resid_star ** 2)) / df_resid
    # Per il test di Hausman (1978), scalare V_RE con sigma2_eps consistente da FE (sigmamore / plm::phtest)
    # garantisce che V_FE - V_RE resti definita positiva anche sotto forte endogeneità.
    cov_hausman = sigma2_eps * xtx_inv[: 1 + len(regressors), : 1 + len(regressors)]

    if cluster_se and structure.n_entities >= 5:
        cov_rep, dof_rep = _arellano_cluster_cov(X_design, resid_star, df[ent_col].values, xtx_inv, df_resid)
        se_type: Literal["classical", "arellano_cluster_entity"] = "arellano_cluster_entity"
    else:
        cov_rep, dof_rep = sigma2_gls * xtx_inv, df_resid
        se_type = "classical"

    n_main = 1 + len(regressors)
    terms = ["intercept", *regressors]
    coefs = _build_coefficients(terms, beta[:n_main], cov_rep[:n_main, :n_main], dof_rep)

    r2_gls = _safe_r2(y_star, X_design @ beta)
    adj_r2 = 1.0 - (1.0 - r2_gls) * (n_obs - 1.0) / df_resid
    r2_w, r2_b, r2_ov = _compute_three_r2(
        df, ent_col, dependent_var, regressors, beta[1:n_main], float(beta[0])
    )

    k_slopes = X_design.shape[1] - 1
    f_stat = (r2_gls / max(k_slopes, 1)) / max((1.0 - r2_gls) / df_resid, 1e-15)
    f_pval = float(stats.f.sf(f_stat, max(k_slopes, 1), df_resid))
    rho_intra = sigma2_alpha / (sigma2_alpha + sigma2_eps) if (sigma2_alpha + sigma2_eps) > 0 else 0.0

    res = PanelEstimatorResult(
        estimator="random_effects_twoway" if effect == "twoway" else "random_effects_oneway",
        se_type=se_type,
        n_obs=n_obs,
        n_entities=structure.n_entities,
        n_periods=structure.n_periods,
        df_resid=df_resid,
        r_squared_within=round(r2_w, 6),
        r_squared_between=round(r2_b, 6),
        r_squared_overall=round(r2_ov, 6),
        adj_r_squared=round(adj_r2, 6),
        sigma_alpha=round(math.sqrt(sigma2_alpha), 6),
        sigma_lambda=round(math.sqrt(sigma2_lambda), 6) if sigma2_lambda is not None else None,
        sigma_epsilon=round(math.sqrt(sigma2_eps), 6),
        rho_intra=round(float(rho_intra), 6),
        theta_mean=round(float(np.mean(theta_vec)), 6),
        theta_min=round(float(np.min(theta_vec)), 6),
        theta_max=round(float(np.max(theta_vec)), 6),
        coefficients=coefs,
        f_stat_overall=round(float(f_stat), 4),
        f_pvalue_overall=f_pval,
    )
    return res, cov_hausman


