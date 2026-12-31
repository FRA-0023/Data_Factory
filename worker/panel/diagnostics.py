"""Test di specificazione panel: F-test, Hausman/Mundlak e dipendenza cross-section Pesaran CD."""

from __future__ import annotations

import math
from typing import List, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from worker.contracts.panel_econometrics import (
    CrossSectionalDependenceResult,
    HausmanTestResult,
    PanelEstimatorResult,
    PanelFTestResult,
    PanelStructureSummary,
)

from worker.panel.core import _arellano_cluster_cov, _solve_ols_matrices


def run_f_test_individual(
    structure: PanelStructureSummary,
    ssr_pols: float,
    ssr_fe: float,
    df_resid_fe: int,
) -> PanelFTestResult:
    """F-test per significatività congiunta degli effetti fissi individuali (FE vs Pooled OLS)."""
    k_ti = len(structure.time_invariant_regressors)
    df1 = max(1, structure.n_entities - 1 - k_ti)
    df2 = max(1, df_resid_fe)
    num = max(0.0, ssr_pols - ssr_fe) / df1
    den = max(ssr_fe / df2, 1e-15)
    f_stat = float(num / den)
    p_val = float(stats.f.sf(f_stat, df1, df2))
    reject = bool(p_val < 0.05)
    return PanelFTestResult(
        test_name="F-test individual effects (FE vs Pooled OLS)",
        f_stat=round(f_stat, 4),
        df1=df1,
        df2=df2,
        p_value=p_val,
        reject_h0_5pct=reject,
        rationale=(
            f"F({df1}, {df2}) = {f_stat:.3f}, p = {p_val:.4e}: "
            + (
                "rifiuta H0 (effetti individuali significativi, Pooled OLS scartato)."
                if reject
                else "non rifiuta H0 (nessuna eterogeneità individuale significativa rilevata)."
            )
        ),
    )


def run_f_test_time(
    structure: PanelStructureSummary,
    ssr_fe1: float,
    ssr_fe2: float,
    df_resid_fe2: int,
) -> PanelFTestResult:
    """F-test per significatività congiunta degli effetti fissi temporali (Two-Way FE vs One-Way FE)."""
    df1 = max(1, structure.n_periods - 1)
    df2 = max(1, df_resid_fe2)
    num = max(0.0, ssr_fe1 - ssr_fe2) / df1
    den = max(ssr_fe2 / df2, 1e-15)
    f_stat = float(num / den)
    p_val = float(stats.f.sf(f_stat, df1, df2))
    reject = bool(p_val < 0.05)
    return PanelFTestResult(
        test_name="F-test time effects (Two-Way FE vs One-Way FE)",
        f_stat=round(f_stat, 4),
        df1=df1,
        df2=df2,
        p_value=p_val,
        reject_h0_5pct=reject,
        rationale=(
            f"F({df1}, {df2}) = {f_stat:.3f}, p = {p_val:.4e}: "
            + (
                "rifiuta H0 (shock temporali comuni significativi, preferire Two-Way)."
                if reject
                else "non rifiuta H0 (effetti temporali trascurabili rispetto al solo effetto individuale)."
            )
        ),
    )


def run_hausman_and_mundlak(
    df: pd.DataFrame,
    structure: PanelStructureSummary,
    dependent_var: str,
    regressors: Sequence[str],
    fe_res: PanelEstimatorResult,
    cov_fe_classical: np.ndarray,
    re_res: PanelEstimatorResult,
    cov_re_classical: np.ndarray,
    compared_label: str = "within_oneway_vs_random_effects_oneway",
) -> Optional[HausmanTestResult]:
    """
    Test di Hausman (1978) sui regressori tempo-varianti comuni tra FE e RE, integrato dal test
    ausiliario cluster-robust di Mundlak (1978) / Wooldridge (2010) sempre definito positivo.
    """
    fe_map = {c.term: (idx, c.estimate) for idx, c in enumerate(fe_res.coefficients)}
    re_map = {c.term: (idx, c.estimate) for idx, c in enumerate(re_res.coefficients)}
    common_terms = [t for t in fe_map if t in re_map and t != "intercept"]
    if not common_terms:
        return None

    fe_idx = [fe_map[t][0] for t in common_terms]
    re_idx = [re_map[t][0] for t in common_terms]

    b_fe = np.array([fe_map[t][1] for t in common_terms], dtype=float)
    b_re = np.array([re_map[t][1] for t in common_terms], dtype=float)
    diff = b_fe - b_re

    V_fe = cov_fe_classical[np.ix_(fe_idx, fe_idx)]
    V_re = cov_re_classical[np.ix_(re_idx, re_idx)]
    V_diff = V_fe - V_re

    method: Literal["standard", "moore_penrose_pd_fallback"] = "standard"
    eigvals = np.linalg.eigvalsh(V_diff)
    if np.min(eigvals) <= 1e-12:
        method = "moore_penrose_pd_fallback"
        # Estrae il sottospazio strettamente positivo di V_FE - V_RE (fallback robusto a campioni finiti)
        vals, vecs = np.linalg.eigh(V_diff)
        pos = vals > 1e-10
        if np.any(pos):
            V_inv = (vecs[:, pos] / vals[pos]) @ vecs[:, pos].T
            chi2_stat = float(max(0.0, diff @ V_inv @ diff))
            dof_h = int(np.sum(pos))
        else:
            chi2_stat = 0.0
            dof_h = len(common_terms)
    else:
        chi2_stat = float(max(0.0, diff @ np.linalg.inv(V_diff) @ diff))
        dof_h = len(common_terms)

    p_val_h = float(stats.chi2.sf(chi2_stat, max(dof_h, 1)))
    reject_h = bool(p_val_h < 0.05)

    # Test ausiliario Mundlak (1978) / Wooldridge (2010): y_it = a + x_it'b + xbar_i'g + u_it con CR1
    mundlak_f: Optional[float] = None
    mundlak_p: Optional[float] = None
    mundlak_rej: Optional[bool] = None
    try:
        ent_col = structure.entity_col
        y_m = df[dependent_var].values.astype(float)
        X_base = df[list(regressors)].values.astype(float)
        X_means = np.column_stack([
            df.groupby(ent_col)[c].transform("mean").values.astype(float) for c in common_terms
        ])
        X_m = np.column_stack([np.ones(len(df)), X_base, X_means])
        df_m = len(df) - X_m.shape[1]
        if df_m > 2 and structure.n_entities >= 5:
            beta_m, xtx_m_inv, resid_m, _ = _solve_ols_matrices(X_m, y_m)
            cov_m, dof_m = _arellano_cluster_cov(X_m, resid_m, df[ent_col].values, xtx_m_inv, df_m)
            k_g = len(common_terms)
            g_hat = beta_m[-k_g:]
            V_g = cov_m[-k_g:, -k_g:]
            wald = float(max(0.0, g_hat @ np.linalg.pinv(V_g) @ g_hat))
            mundlak_f = wald / k_g
            mundlak_p = float(stats.f.sf(mundlak_f, k_g, dof_m))
            mundlak_rej = bool(mundlak_p < 0.05)
    except Exception:
        pass

    return HausmanTestResult(
        compared_estimators=compared_label,
        tested_regressors=common_terms,
        chi2_stat=round(chi2_stat, 4),
        df=dof_h,
        p_value=p_val_h,
        reject_h0_5pct=reject_h,
        matrix_inversion_method=method,
        mundlak_f_stat=round(mundlak_f, 4) if mundlak_f is not None else None,
        mundlak_p_value=mundlak_p,
        mundlak_reject_h0_5pct=mundlak_rej,
        rationale=(
            f"Hausman chi2({dof_h}) = {chi2_stat:.3f} (p = {p_val_h:.4e})"
            + (f", Mundlak CRE F = {mundlak_f:.3f} (p = {mundlak_p:.4e})" if mundlak_f is not None else "")
            + ": "
            + (
                "correlazione tra effetti individuali e regressori rilevata, Random Effects inconsistente (scegliere FE)."
                if (reject_h or mundlak_rej)
                else "esogeneità degli effetti individuali non rifiutata (RE consistente ed efficiente)."
            )
        ),
    )


def compute_pesaran_cd(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    value_col: str,
    label: Optional[str] = None,
) -> Optional[CrossSectionalDependenceResult]:
    """
    Test CD di Pesaran (2004, 2021) per dipendenza cross-section, compatibile con pannelli sbilanciati
    mediante conteggio delle osservazioni sovrapposte T_ij per ogni coppia (i, j).
    """
    if df.duplicated(subset=[time_col, entity_col]).any():
        work = df.groupby([time_col, entity_col], as_index=False)[value_col].mean()
        wide = work.pivot(index=time_col, columns=entity_col, values=value_col)
    else:
        wide = df.pivot(index=time_col, columns=entity_col, values=value_col)
    n_ent = wide.shape[1]
    if n_ent < 2:
        return None

    mat = wide.values.astype(float)
    cd_sum = 0.0
    rho_vals: List[float] = []
    n_pairs = 0

    for i in range(n_ent):
        col_i = mat[:, i]
        for j in range(i + 1, n_ent):
            col_j = mat[:, j]
            mask = np.isfinite(col_i) & np.isfinite(col_j)
            t_ij = int(np.sum(mask))
            if t_ij < 4:
                continue
            xi, xj = col_i[mask], col_j[mask]
            si, sj = float(np.std(xi)), float(np.std(xj))
            if si < 1e-12 or sj < 1e-12:
                continue
            rho_ij = float(np.corrcoef(xi, xj)[0, 1])
            if math.isfinite(rho_ij):
                cd_sum += math.sqrt(t_ij) * rho_ij
                rho_vals.append(rho_ij)
                n_pairs += 1

    if n_pairs == 0:
        return None

    cd_stat = math.sqrt(2.0 / n_pairs) * cd_sum
    p_val = float(2.0 * stats.norm.sf(abs(cd_stat)))
    avg_rho = float(np.mean(rho_vals))
    avg_abs_rho = float(np.mean(np.abs(rho_vals)))

    return CrossSectionalDependenceResult(
        variable_or_residual=label or value_col,
        pesaran_cd_stat=round(cd_stat, 4),
        p_value=p_val,
        avg_pair_corr=round(avg_rho, 4),
        avg_abs_pair_corr=round(avg_abs_rho, 4),
        n_pairs=n_pairs,
        csd_detected_5pct=bool(p_val < 0.05),
    )


