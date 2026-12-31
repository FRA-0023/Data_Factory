"""
Stimatori econometrici avanzati in numpy/scipy puri: effect size, correzione FDR,
VIF matriciale, OLS con errori robusti, decomposizione intra-gruppo, DiD a coorte pulita e RDD locale.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from worker.contracts import (
    CohortDiDResult,
    LocalRDDResult,
    OLSRegressionResult,
    RegressionCoefficient,
    VIFEntry,
    WithinGroupDecomposition,
)


def gini_coefficient(values: np.ndarray) -> Optional[float]:
    """Indice di Gini per grandezze non negative; None se non definito."""
    # Formulazione vettorizzata O(n log n): l'ordinamento e la ponderazione lineare per rango evitano il calcolo a coppie O(n^2), consentendo la stima su campioni massivi a costo computazionale minimo.
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2 or np.any(v < 0) or v.sum() <= 0:
        return None
    v = np.sort(v)
    n = len(v)
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * v)) / (n * v.sum()) - (n + 1.0) / n)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta tramite statistica U: positivo se y tende a superare x."""
    # Trasformazione biunivoca della statistica U di Mann-Whitney in effect size non parametrico normalizzato su [-1, 1], invariante a trasformazioni monotone e code pesanti.
    n0, n1 = len(x), len(y)
    u = stats.mannwhitneyu(y, x, alternative="two-sided").statistic
    return float((2.0 * u) / (n0 * n1) - 1.0)


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    n0, n1 = len(x), len(y)
    v0, v1 = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled = math.sqrt(((n0 - 1) * v0 + (n1 - 1) * v1) / max(n0 + n1 - 2, 1))
    return float((np.mean(y) - np.mean(x)) / pooled) if pooled > 0 else 0.0


def effect_magnitude(delta: float) -> str:
    a = abs(delta)
    if a < 0.147:
        return "negligible"
    if a < 0.33:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def median_diff_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple:
    """Intervallo bootstrap percentile al 95% sulla differenza delle mediane (y meno x)."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = np.median(rng.choice(y, len(y))) - np.median(rng.choice(x, len(x)))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def benjamini_hochberg(p_values: List[float]) -> List[float]:
    """Q-value Benjamini-Hochberg nello stesso ordine dei p-value in ingresso."""
    # Procedura step-up monotona: calcola i p-value corretti (q-value) applicando l'accumulazione inversa del minimo per controllare il False Discovery Rate nei test multipli.
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(ranked, 1.0)
    return [float(v) for v in q]


def compute_vif_table(df: pd.DataFrame, cols: List[str]) -> List[VIFEntry]:
    """VIF_j = (R^-1)_jj dalla matrice di correlazione, con pseudo-inversa se quasi singolare."""
    valid_cols = [c for c in cols if c in df.columns]
    if len(valid_cols) < 2:
        return []
    data = df[valid_cols].replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < len(valid_cols) + 2:
        return []
    active_cols = [c for c in valid_cols if float(data[c].std(ddof=0)) > 1e-12]
    if len(active_cols) < 2:
        return []
    corr = np.corrcoef(data[active_cols].values, rowvar=False)
    if not np.all(np.isfinite(corr)):
        return []
    try:
        # Inversione della matrice di correlazione per estrarre la diagonale dei VIF; se il numero di condizionamento segnala collinearita estrema, ripieghiamo sulla pseudo-inversa di Moore-Penrose.
        if np.linalg.cond(corr) > 1e12:
            raise np.linalg.LinAlgError
        inv = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(corr)
    out = []
    for j, col in enumerate(active_cols):
        vif = float(max(inv[j, j], 1.0))
        status = "OK" if vif < 5 else ("MODERATA" if vif < 10 else "CRITICA")
        out.append(VIFEntry(feature=col, vif=round(vif, 3), tolerance=round(1.0 / vif, 4), status=status))
    out.sort(key=lambda e: e.vif, reverse=True)
    return out

def compute_ols_robust(
    df: pd.DataFrame,
    dependent_var: str,
    predictors: List[str],
    cluster_col: Optional[str] = None,
) -> Optional[OLSRegressionResult]:
    """OLS con errori standard HC3, oppure CR1 clusterizzati se i cluster sono almeno 5."""
    unique_predictors = list(dict.fromkeys(predictors))
    cols = list(dict.fromkeys([dependent_var] + unique_predictors + ([cluster_col] if cluster_col else [])))
    data = df[cols].copy()
    num_cols = list(dict.fromkeys([dependent_var] + unique_predictors))
    data[num_cols] = data[num_cols].replace([np.inf, -np.inf], np.nan)
    data = data.dropna()
    n, k = len(data), len(unique_predictors) + 1
    if n <= k + 1:
        return None
    y = data[dependent_var].values.astype(float)
    X = np.column_stack([np.ones(n), data[unique_predictors].values.astype(float)])

    # Verifica esplicita del rango e del numero di condizionamento per evitare che la pseudo-inversa mascheri una perdita di identificazione strutturale.
    rank = int(np.linalg.matrix_rank(X))
    cond_val = float(np.linalg.cond(X))
    rank_deficient = bool(rank < k or not math.isfinite(cond_val) or cond_val > 1e6)
    collinearity_warning: Optional[str] = None
    if rank_deficient:
        cond_txt = f"{cond_val:.2e}" if math.isfinite(cond_val) else "inf"
        collinearity_warning = (
            f"Matrice dei regressori a rango carente o mal condizionata (rank={rank}/{k}, cond={cond_txt}): "
            "i parametri stimati via pseudo-inversa di Moore-Penrose non sono univocamente identificati."
        )
        xtx_inv = np.linalg.pinv(X.T @ X)
    else:
        try:
            xtx_inv = np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError:
            rank_deficient = True
            collinearity_warning = "Inversione diretta di X'X fallita; stima eseguita tramite pseudo-inversa non identificata."
            xtx_inv = np.linalg.pinv(X.T @ X)

    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
    adj = 1.0 - (1.0 - r2) * (n - 1) / (n - k)

    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    max_h = float(np.max(h)) if len(h) > 0 else 0.0
    small_sample_leverage_warning: Optional[str] = None

    n_clusters = None
    se_type = "HC3"
    if cluster_col and data[cluster_col].nunique() >= 5:
        # Aggregazione per cluster in O(N) tramite factorize + bincount per evitare scansioni O(G*N)
        codes, uniques = pd.factorize(data[cluster_col], sort=False)
        n_clusters = int(len(uniques))
        scores = X * resid[:, None]
        cluster_scores = np.column_stack([np.bincount(codes, weights=scores[:, j], minlength=n_clusters) for j in range(k)])
        meat = cluster_scores.T @ cluster_scores
        corr = (n_clusters / (n_clusters - 1.0)) * ((n - 1.0) / (n - k))
        cov = corr * xtx_inv @ meat @ xtx_inv
        se_type = "CR1_clustered"
        dof = n_clusters - 1
    else:
        # Correzione eteroschedastica HC3 di MacKinnon-White: penalizza i residui al quadrato per (1 - h_ii)^2 in base alla leva dell'osservazione, offrendo prestazioni superiori a HC0/HC1 in campioni piccoli o moderati.
        w = resid ** 2 / np.clip(1.0 - h, 1e-8, None) ** 2
        cov = xtx_inv @ (X.T * w) @ X @ xtx_inv
        dof = n - k
        if n < 30 or max_h > 0.8:
            small_sample_leverage_warning = (
                f"Campione ridotto o leva elevata su HC3 (n={n}, dof={dof}, max_h={max_h:.3f}): "
                "possibile sottostima della copertura degli intervalli asintotici."
            )

    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    tcrit = stats.t.ppf(0.975, dof)
    terms = ["intercept"] + unique_predictors
    coefs = []
    for i, term in enumerate(terms):
        t_stat = float(beta[i] / se[i]) if se[i] > 0 else 0.0
        coefs.append(RegressionCoefficient(
            term=term,
            estimate=float(beta[i]),
            std_error=float(se[i]),
            t_stat=t_stat,
            p_value=float(2 * stats.t.sf(abs(t_stat), dof)),
            ci95_low=float(beta[i] - tcrit * se[i]),
            ci95_high=float(beta[i] + tcrit * se[i]),
        ))
    return OLSRegressionResult(
        dependent_var=dependent_var, se_type=se_type,
        cluster_col=cluster_col if n_clusters else None,
        n_obs=n, n_clusters=n_clusters,
        r_squared=float(r2), adj_r_squared=float(adj),
        rank_deficient=rank_deficient,
        condition_number=round(cond_val, 3) if math.isfinite(cond_val) else None,
        collinearity_warning=collinearity_warning,
        small_sample_leverage_warning=small_sample_leverage_warning,
        coefficients=coefs,
    )


def compute_within_group_decomposition(
    df: pd.DataFrame,
    metric_col: str,
    group_col: str,
    covariate_col: Optional[str] = None,
    time_col: Optional[str] = None,
) -> Optional[WithinGroupDecomposition]:
    """Quote di varianza tra/dentro gruppo e controllo del paradosso di Simpson sulla pendenza."""
    cols = [metric_col, group_col] + ([covariate_col] if covariate_col else [])
    data = df[cols].dropna()
    if data[group_col].nunique() < 2 or len(data) < 10:
        return None
    y = data[metric_col].astype(float)
    total_var = float(y.var(ddof=0))
    if total_var <= 0:
        return None
    gm = data.groupby(group_col)[metric_col].transform("mean")
    between = float(((gm - y.mean()) ** 2).mean())
    within = float(((y - gm) ** 2).mean())
    share_b = 100.0 * between / (between + within)

    overall_cv = float(y.std(ddof=1) / abs(y.mean())) if y.mean() != 0 else 0.0
    cvs = []
    for _, s in data.groupby(group_col)[metric_col]:
        if len(s) > 2 and s.mean() != 0:
            cvs.append(float(s.std(ddof=1) / abs(s.mean())))
    med_cv = float(np.median(cvs)) if cvs else 0.0

    uncond = within_slope = None
    simpson = False
    if covariate_col:
        x = data[covariate_col].astype(float)
        if x.var() > 0:
            # Scomposizione della varianza e verifica del paradosso di Simpson: de-meaning delle covariate per isolare la pendenza pura intra-gruppo ed evidenziare inversioni di segno rispetto alla regressione aggregata.
            uncond = float(np.polyfit(x, y, 1)[0])
            xd = x - data.groupby(group_col)[covariate_col].transform("mean")
            yd = y - gm
            if (xd ** 2).sum() > 0:
                within_slope = float((xd * yd).sum() / (xd ** 2).sum())
                simpson = bool(np.sign(uncond) != np.sign(within_slope) and abs(uncond) > 1e-12 and abs(within_slope) > 1e-12)
    return WithinGroupDecomposition(
        metric_col=metric_col, group_col=group_col, time_col=time_col,
        total_variance=total_var,
        between_group_share_pct=round(share_b, 2),
        within_group_share_pct=round(100.0 - share_b, 2),
        overall_cv=round(overall_cv, 4), median_within_cv=round(med_cv, 4),
        simpson_reversal_detected=simpson,
        unconditional_slope=uncond, within_demeaned_slope=within_slope,
        covariate_col=covariate_col,
    )


def compute_cohort_did(
    df: pd.DataFrame,
    outcome_col: str,
    unit_col: str,
    time_col: str,
    treatment_col: str,
) -> Optional[CohortDiDResult]:
    """
    Stimatore Difference-in-Differences a coorti scaglionate (Callaway & Sant'Anna 2021):
    stima ATT(g, t) confrontando ogni coorte g contro le unità mai trattate rispetto al periodo base g-1,
    aggrega l'ATT complessivo e il profilo event-study per tempo relativo e calcola errori standard
    robusti tramite funzione di influenza a livello di unità per tenere conto della correlazione seriale.
    """
    data = df[[outcome_col, unit_col, time_col, treatment_col]].dropna().copy()
    data[treatment_col] = data[treatment_col].astype(int)
    first_treat = data[data[treatment_col] == 1].groupby(unit_col)[time_col].min()
    treated_units_all = set(first_treat.index)
    all_units = set(data[unit_col].unique())
    controls = all_units - treated_units_all
    if not treated_units_all or len(controls) < 2 or len(treated_units_all) < 2:
        return None

    wide = data.pivot_table(index=unit_col, columns=time_col, values=outcome_col)
    times = sorted(wide.columns)
    time_to_idx = {t_val: idx for idx, t_val in enumerate(times)}
    cohorts = sorted(first_treat.unique())

    cohort_att_details: List[Dict[str, Any]] = []
    # Mappa ogni cella (g, t) alla tupla (att_gt, n_treated_gt, rel_event_time, influence_series)
    post_cells: List[Tuple[Any, Any, float, int, int, pd.Series]] = []
    event_cells: Dict[int, List[Tuple[float, int, pd.Series]]] = {}
    pre_p_values: List[float] = []

    valid_cohorts: set[Any] = set()
    for g in cohorts:
        g_units = set(first_treat[first_treat == g].index)
        pre_times = [t_val for t_val in times if t_val < g]
        post_times = [t_val for t_val in times if t_val >= g]
        if len(pre_times) < 1 or not post_times:
            continue
        base_t = pre_times[-1]
        if base_t not in wide.columns:
            continue
        valid_cohorts.add(g)
        g_idx = time_to_idx[g] if g in time_to_idx else time_to_idx[post_times[0]]

        # Valutazione pre-trend per ogni periodo antecedente al periodo base della coorte
        for p_idx in range(len(pre_times) - 1):
            t_prev, t_curr = pre_times[p_idx], pre_times[p_idx + 1]
            if t_prev not in wide.columns or t_curr not in wide.columns:
                continue
            pre_delta = (wide[t_curr] - wide[t_prev]).dropna()
            a = pre_delta[pre_delta.index.isin(g_units)].values
            b = pre_delta[pre_delta.index.isin(controls)].values
            if len(a) >= 2 and len(b) >= 2:
                pval = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
                if math.isfinite(pval):
                    pre_p_values.append(pval)

        # Event-study per periodi pre-trattamento rispetto alla base g-1 (es. e = t - g < -1)
        for t_pre in pre_times[:-1]:
            if t_pre not in wide.columns:
                continue
            delta_pre = (wide[t_pre] - wide[base_t]).dropna()
            s_t = delta_pre[delta_pre.index.isin(g_units)]
            s_c = delta_pre[delta_pre.index.isin(controls)]
            if len(s_t) >= 2 and len(s_c) >= 2:
                att_pre = float(s_t.mean() - s_c.mean())
                psi = pd.Series(0.0, index=wide.index)
                psi.loc[s_t.index] = ((s_t - s_t.mean()) / len(s_t)) * math.sqrt(len(s_t) / (len(s_t) - 1))
                psi.loc[s_c.index] = -((s_c - s_c.mean()) / len(s_c)) * math.sqrt(len(s_c) / (len(s_c) - 1))
                rel_e = time_to_idx[t_pre] - g_idx
                event_cells.setdefault(rel_e, []).append((att_pre, len(s_t), psi))

        # Celle post-trattamento (g, t >= g) rispetto alla base pre-trattamento g-1
        for post_t in post_times:
            if post_t not in wide.columns:
                continue
            delta = (wide[post_t] - wide[base_t]).dropna()
            s_t = delta[delta.index.isin(g_units)]
            s_c = delta[delta.index.isin(controls)]
            if len(s_t) < 2 or len(s_c) < 2:
                continue

            att_gt = float(s_t.mean() - s_c.mean())
            se_gt = float(math.sqrt(s_t.var(ddof=1) / len(s_t) + s_c.var(ddof=1) / len(s_c)))
            psi = pd.Series(0.0, index=wide.index)
            psi.loc[s_t.index] = ((s_t - s_t.mean()) / len(s_t)) * math.sqrt(len(s_t) / (len(s_t) - 1))
            psi.loc[s_c.index] = -((s_c - s_c.mean()) / len(s_c)) * math.sqrt(len(s_c) / (len(s_c) - 1))

            rel_e = time_to_idx[post_t] - g_idx
            post_cells.append((g, post_t, att_gt, len(s_t), rel_e, psi))
            event_cells.setdefault(rel_e, []).append((att_gt, len(s_t), psi))
            cohort_att_details.append({
                "cohort": int(g) if isinstance(g, (int, np.integer)) else str(g),
                "time": int(post_t) if isinstance(post_t, (int, np.integer)) else str(post_t),
                "event_time": int(rel_e),
                "att": round(att_gt, 6),
                "std_error": round(se_gt, 6),
                "n_treated": int(len(s_t)),
                "n_control": int(len(s_c)),
            })

    if not post_cells:
        return None

    total_weight = sum(cell[3] for cell in post_cells)
    att = float(sum((cell[3] / total_weight) * cell[2] for cell in post_cells))

    # Varianza tramite somma quadratica della funzione di influenza aggregata per unità per catturare l'autocorrelazione seriale intra-unità.
    agg_psi = pd.Series(0.0, index=wide.index)
    for _, _, _, n_tr, _, psi in post_cells:
        agg_psi = agg_psi + (n_tr / total_weight) * psi
    se = float(math.sqrt(max(0.0, float((agg_psi ** 2).sum()))))
    z = att / se if se > 0 else 0.0
    p = float(2 * stats.norm.sf(abs(z)))

    event_study: List[Dict[str, Any]] = []
    for rel_e in sorted(event_cells.keys()):
        cells_e = event_cells[rel_e]
        w_sum_e = sum(c[1] for c in cells_e)
        att_e = float(sum((c[1] / w_sum_e) * c[0] for c in cells_e))
        psi_e = pd.Series(0.0, index=wide.index)
        for _, n_tr_e, p_series in cells_e:
            psi_e = psi_e + (n_tr_e / w_sum_e) * p_series
        se_e = float(math.sqrt(max(0.0, float((psi_e ** 2).sum()))))
        event_study.append({
            "event_time": int(rel_e),
            "att": round(att_e, 6),
            "std_error": round(se_e, 6),
            "ci95_low": round(att_e - 1.96 * se_e, 6),
            "ci95_high": round(att_e + 1.96 * se_e, 6),
            "n_treated_obs": int(w_sum_e),
        })

    # Pre-trend aggregato: usa il minimo p-value corretto (Bonferroni sui confronti multipli) o puntuale se 1 confronto
    pre_p: Optional[float] = None
    plausible = True
    if pre_p_values:
        pre_p = float(min(1.0, min(pre_p_values) * len(pre_p_values)))
        plausible = bool(pre_p >= 0.05)

    treated_units_valid = len({u for c in valid_cohorts for u in first_treat[first_treat == c].index if u in wide.index})
    valid_controls_count = int(wide.index.isin(controls).sum())
    variant = "callaway_santanna_2x2" if (len(valid_cohorts) == 1 and len(post_cells) == 1) else "callaway_santanna_staggered"

    return CohortDiDResult(
        outcome_col=outcome_col,
        unit_col=unit_col,
        time_col=time_col,
        treatment_col=treatment_col,
        att_estimate=att,
        std_error=se,
        p_value=p,
        ci95_low=att - 1.96 * se,
        ci95_high=att + 1.96 * se,
        treated_units=treated_units_valid,
        clean_control_units=valid_controls_count,
        pre_trend_p_value=pre_p,
        parallel_trends_plausible=plausible,
        estimator_variant=variant,
        cohort_att_details=cohort_att_details,
        event_study=event_study,
    )


def compute_local_rdd(
    df: pd.DataFrame,
    outcome_col: str,
    running_col: str,
    cutoff: float,
    bandwidth: Optional[float] = None,
) -> Optional[LocalRDDResult]:
    """Salto locale lineare con kernel triangolare e rapporto di densita attorno al cutoff."""
    # Regressione locale lineare con kernel triangolare (biconvesso) per massimizzare l'efficienza asintotica al cutoff, integrata dal test di continuita della densita (ispirato a McCrary) per intercettare manipolazioni della running variable.
    data = df[[outcome_col, running_col]].dropna()
    x = data[running_col].values.astype(float) - cutoff
    y = data[outcome_col].values.astype(float)
    if bandwidth is None:
        bandwidth = float(1.5 * np.std(x) * len(x) ** (-0.2))
    if bandwidth <= 0:
        return None
    mask = np.abs(x) <= bandwidth
    xs, ys = x[mask], y[mask]
    n_left, n_right = int(np.sum(xs < 0)), int(np.sum(xs >= 0))
    if n_left < 5 or n_right < 5:
        return None
    w = 1.0 - np.abs(xs) / bandwidth
    d = (xs >= 0).astype(float)
    X = np.column_stack([np.ones(len(xs)), d, xs, d * xs])
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], ys * sw
    xtx_inv = np.linalg.pinv(Xw.T @ Xw)
    beta = xtx_inv @ Xw.T @ yw
    res = yw - Xw @ beta
    h = np.einsum("ij,jk,ik->i", Xw, xtx_inv, Xw)
    wts = res ** 2 / np.clip(1.0 - h, 1e-8, None) ** 2
    cov = xtx_inv @ (Xw.T * wts) @ Xw @ xtx_inv
    se = float(math.sqrt(max(cov[1, 1], 0.0)))
    dof = len(xs) - 4
    t_stat = beta[1] / se if se > 0 else 0.0
    p = float(2 * stats.t.sf(abs(t_stat), dof))
    tcrit = stats.t.ppf(0.975, dof)
    half = bandwidth / 2.0
    left_bin = int(np.sum((x >= -half) & (x < 0)))
    right_bin = int(np.sum((x >= 0) & (x < half)))
    ratio = float(right_bin / left_bin) if left_bin > 0 else float("inf")
    return LocalRDDResult(
        outcome_col=outcome_col, running_col=running_col, cutoff=float(cutoff),
        bandwidth=float(bandwidth), late_jump_estimate=float(beta[1]), std_error=se, p_value=p,
        ci95_low=float(beta[1] - tcrit * se), ci95_high=float(beta[1] + tcrit * se),
        n_left_bandwidth=n_left, n_right_bandwidth=n_right,
        density_ratio_around_cutoff=round(ratio, 3) if math.isfinite(ratio) else 999.0,
        manipulation_warning=bool(not (0.67 <= ratio <= 1.5)),
    )


def compute_linear_combination(
    beta: Sequence[float],
    cov: np.ndarray,
    weights: Sequence[float],
    dof: Optional[int] = None,
) -> Dict[str, float]:
    """
    Calcola stima puntuale, errore standard esatto e p-value per una combinazione lineare w' * beta.
    Usa la matrice di varianza-covarianza completa w' * Sigma * w per preservare le covarianze
    tra effetto base e termini di interazione, evitando l'errore di somma quadratica indipendente.
    """
    b = np.asarray(beta, dtype=float)
    w = np.asarray(weights, dtype=float)
    sigma = np.asarray(cov, dtype=float)
    if b.shape[0] != w.shape[0] or sigma.shape != (b.shape[0], b.shape[0]):
        raise ValueError("Dimensioni incoerenti tra vettore beta, pesi e matrice di covarianza.")

    est = float(w @ b)
    var = float(max(w @ sigma @ w, 0.0))
    se = math.sqrt(var)
    t_stat = est / se if se > 0 else 0.0
    if dof is not None and dof > 0:
        p_val = float(2.0 * stats.t.sf(abs(t_stat), dof))
        crit = float(stats.t.ppf(0.975, dof))
    else:
        p_val = float(2.0 * stats.norm.sf(abs(t_stat)))
        crit = 1.959963984540054

    return {
        "estimate": est,
        "std_error": se,
        "t_stat": t_stat,
        "p_value": p_val,
        "ci95_low": est - crit * se,
        "ci95_high": est + crit * se,
        "implied_markup_pct": (math.exp(est) - 1.0) * 100.0,
    }


def compute_entity_level_split(
    df: pd.DataFrame,
    entity_col: str,
    quantile: float = 0.5,
) -> Tuple[float, pd.Series]:
    """
    Calcola la soglia quantile sul conteggio di osservazioni per singola entita unica (non ponderata).
    Restituisce (soglia_entita, serie_booleana_sopra_soglia) evitando che entita ad altissima
    frequenza spostino la mediana quando il calcolo viene eseguito sulle righe transazionali.
    """
    if entity_col not in df.columns:
        raise ValueError(f"Colonna entita '{entity_col}' assente nel DataFrame.")
    counts = df[entity_col].dropna().value_counts()
    if counts.empty:
        raise ValueError(f"Nessun record valido per la colonna entita '{entity_col}'.")
    threshold = float(counts.quantile(quantile))
    entity_counts_per_row = df[entity_col].map(counts).fillna(0.0)
    above = (entity_counts_per_row > threshold).astype(int)
    return threshold, above
