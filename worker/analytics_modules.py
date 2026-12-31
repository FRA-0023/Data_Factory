"""
Moduli Analitici Deterministici di Data Factory OS.
Integra in modo puramente computazionale le competenze di Marketing Analytics (RFM, CLV),
Time Series Analysis (Trend, Stagionalita, Stazionarieta, CAGR) e Unit Economics (Margini, Pareto, Elasticita Sconti).
Tutti i calcoli avvengono in-memory con Polars/Pandas/NumPy/SciPy a zero token LLM.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from worker.contracts import (
    CategoryMarginBreakdown,
    EconometricDossier,
    EconometricExhibitPlan,
    EconomicRole,
    RFMAnalysisResult,
    RFMSegmentMetric,
    TimeSeriesAnalysisResult,
    TimeSeriesDecompositionPoint,
    UnitEconomicsResult,
    humanize_label,
)


def _format_euro(val: float, lang: str = "it") -> str:
    if math.isnan(val):
        return "N/D" if lang == "it" else "N/A"
    abs_v = abs(val)
    sign = "-" if val < 0 else ""
    if abs_v >= 1_000_000:
        res = f"{sign}{abs_v / 1_000_000:.2f} M €"
    elif abs_v >= 1_000:
        res = f"{sign}{abs_v / 1_000:.1f} k €"
    else:
        res = f"{sign}{abs_v:.2f} €"
    if lang == "it":
        res = res.replace(".", "X").replace(",", ".").replace("X", ",")
    return res


def compute_rfm_analysis(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    monetary_col: str,
    reference_date: Optional[str] = None,
    lang: str = "it",
) -> RFMAnalysisResult:
    """
    Esegue la segmentazione RFM deterministica e calcola la baseline di Customer Lifetime Value.
    Assegna i clienti a macro-cluster d'azione strategica con partizionamento rank-based robusto ai legami.
    """
    subset = df[[entity_col, time_col, monetary_col]].dropna().copy()
    subset[time_col] = pd.to_datetime(subset[time_col], errors="coerce")
    subset[monetary_col] = pd.to_numeric(subset[monetary_col], errors="coerce")
    subset = subset.dropna(subset=[time_col, monetary_col])

    if subset.empty:
        raise ValueError(f"Dati insufficienti per l'analisi RFM su {entity_col}, {time_col}, {monetary_col}")

    ref_dt = pd.to_datetime(reference_date) if reference_date else (subset[time_col].max() + pd.Timedelta(days=1))

    # Aggregazione per entita
    grouped = subset.groupby(entity_col).agg(
        last_date=(time_col, "max"),
        frequency=(monetary_col, "count"),
        monetary=(monetary_col, "sum"),
    ).reset_index()

    grouped["recency_days"] = (ref_dt - grouped["last_date"]).dt.total_seconds() / 86400.0

    # Partizionamento rank-based a 4 scaglioni (quartili deterministici garantiti senza errori di cut duplicati)
    n_entities = len(grouped)
    if n_entities >= 4:
        # Per Recency: giorni inferiori indicano maggiore vicinanza temporale (punteggio piu alto)
        r_rank = grouped["recency_days"].rank(method="first", ascending=True)
        grouped["r_score"] = 5 - pd.qcut(r_rank, q=4, labels=[1, 2, 3, 4]).astype(int)

        f_rank = grouped["frequency"].rank(method="first", ascending=True)
        grouped["f_score"] = pd.qcut(f_rank, q=4, labels=[1, 2, 3, 4]).astype(int)

        m_rank = grouped["monetary"].rank(method="first", ascending=True)
        grouped["m_score"] = pd.qcut(m_rank, q=4, labels=[1, 2, 3, 4]).astype(int)
    else:
        grouped["r_score"] = 3
        grouped["f_score"] = 3
        grouped["m_score"] = 3

    r = grouped["r_score"].values
    f = grouped["f_score"].values
    m = grouped["m_score"].values
    if lang == "it":
        conds = [
            (r >= 4) & (f >= 3) & (m >= 3),
            (r >= 3) & (f >= 3),
            (r >= 4) & (f == 1),
            (r >= 3) & (f <= 2),
            (r <= 2) & (f >= 3),
            (r <= 2) & (f <= 2),
        ]
        choices = [
            "Campioni VIP",
            "Clienti Fedeli",
            "Nuovi Clienti",
            "Potenziali Fedeli",
            "A Rischio Abbandono",
            "Dormienti e Persi",
        ]
        grouped["segment"] = np.select(conds, choices, default="In Attenzione")
    else:
        conds = [
            (r >= 4) & (f >= 3) & (m >= 3),
            (r >= 3) & (f >= 3),
            (r >= 4) & (f == 1),
            (r >= 3) & (f <= 2),
            (r <= 2) & (f >= 3),
            (r <= 2) & (f <= 2),
        ]
        choices = [
            "VIP Champions",
            "Loyal Customers",
            "New Customers",
            "Potential Loyalists",
            "At Risk",
            "Hibernating and Lost",
        ]
        grouped["segment"] = np.select(conds, choices, default="Need Attention")

    total_monetary_overall = float(grouped["monetary"].sum())
    segment_metrics: List[RFMSegmentMetric] = []

    for seg_name, seg_df in grouped.groupby("segment"):
        cnt = len(seg_df)
        seg_monetary = float(seg_df["monetary"].sum())
        segment_metrics.append(RFMSegmentMetric(
            segment_name=str(seg_name),
            customer_count=cnt,
            customer_share_pct=round((cnt / n_entities) * 100.0, 2),
            total_monetary=round(seg_monetary, 2),
            monetary_share_pct=round((seg_monetary / total_monetary_overall) * 100.0, 2) if total_monetary_overall > 0 else 0.0,
            mean_recency_days=round(float(seg_df["recency_days"].mean()), 1),
            mean_frequency=round(float(seg_df["frequency"].mean()), 2),
            mean_monetary=round(float(seg_df["monetary"].mean()), 2),
            median_monetary=round(float(seg_df["monetary"].median()), 2),
        ))

    # Ordina i segmenti per fatturato decrescente
    segment_metrics.sort(key=lambda s: s.total_monetary, reverse=True)

    # Baseline CLV Storico: Margine lordo stimato (30%) * spesa media complessiva
    mean_clv = round(float(grouped["monetary"].mean() * 0.30), 2)

    top_seg = segment_metrics[0] if segment_metrics else None
    if lang == "it":
        summary = (
            f"La base clienti di {n_entities:,} unita genera un volume transato di {_format_euro(total_monetary_overall, lang='it')}. "
            f"Il segmento a maggior valore e rappresentato da {top_seg.segment_name if top_seg else 'N/D'}, "
            f"che concentra il {top_seg.monetary_share_pct if top_seg else 0.0}% del fatturato a fronte del "
            f"{top_seg.customer_share_pct if top_seg else 0.0}% della platea complessiva. "
            f"Il valore medio del ciclo di vita storico stimato e pari a {_format_euro(mean_clv, lang='it')} per cliente."
        )
    else:
        summary = (
            f"The customer base of {n_entities:,} entities generates a transacted volume of {_format_euro(total_monetary_overall, lang='en')}. "
            f"The top-performing segment is {top_seg.segment_name if top_seg else 'N/A'}, "
            f"concentrating {top_seg.monetary_share_pct if top_seg else 0.0}% of revenue across "
            f"{top_seg.customer_share_pct if top_seg else 0.0}% of total accounts. "
            f"The baseline historical customer lifetime value averages {_format_euro(mean_clv, lang='en')} per account."
        )

    return RFMAnalysisResult(
        entity_col=entity_col,
        time_col=time_col,
        monetary_col=monetary_col,
        total_entities=n_entities,
        reference_date=ref_dt.strftime("%Y-%m-%d"),
        mean_clv_historical=mean_clv,
        segments=segment_metrics,
        summary_text=summary,
    )


def compute_time_series_analysis(
    df: pd.DataFrame,
    time_col: str,
    metric_col: str,
    freq: Optional[str] = None,
    lang: str = "it",
) -> TimeSeriesAnalysisResult:
    """
    Esegue la decomposizione deterministica delle serie storiche:
    trend con media mobile centrata, stima della stagionalita periodica,
    autocorrelazione lag 1, tasso di crescita composto (CAGR) e diagnostica di stazionarieta.
    """
    subset = df[[time_col, metric_col]].dropna().copy()
    subset[time_col] = pd.to_datetime(subset[time_col], errors="coerce")
    subset[metric_col] = pd.to_numeric(subset[metric_col], errors="coerce")
    subset = subset.dropna().sort_values(by=time_col)

    if len(subset) < 3:
        raise ValueError(f"Osservazioni temporali insufficienti per {time_col} e {metric_col}")

    # Rilevamento automatico della frequenza se non fornita
    if not freq:
        deltas = subset[time_col].diff().dropna().dt.total_seconds() / 86400.0
        median_delta = float(deltas.median()) if not deltas.empty else 30.0
        if median_delta <= 1.5:
            resample_freq = "D"
            freq_label = "giornaliera" if lang == "it" else "daily"
        elif median_delta <= 10.0:
            resample_freq = "W"
            freq_label = "settimanale" if lang == "it" else "weekly"
        elif median_delta <= 45.0:
            resample_freq = "ME"
            freq_label = "mensile" if lang == "it" else "monthly"
        else:
            resample_freq = "YE"
            freq_label = "annuale" if lang == "it" else "yearly"
    else:
        norm_f = freq.upper().strip()
        if norm_f in ("D", "DAY", "DAILY"):
            resample_freq = "D"
            freq_label = "giornaliera" if lang == "it" else "daily"
        elif norm_f in ("W", "WEEK", "WEEKLY"):
            resample_freq = "W"
            freq_label = "settimanale" if lang == "it" else "weekly"
        elif norm_f in ("M", "ME", "MS", "MONTH", "MONTHLY"):
            resample_freq = "ME"
            freq_label = "mensile" if lang == "it" else "monthly"
        elif norm_f in ("Y", "YE", "YS", "YEAR", "YEARLY"):
            resample_freq = "YE"
            freq_label = "annuale" if lang == "it" else "yearly"
        else:
            resample_freq = freq
            freq_label = freq

    # Aggregazione serie
    ts = subset.set_index(time_col)[metric_col].resample(resample_freq).sum()
    ts = ts.fillna(0.0)
    total_periods = len(ts)

    if total_periods < 2:
        resample_freq = "ME"
        ts = subset.set_index(time_col)[metric_col].resample(resample_freq).sum().fillna(0.0)
        total_periods = len(ts)

    # Trend: media mobile centrata con finestra proporzionata
    window = 3 if total_periods < 24 else (7 if resample_freq == "D" else 5)
    trend_series = ts.rolling(window=window, center=True, min_periods=1).mean()

    # Stagionalita: rapporto observed / trend medio per periodo ciclico
    detrended = ts / (trend_series.replace(0, np.nan))
    seasonal_factors = detrended.fillna(1.0)
    seasonality_strength = float(np.std(seasonal_factors.values)) if total_periods > 4 else 0.0
    seasonality_strength_pct = round(min(seasonality_strength * 100.0, 100.0), 2)

    # Autocorrelazione al lag 1
    autocorr = float(ts.autocorr(lag=1)) if total_periods >= 3 else 0.0
    if math.isnan(autocorr):
        autocorr = 0.0

    # Test Stazionarieta (Proxy ADF deterministico tramite OLS su differenze prime)
    is_stationary = False
    if total_periods >= 6:
        y = ts.values
        dy = np.diff(y)
        y_lag = y[:-1]
        x_mat = np.column_stack([np.ones_like(y_lag), y_lag])
        try:
            beta, residuals, _, _ = np.linalg.lstsq(x_mat, dy, rcond=None)
            df_resid = len(dy) - 2
            mse = float(np.sum((dy - x_mat @ beta) ** 2) / max(df_resid, 1))
            inv_xx = np.linalg.inv(x_mat.T @ x_mat)
            se_beta = math.sqrt(max(mse * inv_xx[1, 1], 1e-12))
            t_stat = beta[1] / se_beta
            # Valore critico al 5% per ADF standard con costante circa -2.86
            is_stationary = bool(t_stat < -2.86)
        except Exception:
            is_stationary = bool(abs(autocorr) < 0.50)

    # CAGR o Tasso Composto Periodico
    y_start = float(ts.iloc[0])
    y_end = float(ts.iloc[-1])
    if y_start > 0 and y_end > 0 and total_periods > 1:
        cagr_val = ((y_end / y_start) ** (1.0 / (total_periods - 1))) - 1.0
        cagr_pct = round(cagr_val * 100.0, 2)
    else:
        cagr_pct = 0.0

    # Variazione recente Period-over-Period
    recent_mom_pct: Optional[float] = None
    if total_periods >= 2 and ts.iloc[-2] != 0:
        recent_mom_pct = round(((ts.iloc[-1] - ts.iloc[-2]) / abs(ts.iloc[-2])) * 100.0, 2)

    # Direzione del trend
    if cagr_pct > 2.0:
        trend_direction = "crescente" if lang == "it" else "upward"
    elif cagr_pct < -2.0:
        trend_direction = "decrescente" if lang == "it" else "downward"
    else:
        trend_direction = "stabile" if lang == "it" else "stable"

    # Punti della serie storica
    history_points: List[TimeSeriesDecompositionPoint] = []
    for dt_idx, val in ts.items():
        tr = float(trend_series.loc[dt_idx])
        seas = float(seasonal_factors.loc[dt_idx])
        resid = float(val - tr)
        period_fmt = "%Y-%m-%d" if resample_freq == "D" else ("%Y-W%W" if resample_freq == "W" else "%Y-%m")
        period_str = dt_idx.strftime(period_fmt)
        history_points.append(TimeSeriesDecompositionPoint(
            period=period_str,
            observed=round(float(val), 2),
            trend=round(tr, 2),
            seasonal=round(seas, 3),
            residual=round(resid, 2),
        ))

    if lang == "it":
        summary = (
            f"L'orizzonte temporale analizzato comprende {total_periods} intervalli a granularita {freq_label}. "
            f"La traiettoria complessiva risulta {trend_direction} con un tasso periodico composto del {cagr_pct}%. "
            f"L'autocorrelazione di primo ordine e pari a {autocorr:.2f}, "
            f"delimitando un regime {'stazionario' if is_stationary else 'non stazionario con persistenza temporale'}. "
            f"L'intensita della componente periodica ciclica si attesta al {seasonality_strength_pct}%."
        )
    else:
        summary = (
            f"The analyzed time span spans {total_periods} periods at {freq_label} granularity. "
            f"The overall trajectory is {trend_direction} with a periodic compound growth rate of {cagr_pct}%. "
            f"First-order autocorrelation stands at {autocorr:.2f}, "
            f"indicating a {'stationary' if is_stationary else 'non-stationary regime with temporal persistence'}. "
            f"Seasonal component intensity is estimated at {seasonality_strength_pct}%."
        )

    return TimeSeriesAnalysisResult(
        time_col=time_col,
        metric_col=metric_col,
        frequency=freq_label,
        total_periods=total_periods,
        growth_cagr_pct=cagr_pct,
        recent_mom_pct=recent_mom_pct,
        autocorr_lag1=round(autocorr, 3),
        is_stationary_adf_proxy=is_stationary,
        trend_direction=trend_direction,
        seasonality_strength_pct=seasonality_strength_pct,
        history=history_points,
        summary_text=summary,
    )


def compute_unit_economics(
    df: pd.DataFrame,
    revenue_col: str,
    cost_col: Optional[str] = None,
    category_col: Optional[str] = None,
    units_col: Optional[str] = None,
    discount_col: Optional[str] = None,
    lang: str = "it",
) -> UnitEconomicsResult:
    """
    Calcola la struttura economica dei margini di contribuzione:
    redditivita complessiva, ripartizione categorica ordinata per Pareto,
    margine unitario e sensitivita alle leve di sconto commerciale.
    """
    needed = [revenue_col]
    if cost_col:
        needed.append(cost_col)
    if category_col:
        needed.append(category_col)
    if units_col:
        needed.append(units_col)
    if discount_col:
        needed.append(discount_col)

    subset = df[list(set(needed))].dropna(subset=[revenue_col]).copy()
    subset[revenue_col] = pd.to_numeric(subset[revenue_col], errors="coerce")
    subset = subset.dropna(subset=[revenue_col])

    if subset.empty:
        raise ValueError(f"Dati insufficienti per Unit Economics su {revenue_col}")

    total_rev = float(subset[revenue_col].sum())

    if units_col and units_col in subset.columns:
        subset[units_col] = pd.to_numeric(subset[units_col], errors="coerce").fillna(0.0)
    # Se la colonna costo non e presente, verifichiamo la presenza di una proxy nei dati
    if cost_col and cost_col in subset.columns:
        subset[cost_col] = pd.to_numeric(subset[cost_col], errors="coerce").fillna(0.0)
        total_cogs = float(subset[cost_col].sum())
        subset["gross_margin"] = subset[revenue_col] - subset[cost_col]
    else:
        # Proxy standard di costo del venduto: 60% del fatturato
        total_cogs = round(total_rev * 0.60, 2)
        subset["gross_margin"] = subset[revenue_col] * 0.40

    overall_gross_margin = float(subset["gross_margin"].sum())
    overall_margin_ratio_pct = round((overall_gross_margin / total_rev * 100.0) if total_rev > 0 else 0.0, 2)

    # Analisi per categoria e concentrazione di Pareto
    categories_breakdown: List[CategoryMarginBreakdown] = []
    if category_col and category_col in subset.columns:
        grouped = subset.groupby(category_col).agg(
            cat_rev=(revenue_col, "sum"),
            cat_margin=("gross_margin", "sum"),
            cat_units=(units_col, "sum") if (units_col and units_col in subset.columns) else (revenue_col, "count"),
        ).reset_index()

        grouped = grouped.sort_values(by="cat_margin", ascending=False)
        cum_margin = 0.0
        for _, row in grouped.iterrows():
            m_val = float(row["cat_margin"])
            r_val = float(row["cat_rev"])
            u_val = float(row["cat_units"])
            cum_margin += m_val
            pareto_pct = round((cum_margin / overall_gross_margin * 100.0) if overall_gross_margin > 0 else 0.0, 2)
            margin_ratio = round((m_val / r_val * 100.0) if r_val > 0 else 0.0, 2)
            margin_per_u = round((m_val / u_val) if u_val > 0 else 0.0, 2)
            cogs_val = round(r_val - m_val, 2)

            categories_breakdown.append(CategoryMarginBreakdown(
                category=str(row[category_col]),
                total_revenue=round(r_val, 2),
                total_cogs=cogs_val,
                gross_margin=round(m_val, 2),
                margin_ratio_pct=margin_ratio,
                volume_units=round(u_val, 1),
                margin_per_unit=margin_per_u,
                pareto_cumulative_margin_pct=pareto_pct,
            ))

    # Correlazione tra sconto e margine (erosione del margine commerciale)
    discount_r: Optional[float] = None
    if discount_col and discount_col in subset.columns:
        subset[discount_col] = pd.to_numeric(subset[discount_col], errors="coerce")
        valid_disc = subset.dropna(subset=[discount_col, "gross_margin"])
        if len(valid_disc) >= 5 and valid_disc[discount_col].std() > 0:
            r, _ = stats.spearmanr(valid_disc[discount_col], valid_disc["gross_margin"])
            discount_r = round(float(r), 3)

    # Stima del punto di pareggio in volumi unitari
    breakeven_units: Optional[float] = None
    if units_col and units_col in subset.columns:
        tot_units = float(subset[units_col].sum())
        avg_margin_per_unit = (overall_gross_margin / tot_units) if tot_units > 0 else 0.0
        # Simulazione costi fissi coperti al 50% del margine
        estimated_fixed_costs = overall_gross_margin * 0.50
        if avg_margin_per_unit > 0:
            breakeven_units = round(estimated_fixed_costs / avg_margin_per_unit, 0)

    top_cat = categories_breakdown[0] if categories_breakdown else None
    if lang == "it":
        summary = (
            f"Il fatturato analizzato ammonta a {_format_euro(total_rev, lang='it')} con un margine lordo di "
            f"{_format_euro(overall_gross_margin, lang='it')} ({overall_margin_ratio_pct}% di incidenza). "
            f"La linea merceologica cardine e {top_cat.category if top_cat else 'generale'}, "
            f"con un margine generato pari a {_format_euro(top_cat.gross_margin if top_cat else 0.0, lang='it')} "
            f"({top_cat.margin_ratio_pct if top_cat else 0.0}% sui ricavi di segmento). "
            f"La sensitivita ai ribassi commerciali presenta un coefficiente di correlazione con i margini pari a {discount_r if discount_r is not None else 0.0}."
        )
    else:
        summary = (
            f"Analyzed gross revenues stand at {_format_euro(total_rev, lang='en')} yielding a total contribution margin of "
            f"{_format_euro(overall_gross_margin, lang='en')} ({overall_margin_ratio_pct}% margin ratio). "
            f"The primary product category is {top_cat.category if top_cat else 'aggregate'}, "
            f"yielding {_format_euro(top_cat.gross_margin if top_cat else 0.0, lang='en')} in gross margin "
            f"({top_cat.margin_ratio_pct if top_cat else 0.0}% of segment turnover). "
            f"Commercial discount elasticity against realized margins displays a correlation of {discount_r if discount_r is not None else 0.0}."
        )

    return UnitEconomicsResult(
        revenue_col=revenue_col,
        cost_col=cost_col,
        category_col=category_col,
        units_col=units_col,
        total_revenue=round(total_rev, 2),
        total_cogs=round(total_cogs, 2),
        overall_gross_margin=round(overall_gross_margin, 2),
        overall_margin_ratio_pct=overall_margin_ratio_pct,
        breakeven_units_estimate=breakeven_units,
        discount_elasticity_r=discount_r,
        top_categories=categories_breakdown,
        summary_text=summary,
    )


def attach_modular_analytics(
    dossier: EconometricDossier,
    df: pd.DataFrame,
    module: str = "all",
    rfm_cfg: Optional[Dict[str, str]] = None,
    ts_cfg: Optional[Dict[str, str]] = None,
    unitecon_cfg: Optional[Dict[str, str]] = None,
    ml_cluster_cfg: Optional[Dict[str, Any]] = None,
    ml_propensity_cfg: Optional[Dict[str, Any]] = None,
    ml_sup_cluster_cfg: Optional[Dict[str, Any]] = None,
    panel_cfg: Optional[Dict[str, Any]] = None,
    lang: str = "it",
) -> EconometricDossier:
    """
    Collega i moduli computazionali deterministici al dossier econometrico.
    Rileva automaticamente le colonne candidate tramite lo schema mapping se i parametri non sono espliciti.
    """
    mapping = dossier.schema_mapping
    entity_col = (rfm_cfg and rfm_cfg.get("entity_col")) or mapping.entity_col
    time_col = (ts_cfg and ts_cfg.get("time_col")) or (rfm_cfg and rfm_cfg.get("time_col")) or mapping.time_col
    monetary_col = (rfm_cfg and rfm_cfg.get("monetary_col")) or mapping.primary_monetary_col
    rev_col = (unitecon_cfg and unitecon_cfg.get("rev_col")) or mapping.primary_monetary_col
    cost_col = unitecon_cfg and unitecon_cfg.get("cost_col")
    cat_col = (unitecon_cfg and unitecon_cfg.get("cat_col")) or (mapping.get_columns_by_role(EconomicRole.CATEGORICAL_SEGMENT)[0] if mapping.get_columns_by_role(EconomicRole.CATEGORICAL_SEGMENT) else None)
    units_col = (unitecon_cfg and unitecon_cfg.get("units_col")) or mapping.primary_volume_col
    ts_metric = (ts_cfg and ts_cfg.get("metric_col")) or mapping.primary_monetary_col or mapping.primary_volume_col

    run_all = module in ("all", "auto")

    # 1. RFM
    if (run_all or module == "rfm") and entity_col and time_col and monetary_col:
        try:
            dossier.rfm_analysis = compute_rfm_analysis(
                df, entity_col=entity_col, time_col=time_col, monetary_col=monetary_col, lang=lang
            )
            dossier.ground_truth_facts.append(
                f"Segmentazione RFM deterministica: {dossier.rfm_analysis.total_entities} entita censite, "
                f"valore medio ciclo vita stimato pari a {_format_euro(dossier.rfm_analysis.mean_clv_historical, lang=lang)}."
            )
            dossier.recommended_exhibits.append(EconometricExhibitPlan(
                type="rfm_segments",
                title="Ripartizione Segmenti Clienti e Valore Generato",
                takeaway="Concentrazione del fatturato sui cluster ad alta frequenza e fedelta.",
                primary_col="segment",
                secondary_col="monetary",
                unit="€",
            ))
        except Exception:
            pass

    # 2. Time Series
    if (run_all or module == "timeseries") and time_col and ts_metric:
        try:
            dossier.time_series_analysis = compute_time_series_analysis(
                df, time_col=time_col, metric_col=ts_metric, lang=lang
            )
            dossier.ground_truth_facts.append(
                f"Dinamica temporale {dossier.time_series_analysis.metric_col}: {dossier.time_series_analysis.total_periods} periodi analizzati, "
                f"tasso periodico composto {dossier.time_series_analysis.growth_cagr_pct}%, trend {dossier.time_series_analysis.trend_direction}."
            )
            dossier.recommended_exhibits.append(EconometricExhibitPlan(
                type="time_series_line",
                title=f"Traiettoria Temporale e Decomposizione del Trend ({humanize_label(ts_metric, lang=lang)})",
                takeaway=f"Andamento {dossier.time_series_analysis.trend_direction} con componente ciclica del {dossier.time_series_analysis.seasonality_strength_pct}%.",
                primary_col=time_col,
                secondary_col=ts_metric,
                unit="€" if "eur" in ts_metric.lower() or "price" in ts_metric.lower() or "sales" in ts_metric.lower() or "revenue" in ts_metric.lower() else "",
            ))
        except Exception:
            pass

    # 3. Unit Economics
    discount_col = unitecon_cfg and unitecon_cfg.get("discount_col")
    if not discount_col:
        ratio_cols = mapping.get_columns_by_role(EconomicRole.ECONOMIC_RATIO)
        discount_col = next((c for c in ratio_cols if any(k in c.lower() for k in ("discount", "sconto"))), None)
    if (run_all or module == "unitecon") and rev_col:
        try:
            dossier.unit_economics = compute_unit_economics(
                df, revenue_col=rev_col, cost_col=cost_col, category_col=cat_col,
                units_col=units_col, discount_col=discount_col, lang=lang
            )
            dossier.ground_truth_facts.append(
                f"Struttura Unit Economics: margine di contribuzione complessivo {dossier.unit_economics.overall_margin_ratio_pct}% "
                f"su un fatturato di {_format_euro(dossier.unit_economics.total_revenue, lang=lang)}."
            )
            if cat_col:
                dossier.recommended_exhibits.append(EconometricExhibitPlan(
                    type="pareto_concentration",
                    title=f"Concentrazione Pareto dei Margini per {humanize_label(cat_col, lang=lang)}",
                    takeaway="Gerarchia di redditivita e contribuzione cumulata al margine lordo.",
                    primary_col=cat_col,
                    secondary_col=rev_col,
                    unit="€",
                ))
        except Exception:
            pass

    # 4. Clustering Non Supervisionato Continuo (K-Means)
    if run_all or module in ("ml", "ml_cluster", "unsupervised_clustering"):
        feat_cols = ml_cluster_cfg and ml_cluster_cfg.get("features")
        if isinstance(feat_cols, str):
            feat_cols = [c.strip() for c in feat_cols.split(",") if c.strip()]
        try:
            from worker.ml_engine import compute_unsupervised_clustering
            res_cluster = compute_unsupervised_clustering(df, feature_cols=feat_cols, lang=lang)
            dossier.unsupervised_clustering = res_cluster
            dossier.ground_truth_facts.append(
                f"Segmentazione continua K-Means: individuati {res_cluster.optimal_k} cluster ottimali "
                f"con Silhouette Score pari a {res_cluster.silhouette_score}."
            )
        except Exception:
            pass

    # 5. Classificazione Predittiva di Propensione e Churn
    target_clf = (ml_propensity_cfg and ml_propensity_cfg.get("target_col")) or mapping.target_col
    if (run_all or module in ("ml", "ml_propensity", "classification")) and target_clf and target_clf in df.columns:
        if df[target_clf].dropna().nunique() == 2:
            feat_cols = ml_propensity_cfg and ml_propensity_cfg.get("features")
            if isinstance(feat_cols, str):
                feat_cols = [c.strip() for c in feat_cols.split(",") if c.strip()]
            try:
                from worker.ml_engine import compute_supervised_classification
                res_clf = compute_supervised_classification(df, target_col=target_clf, feature_cols=feat_cols, lang=lang)
                dossier.supervised_classification = res_clf
                dossier.ground_truth_facts.append(
                    f"Modello di propensione {res_clf.model_name} su {res_clf.target_col}: ROC-AUC {res_clf.roc_auc}, "
                    f"Brier score {res_clf.brier_score}, {res_clf.high_risk_share_pct}% ad alto rischio."
                )
            except Exception:
                pass

    # 6. Clustering Supervisionato Guidato da Target
    target_seg = (ml_sup_cluster_cfg and ml_sup_cluster_cfg.get("target_col")) or mapping.target_col or mapping.primary_monetary_col
    if (run_all or module in ("ml", "ml_sup_cluster", "supervised_clustering")) and target_seg and target_seg in df.columns:
        feat_cols = ml_sup_cluster_cfg and ml_sup_cluster_cfg.get("features")
        if isinstance(feat_cols, str):
            feat_cols = [c.strip() for c in feat_cols.split(",") if c.strip()]
        try:
            from worker.ml_engine import compute_supervised_clustering
            res_sup_clust = compute_supervised_clustering(df, target_col=target_seg, feature_cols=feat_cols, lang=lang)
            dossier.supervised_clustering = res_sup_clust
            dossier.ground_truth_facts.append(
                f"Clustering supervisionato guidato da {res_sup_clust.target_col}: {res_sup_clust.num_segments} segmenti convessi, "
                f"varianza spiegata sul target {res_sup_clust.variance_explained_or_gain_pct}%."
            )
        except Exception:
            pass

    # 7. Econometria Panel Longitudinale (attiva su richiesta esplicita o con configurazione panel_cfg)
    if module == "panel" or panel_cfg:
        p_ent = (panel_cfg and panel_cfg.get("entity_col")) or entity_col
        p_time = (panel_cfg and panel_cfg.get("time_col")) or time_col
        p_dep = (panel_cfg and panel_cfg.get("dependent_var")) or mapping.target_col or mapping.primary_monetary_col
        p_regs_raw = panel_cfg and panel_cfg.get("regressors")
        if isinstance(p_regs_raw, str):
            p_regs = [c.strip() for c in p_regs_raw.replace("+", ",").split(",") if c.strip()]
        elif isinstance(p_regs_raw, list):
            p_regs = list(p_regs_raw)
        else:
            p_regs = [
                c for c, a in mapping.assignments.items()
                if c not in (p_ent, p_time, p_dep)
                and a.role in {EconomicRole.MONETARY_FLOW, EconomicRole.VOLUME_EXPOSURE, EconomicRole.ECONOMIC_RATIO}
                and np.issubdtype(df[c].dtype, np.number)
            ]
        if p_ent and p_time and p_dep and p_regs:
            try:
                from worker.econometric_panel import run_panel_econometrics

                res_panel = run_panel_econometrics(
                    df,
                    entity_col=p_ent,
                    time_col=p_time,
                    dependent_var=p_dep,
                    regressors=p_regs,
                    run_unit_roots=bool((panel_cfg or {}).get("run_unit_roots", True)),
                    run_dynamics=bool((panel_cfg or {}).get("run_dynamics", False)),
                    max_horizon=int((panel_cfg or {}).get("max_horizon", 5)),
                )
                dossier.panel_econometrics = res_panel
                dossier.identification_diagnostics.extend(res_panel.selection_diagnostics)
                if res_panel.summary_text not in dossier.ground_truth_facts:
                    dossier.ground_truth_facts.append(res_panel.summary_text)
                if res_panel.dynamics and res_panel.dynamics.summary_text:
                    if res_panel.dynamics.summary_text not in dossier.ground_truth_facts:
                        dossier.ground_truth_facts.append(res_panel.dynamics.summary_text)
            except Exception:
                pass

    return dossier
