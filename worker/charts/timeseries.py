"""
Visualizzazioni di dinamiche temporali e serie storiche per Data Factory OS.
"""

from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from worker.contracts import humanize_label
from worker.charts.theme import (
    COLOR_NAVY_PRIMARY,
    COLOR_COBALT_MID,
    COLOR_SLATE_LIGHT,
    COLOR_ALERT_CRIMSON,
    COLOR_GRID,
    to_euro_num,
    format_metric_val,
)


class TimeSeriesChartsMixin:
    def plot_time_series_trend(
        self,
        df: pd.DataFrame,
        time_col: str,
        metric_col: str,
        entity_col: Optional[str] = None,
        top_n: int = 5,
        unit: str = "",
        title: Optional[str] = None,
        takeaway: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Line Graph per Serie Temporali & Dati Panel (McKinsey / FT Editorial Style):
        Traccia l'evoluzione temporale di una metrica continua, sia aggregata che disaggregata
        per entità primarie (es. Paesi, Società, Segmenti).
        Applica etichettatura diretta a fine linea (direct labeling, zero attrito cognitivo di legenda),
        differenziazione semantica e calcolo automatico della variazione cumulata / divergenza di traiettoria.
        """
        if time_col not in df.columns or metric_col not in df.columns:
            return {}

        cols_needed = [time_col, metric_col]
        if entity_col and entity_col in df.columns:
            cols_needed.append(entity_col)

        df_clean = df[cols_needed].copy()
        df_clean[metric_col] = pd.to_numeric(df_clean[metric_col], errors='coerce')
        df_clean = df_clean.dropna(subset=[time_col, metric_col])
        if df_clean.empty or df_clean[time_col].nunique() < 2:
            return {}

        is_year = False
        try:
            years_numeric = pd.to_numeric(df_clean[time_col], errors='coerce')
            if years_numeric.notna().all() and (years_numeric >= 1800).all() and (years_numeric <= 2100).all():
                df_clean["_time_parsed"] = years_numeric.astype(int)
                is_year = True
            else:
                df_clean["_time_parsed"] = pd.to_datetime(df_clean[time_col], errors='coerce')
        except Exception:
            df_clean["_time_parsed"] = df_clean[time_col]

        df_clean = df_clean.dropna(subset=["_time_parsed"]).sort_values("_time_parsed")
        if df_clean["_time_parsed"].nunique() < 2:
            return {}

        fig, ax = plt.subplots(figsize=(8.2, 3.4), dpi=200)
        ax.grid(color=COLOR_GRID, linestyle="--", linewidth=0.6, zorder=1)

        palette_lines = [
            COLOR_NAVY_PRIMARY,
            COLOR_ALERT_CRIMSON,
            COLOR_COBALT_MID,
            "#0D9488",
            COLOR_SLATE_LIGHT
        ]

        if entity_col and entity_col in df_clean.columns and df_clean[entity_col].nunique() > 1:
            top_entities = df_clean.groupby(entity_col)[metric_col].count().nlargest(top_n).index.tolist()
            df_plot = df_clean[df_clean[entity_col].isin(top_entities)]

            time_points = sorted(df_plot["_time_parsed"].unique())
            x_min, x_max = time_points[0], time_points[-1]

            if is_year:
                span_x = x_max - x_min
                ax.set_xlim(x_min, x_max + max(span_x * 0.22, 1.5))

            trajectories_end = []
            for idx, ent in enumerate(top_entities):
                sub = df_plot[df_plot[entity_col] == ent].sort_values("_time_parsed")
                if len(sub) < 2:
                    continue
                color = palette_lines[idx % len(palette_lines)]
                lw = 2.2 if idx == 0 else 1.6
                alpha = 1.0 if idx < 3 else 0.75

                ax.plot(
                    sub["_time_parsed"], sub[metric_col],
                    marker="o", markersize=3.5, linewidth=lw, color=color, alpha=alpha, zorder=3
                )

                last_row = sub.iloc[-1]
                last_x = last_row["_time_parsed"]
                last_y = last_row[metric_col]
                first_y = sub.iloc[0][metric_col]
                delta_pct = ((last_y - first_y) / abs(first_y) * 100) if first_y != 0 else 0
                trajectories_end.append((ent, first_y, last_y, delta_pct))

                ent_short = (str(ent)[:14] + "...") if len(str(ent)) > 14 else str(ent)
                ax.annotate(
                    f" {ent_short} ({format_metric_val(last_y, unit)})",
                    xy=(last_x, last_y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold" if idx == 0 else "normal",
                    color=color,
                    zorder=4
                )

            chart_title = title or f"Figura: Evoluzione storica e divergenza delle traiettorie per {entity_col.replace('_', ' ')}"
            ax.set_title(chart_title, pad=12)

            if trajectories_end:
                trajectories_end.sort(key=lambda x: x[2], reverse=True)
                top_lead = trajectories_end[0]
                sign_d = "+" if top_lead[3] >= 0 else ""
                default_takeaway = (
                    f"Nel periodo analizzato, <strong>{top_lead[0]}</strong> registra il livello terminale più elevato pari a "
                    f"<strong>{format_metric_val(top_lead[2], unit)}</strong> ({sign_d}{to_euro_num(top_lead[3], 1)}% rispetto al baseline). "
                    f"La dispersione tra le traiettorie evidenzia una marcata asimmetria nell'evoluzione strutturale."
                )
            else:
                default_takeaway = "La dinamica temporale evidenzia traiettorie disomogenee tra le entità censite."

        else:
            df_agg = df_clean.groupby("_time_parsed")[metric_col].agg(['mean', 'median']).reset_index()
            time_points = df_agg["_time_parsed"].tolist()
            x_min, x_max = time_points[0], time_points[-1]

            if is_year:
                span_x = x_max - x_min
                ax.set_xlim(x_min, x_max + max(span_x * 0.18, 1.0))

            y_vals = df_agg['median']
            ax.plot(
                df_agg["_time_parsed"], y_vals,
                marker="o", markersize=4.5, linewidth=2.4, color=COLOR_NAVY_PRIMARY, zorder=3, label="Mediana storica"
            )
            ax.fill_between(
                df_agg["_time_parsed"], y_vals, color=COLOR_NAVY_PRIMARY, alpha=0.08, zorder=2
            )

            first_x, first_y = df_agg.iloc[0]["_time_parsed"], y_vals.iloc[0]
            last_x, last_y = df_agg.iloc[-1]["_time_parsed"], y_vals.iloc[-1]
            delta_val = last_y - first_y
            delta_pct = (delta_val / abs(first_y) * 100) if first_y != 0 else 0
            sign_d = "+" if delta_pct >= 0 else ""

            ax.annotate(
                f"{format_metric_val(first_y, unit)}",
                xy=(first_x, first_y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8.0,
                fontweight="bold",
                color=COLOR_SLATE_LIGHT
            )
            ax.annotate(
                f" {format_metric_val(last_y, unit)} ({sign_d}{to_euro_num(delta_pct, 1)}%)",
                xy=(last_x, last_y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=COLOR_NAVY_PRIMARY
            )

            chart_title = title or f"Figura: Serie storica di {metric_col.replace('_', ' ')}"
            ax.set_title(chart_title, pad=12)

            default_takeaway = (
                f"L'orizzonte temporale evidenzia una variazione netta del <strong>{sign_d}{to_euro_num(delta_pct, 1)}%</strong>, "
                f"con il valore mediano che si attesta a <strong>{format_metric_val(last_y, unit)}</strong> al termine del periodo "
                f"(rispetto a {format_metric_val(first_y, unit)} all'inizio dell'osservazione)."
            )

        ax.set_xlabel(time_col.replace('_', ' ').capitalize())
        ax.set_ylabel(f"{metric_col.replace('_', ' ').capitalize()} ({unit})" if unit else metric_col.replace('_', ' ').capitalize())
        sns.despine(top=True, right=True)
        plt.tight_layout()

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }

    def plot_irf_comparison_2x2(
        self,
        df_or_irf: Any,
        time_col: Optional[str] = None,
        dependent_var: Optional[str] = None,
        regressors: Optional[List[str]] = None,
        shock_var: Optional[str] = None,
        horizon: int = 36,
        title: Optional[str] = None,
        takeaway: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Pannello comparativo 2x2 delle funzioni di risposta all'impulso (+1 SD shock):
        confronta traiettorie di crescita e di livello per shock transitori e permanenti
        tra modello ADL stazionario (differenziato) e ADL in livelli (UECM).
        """
        from worker.contracts.timeseries_econometrics import ARDLIRFComparisonResult

        irf_obj: Optional[ARDLIRFComparisonResult] = None
        if isinstance(df_or_irf, ARDLIRFComparisonResult):
            irf_obj = df_or_irf
        elif isinstance(df_or_irf, dict) and "horizons" in df_or_irf:
            irf_obj = ARDLIRFComparisonResult.model_validate(df_or_irf)
        elif isinstance(df_or_irf, pd.DataFrame) and time_col and dependent_var and regressors:
            from worker.econometric_timeseries import (
                compute_ardl_irf_comparison,
                diagnose_stationarity,
                prepare_time_series_frame,
            )

            all_vars = [dependent_var, *regressors]
            clean_df, _, _ = prepare_time_series_frame(df_or_irf, time_col=time_col, value_cols=all_vars)
            profiles = {c: diagnose_stationarity(clean_df[c].values, name=c) for c in all_vars}
            irf_obj = compute_ardl_irf_comparison(
                clean_df,
                dependent_var=dependent_var,
                regressors=regressors,
                stationarity_profiles=profiles,
                shock_var=shock_var,
                horizon=horizon,
            )

        if irf_obj is None or not irf_obj.horizons:
            return {}

        h = irf_obj.horizons
        panels = [
            ("Transitory Shock: Growth Response", irf_obj.stationary_growth_transitory, irf_obj.levels_growth_transitory, "Delta Response"),
            ("Transitory Shock: Level Response", irf_obj.stationary_level_transitory, irf_obj.levels_level_transitory, "Level Response"),
            ("Permanent Shock: Growth Response", irf_obj.stationary_growth_permanent, irf_obj.levels_growth_permanent, "Delta Response"),
            ("Permanent Shock: Level Response", irf_obj.stationary_level_permanent, irf_obj.levels_level_permanent, "Level Response"),
        ]

        fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.6), dpi=200)
        for idx, (ax, (subtitle, stat_vals, lvl_vals, ylabel)) in enumerate(zip(axes.flat, panels)):
            ax.grid(color=COLOR_GRID, linestyle="--", linewidth=0.6, zorder=1)
            ax.axhline(0.0, color=COLOR_SLATE_LIGHT, linestyle=":", linewidth=1.0, zorder=2)
            ax.plot(h, stat_vals, color=COLOR_NAVY_PRIMARY, linewidth=2.0, linestyle="-", label="Stationary ADL", zorder=3)
            ax.plot(h, lvl_vals, color=COLOR_ALERT_CRIMSON, linewidth=1.9, linestyle="--", label="Levels ADL (UECM)", zorder=4)
            ax.set_title(subtitle, fontsize=9.5, pad=6)
            ax.set_xlabel("Horizon (Periods)", fontsize=8.0)
            ax.set_ylabel(ylabel, fontsize=8.0)
            ax.tick_params(labelsize=7.5)
            if idx == 0:
                ax.legend(frameon=False, fontsize=7.8, loc="best")
            sns.despine(ax=ax, top=True, right=True)

        chart_title = title or f"Dynamic Impulse Response Comparison (+1 SD Shock in {irf_obj.shock_var})"
        fig.suptitle(chart_title, fontsize=11.0, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.94])

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or irf_obj.rationale,
        }

    def plot_panel_estimator_comparison(
        self,
        df_or_panel: Any,
        entity_col: Optional[str] = None,
        time_col: Optional[str] = None,
        dependent_var: Optional[str] = None,
        regressors: Optional[List[str]] = None,
        target_term: Optional[str] = None,
        title: Optional[str] = None,
        takeaway: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Forest plot comparativo delle stime panel (Pooled OLS, Between, Within FE, Random Effects, CCEP, CCEMG)
        con intervalli di confidenza al 95% per un regressore chiave.
        """
        from worker.contracts.panel_econometrics import PanelEconometricsResult

        panel_obj: Optional[PanelEconometricsResult] = None
        if isinstance(df_or_panel, PanelEconometricsResult):
            panel_obj = df_or_panel
        elif isinstance(df_or_panel, dict) and "structure" in df_or_panel:
            panel_obj = PanelEconometricsResult.model_validate(df_or_panel)
        elif isinstance(df_or_panel, pd.DataFrame) and entity_col and time_col and dependent_var and regressors:
            from worker.econometric_panel import run_panel_econometrics

            panel_obj = run_panel_econometrics(
                df_or_panel,
                entity_col=entity_col,
                time_col=time_col,
                dependent_var=dependent_var,
                regressors=regressors,
                run_unit_roots=False,
            )

        if panel_obj is None:
            return {}

        term = target_term or (
            panel_obj.structure.time_varying_regressors[0]
            if panel_obj.structure.time_varying_regressors
            else (panel_obj.regressors[0] if panel_obj.regressors else None)
        )
        if not term:
            return {}

        candidates = [
            ("Pooled OLS", panel_obj.pooled_ols),
            ("Between", panel_obj.between),
            ("Within FE (1-Way)", panel_obj.within_oneway),
            ("Within FE (2-Way)", panel_obj.within_twoway),
            ("Random Effects (1-Way)", panel_obj.random_effects_oneway),
            ("CCEP (Pesaran)", panel_obj.ccep),
            ("CCEMG (Pesaran)", panel_obj.ccemg),
        ]

        rows = []
        for label, est_obj in candidates:
            if est_obj is None:
                continue
            coef = next((c for c in est_obj.coefficients if c.term == term), None)
            if coef is not None:
                rows.append((label, coef.estimate, coef.ci95_low, coef.ci95_high, est_obj.estimator))

        if not rows:
            return {}

        fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=200)
        ax.grid(color=COLOR_GRID, linestyle="--", linewidth=0.6, axis="x", zorder=1)
        ax.axvline(0.0, color=COLOR_SLATE_LIGHT, linestyle=":", linewidth=1.1, zorder=2)

        y_pos = np.arange(len(rows))
        rec_lower = panel_obj.recommended_estimator.lower()

        for idx, (label, est, low, high, est_key) in enumerate(rows):
            is_rec = (
                ("fixed_effects_oneway" in rec_lower and est_key == "within_oneway")
                or ("fixed_effects_twoway" in rec_lower and est_key == "within_twoway")
                or ("random_effects_oneway" in rec_lower and est_key == "random_effects_oneway")
                or ("random_effects_twoway" in rec_lower and est_key == "random_effects_twoway")
                or (rec_lower == est_key)
            )
            color = COLOR_ALERT_CRIMSON if is_rec else COLOR_NAVY_PRIMARY
            ax.errorbar(
                est,
                idx,
                xerr=[[max(0.0, est - low)], [max(0.0, high - est)]],
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=2.0 if is_rec else 1.4,
                capsize=4,
                markersize=6.5 if is_rec else 5.2,
                zorder=4 if is_rec else 3,
            )
            ax.annotate(
                f" {est:.3f} [{low:.3f}, {high:.3f}]",
                xy=(high, idx),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.6,
                fontweight="bold" if is_rec else "normal",
                color=color,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
        ax.invert_yaxis()
        x_min, x_max = ax.get_xlim()
        ax.set_xlim(x_min, x_max + (x_max - x_min) * 0.35)
        ax.set_xlabel(f"Estimated Slope on {humanize_label(term)} (95% CI)")
        chart_title = title or f"Panel Estimator Sensitivity on {humanize_label(term)} ({panel_obj.recommended_estimator} Selected)"
        ax.set_title(chart_title, pad=10)
        sns.despine(top=True, right=True)
        plt.tight_layout()

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or panel_obj.summary_text,
        }
