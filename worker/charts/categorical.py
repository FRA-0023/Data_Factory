"""
Visualizzazioni categoriali, ranking e curve di concentrazione per Data Factory OS.
"""

from typing import Dict, Optional
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from worker.contracts import humanize_label
from worker.charts.theme import (
    COLOR_NAVY_PRIMARY,
    COLOR_NAVY_SECONDARY,
    COLOR_COBALT_MID,
    COLOR_SLATE_LIGHT,
    COLOR_ALERT_CRIMSON,
    COLOR_AMBER_ACCENT,
    COLOR_GRID,
    to_euro_num,
    format_metric_val,
)


class CategoricalChartsMixin:
    def plot_category_ranking(
        self,
        df: pd.DataFrame,
        cat_col: str,
        metric_col: str,
        top_n: int = 6,
        unit: str = "",
        title: Optional[str] = None,
        takeaway: Optional[str] = None,
        lang: str = "it",
    ) -> Dict[str, str]:
        """
        Pattern 2: Ripartizione Categoriale Verticale.
        Barre graduate in scala Navy con wrapping automatico dei nomi e quote formattate.
        """
        if cat_col not in df.columns or metric_col not in df.columns:
            return {}

        df_calc = df.copy()
        df_calc[metric_col] = pd.to_numeric(df_calc[metric_col], errors="coerce")
        grouped = df_calc.dropna(subset=[cat_col, metric_col]).groupby(cat_col)[metric_col].sum().sort_values(ascending=False).head(top_n).reset_index()
        if grouped.empty:
            return {}

        fig, ax = plt.subplots(figsize=(8.2, 3.2), dpi=200)
        ax.grid(axis="y", color=COLOR_GRID, zorder=1)

        palette = [COLOR_NAVY_PRIMARY, COLOR_NAVY_SECONDARY, COLOR_COBALT_MID, COLOR_SLATE_LIGHT, COLOR_SLATE_LIGHT, COLOR_SLATE_LIGHT][:len(grouped)]

        # Etichette X con text-wrapping intelligente
        x_labels = [textwrap.shorten(str(x), width=16, placeholder="...") for x in grouped[cat_col]]
        bars = ax.bar(x_labels, grouped[metric_col], color=palette, width=0.42, zorder=2)

        max_val = grouped[metric_col].max()
        ax.set_ylim(0, max_val * 1.18)

        for b in bars:
            h = b.get_height()
            formatted = format_metric_val(h, unit)
            ax.annotate(formatted, (b.get_x() + b.get_width() / 2., h), ha='center', va='bottom',
                        xytext=(0, 4), textcoords='offset points', fontweight='bold', color=COLOR_NAVY_PRIMARY, fontsize=8.0)

        # Rotazione a 30° se le etichette sono mediamente lunghe
        if any(len(lbl) > 7 for lbl in x_labels):
            ax.set_xticks(range(len(x_labels)))
            ax.set_xticklabels(x_labels, rotation=30, ha='right', fontsize=8.0)

        chart_title = title or f"Figura: Ripartizione per {cat_col.replace('_', ' ')} (Top {top_n})"
        ax.set_title(chart_title, pad=12)
        suffix = f" ({unit})" if unit else ""
        ax.set_ylabel(f"Totale {metric_col.replace('_', ' ')}{suffix}".strip(), color=COLOR_NAVY_PRIMARY, fontweight="bold")
        sns.despine(top=True, right=True)
        plt.tight_layout()

        tot_all = df_calc[metric_col].sum(min_count=1)
        top_share = (grouped[metric_col].sum() / tot_all) * 100 if pd.notna(tot_all) and tot_all > 0 else 0
        top_item = grouped.iloc[0][cat_col]

        default_takeaway = (
            f"I primi {len(grouped)} cluster ({cat_col}) accentrano il <strong>{to_euro_num(top_share, 1)}%</strong> dei volumi complessivi, "
            f"con il vertice guidato da <strong>{top_item}</strong>. "
            f"Questa configurazione conferma un'elevata polarizzazione di portafoglio su un perimetro ristretto di asset."
        )


        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }

    def plot_horizontal_ranking(
        self,
        df: pd.DataFrame,
        cat_col: str,
        metric_col: str,
        top_n: int = 8,
        unit: str = "",
        title: Optional[str] = None,
        takeaway: Optional[str] = None,
        lang: str = "it",
    ) -> Dict[str, str]:
        """
        Pattern 3: Istogramma Orizzontale (Ideale per nomi lunghi di aziende e operatori).
        Dispone le categorie sull'asse Y evitando qualsiasi sovrapposizione o rotazione sgraziata.
        """
        if cat_col not in df.columns or metric_col not in df.columns:
            return {}

        df_calc = df.copy()
        df_calc[metric_col] = pd.to_numeric(df_calc[metric_col], errors="coerce")
        grouped = df_calc.dropna(subset=[cat_col, metric_col]).groupby(cat_col)[metric_col].sum().sort_values(ascending=False).head(top_n).reset_index()
        if grouped.empty:
            return {}

        # Ordine inverso per avere il primo classificato in alto
        display_df = grouped.iloc[::-1].reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(8.2, max(3.0, top_n * 0.42)), dpi=200)
        ax.grid(axis="x", color=COLOR_GRID, zorder=1)

        # Gradiente Oxford Navy -> Cobalt
        palette = sns.light_palette(COLOR_NAVY_PRIMARY, n_colors=len(display_df) + 3, reverse=False)[3:]

        y_labels = [textwrap.shorten(str(x), width=30, placeholder="...") for x in display_df[cat_col]]
        bars = ax.barh(y_labels, display_df[metric_col], color=palette, height=0.55, zorder=2)

        max_val = display_df[metric_col].max()
        ax.set_xlim(0, max_val * 1.25)

        for b in bars:
            w = b.get_width()
            formatted = format_metric_val(w, unit)
            ax.annotate(formatted, (w, b.get_y() + b.get_height() / 2.), ha='left', va='center',
                        xytext=(6, 0), textcoords='offset points', fontweight='bold', color=COLOR_NAVY_PRIMARY, fontsize=8.0)

        chart_title = title or f"Figura: Principali operatori per {metric_col.replace('_', ' ')} (Top {top_n})"
        ax.set_title(chart_title, pad=12)
        suffix = f" ({unit})" if unit else ""
        ax.set_xlabel(f"Volume aggregato{suffix}".strip(), color=COLOR_NAVY_PRIMARY, fontweight="bold")
        sns.despine(top=True, right=True)
        plt.tight_layout()

        tot_all = df_calc[metric_col].sum(min_count=1)
        top_share = (grouped[metric_col].sum() / tot_all) * 100 if pd.notna(tot_all) and tot_all > 0 else 0
        top_item = grouped.iloc[0][cat_col]

        default_takeaway = (
            f"I primi {len(grouped)} operatori ({cat_col}) controllano il <strong>{to_euro_num(top_share, 1)}%</strong> del totale censito, "
            f"con <strong>{top_item}</strong> in posizione dominante. "
            f"La concentrazione evidenzia barriere competitive rilevanti e un'asimmetria di scala marcata."
        )


        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }

    def plot_pareto_concentration(
        self,
        df: pd.DataFrame,
        cat_col: str,
        metric_col: str,
        top_n: int = 8,
        unit: str = "",
        title: Optional[str] = None,
        takeaway: Optional[str] = None,
        lang: str = "it",
    ) -> Dict[str, str]:
        """
        Pattern 4: Concentrazione di Mercato / Curva di Pareto.
        Pannelli coordinati Small Multiples: quote individuali a sinistra, curva cumulata a destra,
        evitando le distorsioni e le sovrapposizioni tipiche dei doppi assi.
        """
        if cat_col not in df.columns or metric_col not in df.columns:
            return {}

        df_calc = df.copy()
        df_calc[metric_col] = pd.to_numeric(df_calc[metric_col], errors="coerce")
        grouped = df_calc.dropna(subset=[cat_col, metric_col]).groupby(cat_col)[metric_col].sum().sort_values(ascending=False).reset_index()
        if grouped.empty:
            return {}

        tot = grouped[metric_col].sum()
        if tot <= 0:
            return {}

        grouped["cum_pct"] = (grouped[metric_col].cumsum() / tot) * 100
        display_df = grouped.head(top_n)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.2), dpi=200, gridspec_kw={"width_ratios": [1.1, 1.0]})
        ax1.grid(axis="y", color=COLOR_GRID, zorder=1)
        ax2.grid(axis="y", color=COLOR_GRID, zorder=1)

        x_labels = [textwrap.shorten(str(x), width=16, placeholder="...") for x in display_df[cat_col]]
        x_pos = np.arange(len(x_labels))

        # Pannello 1: Volume o Quota per cluster
        bars1 = ax1.bar(x_pos, display_df[metric_col], color=COLOR_NAVY_PRIMARY, edgecolor="white", linewidth=1.2, width=0.42, zorder=3)
        suffix = f" ({unit})" if unit else ""
        ax1.set_ylabel(f"Quota per cluster{suffix}".strip(), color=COLOR_NAVY_PRIMARY, fontweight="bold")
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8.0)
        ax1.set_title("Contributo per Cluster", fontsize=9.0, fontweight="bold", color=COLOR_NAVY_PRIMARY)
        ax1.grid(axis="y", color=COLOR_GRID, linestyle="-", linewidth=0.7, zorder=1)
        max_b1 = display_df[metric_col].max()
        ax1.set_ylim(0, max_b1 * 1.18 if max_b1 > 0 else 1.0)
        for b in bars1:
            h = b.get_height()
            formatted_h = to_euro_num(h, decimals=1 if h < 10 else 0)
            ax1.annotate(f"{formatted_h}", (b.get_x() + b.get_width() / 2., h),
                         ha="center", va="bottom", xytext=(0, 2), textcoords="offset points",
                         fontweight="bold", color=COLOR_NAVY_PRIMARY, fontsize=7.5)

        # Pannello 2: Curva di concentrazione cumulativa (%)
        ax2.plot(x_pos, display_df["cum_pct"], color=COLOR_ALERT_CRIMSON, marker="o", markersize=5.5,
                 markerfacecolor=COLOR_ALERT_CRIMSON, markeredgecolor="white", markeredgewidth=1.2, linewidth=2.0, zorder=4)
        ax2.axhline(80, color=COLOR_AMBER_ACCENT, linestyle=":", alpha=0.9, linewidth=1.4)
        ax2.text(0, 82.0, "Soglia 80% (Pareto)", color=COLOR_AMBER_ACCENT, fontsize=7.5, fontweight="bold")
        ax2.set_ylabel("Quota cumulata (%)", color=COLOR_ALERT_CRIMSON, fontweight="bold")
        ax2.set_ylim(0, 108)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8.0)
        ax2.set_title("Progressione Cumulata", fontsize=9.0, fontweight="bold", color=COLOR_ALERT_CRIMSON)
        ax2.grid(axis="y", color=COLOR_GRID, linestyle="-", linewidth=0.7, zorder=1)
        for x, y in zip(x_pos, display_df["cum_pct"]):
            ax2.annotate(f"{y:.1f}%", (x, y), ha="center", va="bottom",
                         xytext=(0, 3), textcoords="offset points",
                         fontweight="bold", color=COLOR_ALERT_CRIMSON, fontsize=7.5)

        clean_cat = humanize_label(cat_col)
        chart_title = title or f"Figura: Analisi di concentrazione e curva di Pareto per {clean_cat}"
        fig.suptitle(chart_title, fontsize=10.5, fontweight="bold", color=COLOR_NAVY_PRIMARY, y=1.02)
        sns.despine(ax=ax1, top=True, right=True)
        sns.despine(ax=ax2, top=True, right=True)
        plt.tight_layout()

        top_share = display_df["cum_pct"].iloc[-1]
        default_takeaway = (
            f"I primi {len(display_df)} cluster ({clean_cat}) concentrano da soli il <strong>{top_share:.1f}%</strong> "
            f"del volume complessivo, delineando una struttura asimmetrica di mercato."
        )

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }

    def plot_volume_vs_risk(
        self,
        df: pd.DataFrame,
        cat_col: str,
        volume_col: str,
        risk_col: str,
        title: Optional[str] = None,
        takeaway: Optional[str] = None,
        lang: str = "it",
    ) -> Dict[str, str]:
        """
        Pattern 5: Bivariata Volumi vs Rischio.
        Pannelli coordinati Small Multiples: volumi aggregati a sinistra e tassi di rischio a destra,
        garantendo leggibilità immediata senza sovrapposizione di scale eterogenee.
        """
        if not all(col in df.columns for col in [cat_col, volume_col, risk_col]):
            return {}

        df_copy = df.copy()
        df_copy[volume_col] = pd.to_numeric(df_copy[volume_col], errors="coerce")
        df_copy[risk_col] = pd.to_numeric(df_copy[risk_col], errors="coerce")
        df_copy = df_copy.dropna(subset=[cat_col, volume_col, risk_col])
        if df_copy.empty:
            return {}

        seg_summary = df_copy.groupby(cat_col).agg(
            tot_val=(volume_col, "sum"),
            risk_rate=(risk_col, "mean")
        ).sort_values("tot_val", ascending=False).reset_index()
        if seg_summary.empty:
            return {}

        seg_summary = seg_summary.head(6)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.2), dpi=200, gridspec_kw={"width_ratios": [1.0, 1.0]})
        ax1.grid(axis="y", color=COLOR_GRID, zorder=1)
        ax2.grid(axis="y", color=COLOR_GRID, zorder=1)

        max_v_raw = seg_summary["tot_val"].max()
        if max_v_raw >= 1_000_000:
            divisor = 1_000_000.0
            v_suffix = "M"
            y1_label = "Aggregate Volume (M)" if lang == "en" else "Volume aggregato (M)"
        elif max_v_raw >= 1_000:
            divisor = 1_000.0
            v_suffix = "k"
            y1_label = "Aggregate Volume (k)" if lang == "en" else "Volume aggregato (k)"
        else:
            divisor = 1.0
            v_suffix = ""
            y1_label = "Aggregate Volume" if lang == "en" else "Volume aggregato"

        palette = [COLOR_NAVY_PRIMARY, COLOR_NAVY_SECONDARY, COLOR_COBALT_MID, COLOR_SLATE_LIGHT]
        colors = [palette[i % len(palette)] for i in range(len(seg_summary))]
        x_labels = [textwrap.shorten(str(x), width=16, placeholder="...") for x in seg_summary[cat_col]]
        x_pos = np.arange(len(x_labels))

        bars = ax1.bar(x_pos, seg_summary["tot_val"] / divisor, color=colors, edgecolor="white", linewidth=1.2, width=0.42, zorder=3)
        ax1.set_ylabel(y1_label, color=COLOR_NAVY_PRIMARY, fontweight="bold")
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8.0)
        ax1.set_title("Volume Exposure" if lang == "en" else "Esposizione Volumetrica", fontsize=9.0, fontweight="bold", color=COLOR_NAVY_PRIMARY)
        ax1.grid(axis="y", color=COLOR_GRID, linestyle="-", linewidth=0.7, zorder=1)

        max_v = seg_summary["tot_val"].max() / divisor
        ax1.set_ylim(0, max_v * 1.18 if max_v > 0 else 1.0)
        for b in bars:
            h = b.get_height()
            formatted_h = to_euro_num(h, decimals=1 if (divisor > 1 and h < 10) else 0)
            ax1.annotate(f"{formatted_h}{v_suffix}", (b.get_x() + b.get_width() / 2., h), ha="center", va="bottom",
                         xytext=(0, 3), textcoords="offset points", fontweight="bold", color=COLOR_NAVY_PRIMARY, fontsize=7.5)

        max_risk = seg_summary["risk_rate"].max()
        is_ratio = (max_risk <= 1.0)
        risk_multiplier = 100.0 if is_ratio else 1.0
        risk_values = seg_summary["risk_rate"] * risk_multiplier

        bars2 = ax2.bar(x_pos, risk_values, color=COLOR_ALERT_CRIMSON, edgecolor="white", linewidth=1.2, width=0.42, zorder=3)
        ax2.set_ylabel("Risk Rate (%)" if lang == "en" else "Tasso di rischio (%)", color=COLOR_ALERT_CRIMSON, fontweight="bold")
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8.0)
        ax2.set_title("Risk Incidence (%)" if lang == "en" else "Incidenza Rischio (%)", fontsize=9.0, fontweight="bold", color=COLOR_ALERT_CRIMSON)
        ax2.grid(axis="y", color=COLOR_GRID, linestyle="-", linewidth=0.7, zorder=1)
        peak_risk = risk_values.max() if not risk_values.empty else 0.0
        ax2.set_ylim(0, max(100.0, peak_risk * 1.20) if peak_risk <= 100.0 else peak_risk * 1.20)

        for b in bars2:
            h = b.get_height()
            ax2.annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2., h), ha="center", va="bottom",
                         xytext=(0, 3), textcoords="offset points", fontweight="bold", color=COLOR_ALERT_CRIMSON, fontsize=7.5)

        clean_cat = humanize_label(cat_col)
        chart_title = title or f"Figura: Volumi operativi e profilo di rischio per {clean_cat}"
        fig.suptitle(chart_title, fontsize=10.5, fontweight="bold", color=COLOR_NAVY_PRIMARY, y=1.02)
        sns.despine(ax=ax1, top=True, right=True)
        sns.despine(ax=ax2, top=True, right=True)
        plt.tight_layout()

        default_takeaway = (
            f"Il confronto evidenzia l'eterogeneità del profilo di rischio tra i diversi cluster di {clean_cat}, "
            "fornendo una base empirica per differenziare le politiche operative e allocative."
        )

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }
