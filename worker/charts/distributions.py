"""
Visualizzazioni di distribuzioni, asimmetria e soglie per Data Factory OS.
"""

from typing import Dict, Any, Optional
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from worker.charts.theme import (
    COLOR_NAVY_PRIMARY,
    COLOR_NAVY_SECONDARY,
    COLOR_COBALT_MID,
    COLOR_SLATE_LIGHT,
    COLOR_ALERT_CRIMSON,
    COLOR_GRID,
    format_metric_val,
)


class DistributionsChartsMixin:
    def plot_skewness_distribution(
        self,
        df: pd.DataFrame,
        metric_col: str,
        unit: str = "",
        title: Optional[str] = None,
        takeaway: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Pattern 1: Distribuzione univariata & Skewness.
        Mostra la forma della distribuzione, la mediana (in Navy) e la media (in Crimson)
        per isolare l'impatto distorsivo della coda destra.
        """
        if metric_col not in df.columns:
            return {}

        valid_m = pd.to_numeric(df[metric_col], errors='coerce').dropna()
        # Rifiuta variabili vuote, a cardinalità ridotta (<= 3) o discrete a piccolo range
        if valid_m.empty or valid_m.nunique() <= 3:
            return {}
        is_small_discrete = (valid_m % 1 == 0).all() and (valid_m.max() - valid_m.min() <= 15)
        is_amount = any(k in metric_col.lower() for k in ["revenue", "sales", "cost", "price", "amount", "volume", "capacity", "debt", "gdp"])
        if valid_m.nunique() <= 10 and is_small_discrete and not is_amount:
            return {}
        if any(k in metric_col.lower() for k in ["year", "anno", "date", "shock", "baseline", "_id", "tier", "grade", "level", "rating", "class", "code", "status"]):
            return {}




        fig, ax = plt.subplots(figsize=(8.2, 3.2), dpi=200)
        ax.grid(axis="y", color=COLOR_GRID, zorder=1)

        sns.histplot(valid_m, kde=True, color=COLOR_NAVY_PRIMARY, bins=30, ax=ax, alpha=0.25, zorder=2)

        med_val = float(valid_m.median())
        mean_val = float(valid_m.mean())

        med_str = format_metric_val(med_val, unit)
        mean_str = format_metric_val(mean_val, unit)

        ax.axvline(med_val, color=COLOR_NAVY_PRIMARY, linestyle="-", linewidth=1.8, zorder=3,
                   label=f"Mediana ({med_str})")
        ax.axvline(mean_val, color=COLOR_ALERT_CRIMSON, linestyle="--", linewidth=1.8, zorder=3,
                   label=f"Media ({mean_str})")

        chart_title = title or f"Figura 1: Distribuzione di {metric_col.replace('_', ' ')} e concentrazione sulla coda destra"
        ax.set_title(chart_title, pad=12)
        suffix = f" ({unit})" if unit else ""
        ax.set_xlabel(f"{metric_col.replace('_', ' ').capitalize()}{suffix}".strip())
        ax.set_ylabel("Frequenza")
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", loc="upper right")
        sns.despine(top=True, right=True)
        plt.tight_layout()

        ratio = (mean_val / med_val) if med_val > 0 else 1.0
        pct_divergence = (ratio - 1.0) * 100

        default_takeaway = (
            f"La media ({mean_str}) supera la mediana ({med_str}) "
            f"del <strong>{pct_divergence:.0f}%</strong>: la dinamica del dataset è governata da una "
            f"marcata <strong>coda destra</strong>. Basare la pianificazione di cassa o di capacità sulla media aggregata "
            f"espone l'organizzazione a distorsioni di stima; è opportuno ancorare i budget al <strong>valore mediano</strong>."
        )

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }

    def plot_discontinuity_threshold(
        self,
        df: pd.DataFrame,
        metric_col: str,
        threshold: float,
        risk_col: str,
        title: Optional[str] = None,
        takeaway: Optional[str] = None,
        lang: str = "it",
    ) -> Dict[str, str]:
        """
        Pattern 6: Discontinuità / Soglia Critica.
        Confronta il tasso di rischio prima e dopo una soglia numerica discriminante (es. sconto 20%).
        """
        if metric_col not in df.columns or risk_col not in df.columns:
            return {}

        df_copy = df.copy()
        df_copy[metric_col] = pd.to_numeric(df_copy[metric_col], errors='coerce')
        df_copy[risk_col] = pd.to_numeric(df_copy[risk_col], errors='coerce')
        df_copy = df_copy.dropna(subset=[metric_col, risk_col])
        if df_copy.empty:
            return {}

        thresh_pct = f"{threshold * 100:.0f}%" if threshold < 1 else f"{threshold:g}"
        is_en = (lang == "en")
        label_low = f"{metric_col} ≤ {thresh_pct} ({'ordinary' if is_en else 'ordinario'})"
        label_high = f"{metric_col} > {thresh_pct} ({'critical' if is_en else 'critico'})"
        df_copy["tier"] = df_copy[metric_col].apply(lambda x: label_high if x > threshold else label_low)

        tier_summary = df_copy.groupby("tier")[risk_col].mean().reset_index()
        if tier_summary.empty:
            return {}

        fig, ax = plt.subplots(figsize=(8.2, 3.0), dpi=200)
        ax.grid(axis="y", color=COLOR_GRID, zorder=1)

        palette = [COLOR_ALERT_CRIMSON, COLOR_COBALT_MID]
        sns.barplot(data=tier_summary, x="tier", y=risk_col, hue="tier", palette=palette, ax=ax, width=0.35, zorder=2, legend=False)

        max_r = tier_summary[risk_col].max()
        ax.set_ylim(0, max_r * 1.25 if max_r > 0 else 1.0)

        for p in ax.patches:
            h = p.get_height()
            ax.annotate(f"{h:.1%}", (p.get_x() + p.get_width() / 2., h), ha='center', va='bottom',
                         xytext=(0, 4), textcoords='offset points', fontweight='bold',
                         color=COLOR_ALERT_CRIMSON if h > 0.25 else COLOR_NAVY_PRIMARY, fontsize=9.0)

        chart_title = title or (
            f"Figure: Risk discontinuity at the {thresh_pct} threshold"
            if is_en
            else f"Figura: Discontinuità di rischio in corrispondenza della soglia del {thresh_pct}"
        )
        ax.set_title(chart_title, pad=12)
        ax.set_xlabel("Application threshold" if is_en else "Soglia di applicazione")
        ax.set_ylabel(
            f"Mean {risk_col.replace('_', ' ')} rate" if is_en else f"Tasso medio di {risk_col.replace('_', ' ')}"
        )
        sns.despine(top=True, right=True)
        plt.tight_layout()

        default_takeaway = (
            f"Crossing the <strong>{thresh_pct}</strong> threshold triggers a discontinuous jump in risk. "
            f"Any exception above this threshold should require prior authorization."
            if is_en
            else f"Il superamento della soglia del <strong>{thresh_pct}</strong> innesca un salto discontinuo del rischio. "
            f"È essenziale formalizzare una policy che vincoli qualsiasi deroga oltre tale livello ad autorizzazione preventiva."
        )

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }

    # EDA & ADVANCED STATISTICAL VISUALIZATIONS (BOXPLOT, VIOLIN, BIVARIATE, JOINT, CORR)

    def plot_conditional_boxplot(
        self,
        df: pd.DataFrame,
        cat_col: str,
        metric_col: str,
        top_n: int = 6,
        unit: str = "",
        label_map: Optional[Dict[Any, str]] = None,
        title: Optional[str] = None,
        takeaway: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Boxplot Condizionato (EDA - Dispersione e Outlier per Gruppo):
        Visualizza la distribuzione della metrica continua attraverso categorie o segmenti,
        evidenziando mediana (linea bianca), box interquartile (25°-75°), baffi (1.5x IQR)
        e singoli outlier in Crimson.
        """
        if cat_col not in df.columns or metric_col not in df.columns:
            return {}

        df_copy = df[[cat_col, metric_col]].copy()
        df_copy[metric_col] = pd.to_numeric(df_copy[metric_col], errors='coerce')
        df_copy = df_copy.dropna(subset=[cat_col, metric_col])
        if df_copy.empty or df_copy[metric_col].nunique() <= 3:
            return {}

        # Decodifica semantica per classi binarie 0/1 per evitare label numeriche grezze
        effective_map = label_map
        if effective_map is None:
            raw_vals = set(df_copy[cat_col].dropna().unique())
            if raw_vals.issubset({0, 1, 0.0, 1.0, "0", "1"}):
                if any(k in cat_col.lower() for k in ["churn", "abbandono"]):
                    effective_map = {0: "Clienti stabili", 1: "Clienti a rischio churn", "0": "Clienti stabili", "1": "Clienti a rischio churn"}
                elif any(k in cat_col.lower() for k in ["default", "insolven"]):
                    effective_map = {0: "Solvibili", 1: "Insolvenza", "0": "Solvibili", "1": "Insolvenza"}
                elif any(k in cat_col.lower() for k in ["fraud", "frode"]):
                    effective_map = {0: "Transazioni legittime", 1: "Frode", "0": "Transazioni legittime", "1": "Frode"}
                else:
                    effective_map = {0: f"{cat_col} (0)", 1: f"{cat_col} (1)", "0": f"{cat_col} (0)", "1": f"{cat_col} (1)"}

        if effective_map:
            df_copy[cat_col] = df_copy[cat_col].map(lambda x: effective_map.get(x, effective_map.get(int(x) if str(x).isdigit() else x, str(x))))

        # Filtra le Top N categorie per numerosità
        top_cats = df_copy[cat_col].value_counts().head(top_n).index.tolist()
        df_filtered = df_copy[df_copy[cat_col].isin(top_cats)].copy()
        if df_filtered[cat_col].nunique() < 2:
            return {}

        # Ordina le categorie per mediana decrescente
        cat_order = df_filtered.groupby(cat_col)[metric_col].median().sort_values(ascending=False).index.tolist()

        fig_height = max(3.2, 0.55 * len(cat_order) + 1.0)
        fig, ax = plt.subplots(figsize=(8.2, fig_height), dpi=200)
        ax.grid(axis="x", color=COLOR_GRID, zorder=1)

        box_props = dict(facecolor=COLOR_NAVY_SECONDARY, color=COLOR_NAVY_PRIMARY, alpha=0.85, linewidth=1.2)
        whisker_props = dict(color=COLOR_NAVY_PRIMARY, linewidth=1.2)
        capprops = dict(color=COLOR_NAVY_PRIMARY, linewidth=1.2)
        median_props = dict(color="#FFFFFF", linewidth=2.0)
        flier_props = dict(marker='o', markerfacecolor=COLOR_ALERT_CRIMSON, markeredgecolor='none', markersize=4, alpha=0.7)

        ax.boxplot(
            [df_filtered[df_filtered[cat_col] == c][metric_col].values for c in cat_order],
            orientation='horizontal',
            patch_artist=True,
            tick_labels=[(str(c)[:25] + "...") if len(str(c)) > 25 else str(c) for c in cat_order],
            boxprops=box_props,
            whiskerprops=whisker_props,
            capprops=capprops,
            medianprops=median_props,
            flierprops=flier_props,
            zorder=2
        )

        stats_by_cat = df_filtered.groupby(cat_col)[metric_col].agg(['median', lambda x: x.quantile(0.75) - x.quantile(0.25)]).rename(columns={'<lambda_0>': 'iqr'})
        max_v = df_filtered[metric_col].max()
        min_v = df_filtered[metric_col].min()
        span = max_v - min_v if max_v > min_v else 1.0
        ax.set_xlim(min_v - 0.05 * span, max_v + 0.18 * span)

        for i, c in enumerate(cat_order, start=1):
            med = stats_by_cat.loc[c, 'median']
            ax.annotate(
                format_metric_val(med, unit),
                xy=(med, i),
                xytext=(6, 0),
                textcoords="offset points",
                va='center',
                fontsize=8.0,
                fontweight='bold',
                color=COLOR_NAVY_PRIMARY
            )

        chart_title = title or f"Figura: Dispersione condizionata di {metric_col.replace('_', ' ')} per {cat_col.replace('_', ' ')}"
        ax.set_title(chart_title, pad=12)
        ax.set_xlabel(f"{metric_col.replace('_', ' ').capitalize()} ({unit})" if unit else metric_col.replace('_', ' ').capitalize())
        ax.set_ylabel(cat_col.replace('_', ' ').capitalize())
        sns.despine(top=True, right=True)
        plt.tight_layout()

        top_disp_cat = stats_by_cat['iqr'].idxmax()
        top_disp_val = stats_by_cat.loc[top_disp_cat, 'iqr']
        top_med_cat = stats_by_cat['median'].idxmax()
        default_takeaway = (
            f"Il segmento <strong>{top_med_cat}</strong> guida per valore mediano ({format_metric_val(stats_by_cat.loc[top_med_cat, 'median'], unit)}), "
            f"mentre la massima varianza intra-cluster emerge in <strong>{top_disp_cat}</strong> (IQR pari a {format_metric_val(top_disp_val, unit)})."
        )

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }

    def plot_violin_distribution(
        self,
        df: pd.DataFrame,
        cat_col: str,
        metric_col: str,
        top_n: int = 5,
        unit: str = "",
        title: Optional[str] = None,
        takeaway: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Violin Plot Condizionato (EDA - Densità Multimodali e Forme Distributive):
        Visualizza la stima di densità continua (KDE) e i quartili interni per ogni gruppo,
        identificando bimodalità, asimmetrie e colli di strozzatura distributivi.
        """
        if cat_col not in df.columns or metric_col not in df.columns:
            return {}

        df_copy = df[[cat_col, metric_col]].copy()
        df_copy[metric_col] = pd.to_numeric(df_copy[metric_col], errors='coerce')
        df_copy = df_copy.dropna(subset=[cat_col, metric_col])
        if df_copy.empty or df_copy[metric_col].nunique() <= 4:
            return {}

        top_cats = df_copy[cat_col].value_counts().head(top_n).index.tolist()
        df_filtered = df_copy[df_copy[cat_col].isin(top_cats)].copy()
        if df_filtered[cat_col].nunique() < 2:
            return {}

        fig_height = max(3.2, 0.6 * len(top_cats) + 1.0)
        fig, ax = plt.subplots(figsize=(8.2, fig_height), dpi=200)
        ax.grid(axis="x", color=COLOR_GRID, zorder=1)

        palette = [COLOR_NAVY_PRIMARY, COLOR_COBALT_MID, COLOR_NAVY_SECONDARY, "#3B82F6", COLOR_SLATE_LIGHT][:len(top_cats)]
        sns.violinplot(
            data=df_filtered,
            y=cat_col,
            x=metric_col,
            hue=cat_col,
            legend=False,
            order=top_cats,
            palette=palette,
            inner="quartile",
            cut=0,
            linewidth=1.2,

            ax=ax,
            zorder=2
        )

        chart_title = title or f"Figura: Densità distributiva di {metric_col.replace('_', ' ')} per {cat_col.replace('_', ' ')}"
        ax.set_title(chart_title, pad=12)
        ax.set_xlabel(f"{metric_col.replace('_', ' ').capitalize()} ({unit})" if unit else metric_col.replace('_', ' ').capitalize())
        ax.set_ylabel(cat_col.replace('_', ' ').capitalize())
        sns.despine(top=True, right=True)
        plt.tight_layout()

        default_takeaway = (
            "L'analisi di densità rivela la morfologia distributiva tra i gruppi: "
            "le asimmetrie e i colli di strozzatura indicano concentrazioni bimodali "
            "non rilevabili da una semplice analisi della media."
        )

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }
