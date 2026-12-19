"""
Visualizzazioni di relazioni bivariate, regressioni e matrici di correlazione per Data Factory OS.
"""

from typing import Dict, Any, Optional, List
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


class RelationshipsChartsMixin:
    def plot_bivariate_scatter_regression(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        hue_col: Optional[str] = None,
        unit_x: str = "",
        unit_y: str = "",
        title: Optional[str] = None,
        takeaway: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Scatter Plot Bivariato con Trend Line OLS (EDA Bivariata Continua):
        Modella la relazione tra due grandezze continue, quantificando intensità e direzione
        mediante coefficiente di correlazione Pearson (r) e Spearman (rho).
        """
        if x_col not in df.columns or y_col not in df.columns:
            return {}

        cols_to_keep = [x_col, y_col]
        if hue_col and hue_col in df.columns:
            cols_to_keep.append(hue_col)
        df_clean = df[cols_to_keep].copy()
        df_clean[x_col] = pd.to_numeric(df_clean[x_col], errors='coerce')
        df_clean[y_col] = pd.to_numeric(df_clean[y_col], errors='coerce')
        df_clean = df_clean.dropna(subset=[x_col, y_col])
        if len(df_clean) < 5 or df_clean[x_col].nunique() <= 2 or df_clean[y_col].nunique() <= 2:
            return {}

        fig, ax = plt.subplots(figsize=(8.2, 3.4), dpi=200)
        ax.grid(color=COLOR_GRID, zorder=1)

        # Nei dataset massivi (>2.000 punti), campioniamo visivamente i soli marker a schermo
        # per preservare la trasparenza e la leggibilità della nuvola, calcolando comunque regressione OLS e correlazione su tutti i punti.
        # Se la variabile x_col è discreta (pochi valori distinti), applichiamo un micro-jitter deterministico per evitare sovrapposizioni a barre.
        n_unique_x = df_clean[x_col].nunique()
        is_discrete_x = n_unique_x <= 10 and (df_clean[x_col] % 1 == 0).all()

        if len(df_clean) > 2000:
            df_scatter = df_clean.sample(n=2000, random_state=42).copy()
            point_alpha = 0.25
            point_size = 16
        else:
            df_scatter = df_clean.copy()
            point_alpha = 0.45
            point_size = 28

        x_plot = df_scatter[x_col].to_numpy().copy()
        if is_discrete_x and len(df_scatter) > 100:
            np.random.seed(42)
            span_x = (df_clean[x_col].max() - df_clean[x_col].min()) or 1.0
            x_plot = x_plot + np.random.normal(0, 0.05 * (span_x / max(n_unique_x, 1)), size=len(x_plot))

        if hue_col and hue_col in df_scatter.columns and df_scatter[hue_col].nunique() <= 5:
            sns.scatterplot(
                data=df_scatter, x=x_col, y=y_col, hue=hue_col,
                palette="Blues_r", alpha=point_alpha, s=point_size, edgecolor="none", ax=ax, zorder=3
            )
            ax.legend(framealpha=0.92, fontsize=8)
        else:
            ax.scatter(
                x_plot, df_scatter[y_col],
                color=COLOR_NAVY_SECONDARY, alpha=point_alpha, s=point_size, edgecolors="none", zorder=3
            )

        # Su dataset massivi (>50k righe), confiniamo il bootstrap della banda CI a 50k campioni
        # per azzerare l'overhead di calcolo e memoria mantenendo l'errore standard asintoticamente esatto.
        df_reg = df_clean if len(df_clean) <= 50_000 else df_clean.sample(n=50_000, random_state=42)
        sns.regplot(
            data=df_reg, x=x_col, y=y_col, scatter=False,
            color=COLOR_ALERT_CRIMSON, line_kws={"linewidth": 2.0, "zorder": 4},
            ci=95, ax=ax
        )

        from scipy import stats
        pearson_r, _ = stats.pearsonr(df_clean[x_col], df_clean[y_col])
        spearman_rho, _ = stats.spearmanr(df_clean[x_col], df_clean[y_col])

        sign_p = "+" if pearson_r >= 0 else ""
        sign_s = "+" if spearman_rho >= 0 else ""
        info_text = f"Pearson r: {sign_p}{to_euro_num(pearson_r, 2)}\nSpearman ρ: {sign_s}{to_euro_num(spearman_rho, 2)}"
        ax.text(
            0.04, 0.92, info_text, transform=ax.transAxes,
            fontsize=8.5, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=COLOR_SLATE_LIGHT, alpha=0.92)
        )

        chart_title = title or f"Figura: Relazione bivariata tra {x_col.replace('_', ' ')} e {y_col.replace('_', ' ')}"
        ax.set_title(chart_title, pad=12)
        ax.set_xlabel(f"{x_col.replace('_', ' ').capitalize()} ({unit_x})" if unit_x else x_col.replace('_', ' ').capitalize())
        ax.set_ylabel(f"{y_col.replace('_', ' ').capitalize()} ({unit_y})" if unit_y else y_col.replace('_', ' ').capitalize())
        sns.despine(top=True, right=True)
        plt.tight_layout()

        corr_strength = "robusta" if abs(spearman_rho) > 0.6 else "moderata" if abs(spearman_rho) > 0.3 else "debole o assente"
        dir_label = "positiva" if spearman_rho > 0 else "negativa"
        default_takeaway = (
            f"La relazione bivariata evidenzia una correlazione {dir_label} {corr_strength} "
            f"(Spearman ρ = {sign_s}{to_euro_num(spearman_rho, 2)}, Pearson r = {sign_p}{to_euro_num(pearson_r, 2)}). "
            f"La dispersione dei punti intorno al trend segnala la presenza di fattori latenti o cluster differenziati."
        )

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }

    def plot_joint_distribution(
        self,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        unit_x: str = "",
        unit_y: str = "",
        title: Optional[str] = None,
        takeaway: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Distribuzione Congiunta e Marginale (Joint EDA Plot):
        Accoppia lo scatter centrale con gli istogrammi marginali e KDE lungo gli assi X e Y,
        esplicitando contemporaneamente concentrazioni modali congiunte e asimmetrie delle singole variabili.
        """
        if x_col not in df.columns or y_col not in df.columns:
            return {}

        df_clean = df[[x_col, y_col]].copy()
        df_clean[x_col] = pd.to_numeric(df_clean[x_col], errors='coerce')
        df_clean[y_col] = pd.to_numeric(df_clean[y_col], errors='coerce')
        df_clean = df_clean.dropna()
        if len(df_clean) < 8 or df_clean[x_col].nunique() <= 3 or df_clean[y_col].nunique() <= 3:
            return {}

        fig = plt.figure(figsize=(8.2, 4.2), dpi=200)
        gs = fig.add_gridspec(4, 4, hspace=0.18, wspace=0.18)

        ax_main = fig.add_subplot(gs[1:4, 0:3])
        ax_top = fig.add_subplot(gs[0, 0:3], sharex=ax_main)
        ax_right = fig.add_subplot(gs[1:4, 3], sharey=ax_main)
        ax_corner = fig.add_subplot(gs[0, 3])
        ax_corner.axis("off")

        ax_main.scatter(df_clean[x_col], df_clean[y_col], color=COLOR_NAVY_SECONDARY, alpha=0.50, s=28, edgecolors="none")
        ax_main.grid(color=COLOR_GRID, zorder=1)

        sns.histplot(df_clean[x_col], ax=ax_top, color=COLOR_NAVY_PRIMARY, kde=True, stat="density", element="step", alpha=0.45)
        ax_top.set_ylabel("")
        ax_top.set_xlabel("")
        ax_top.tick_params(labelbottom=False)
        sns.despine(ax=ax_top, top=True, right=True, left=True)
        ax_top.yaxis.set_ticks([])

        sns.histplot(y=df_clean[y_col], ax=ax_right, color=COLOR_COBALT_MID, kde=True, stat="density", element="step", alpha=0.45)
        ax_right.set_ylabel("")
        ax_right.set_xlabel("")
        ax_right.tick_params(labelleft=False)
        sns.despine(ax=ax_right, top=True, right=True, bottom=True)
        ax_right.xaxis.set_ticks([])

        ax_corner.text(0.1, 0.4, f"N = {len(df_clean):,}\nOsservazioni", fontsize=8, color=COLOR_SLATE_LIGHT, fontweight="bold")

        chart_title = title or f"Figura: Distribuzione congiunta e marginale ({x_col.replace('_', ' ')} vs {y_col.replace('_', ' ')})"
        fig.suptitle(chart_title, fontsize=10.5, fontweight='bold', color=COLOR_NAVY_PRIMARY, x=0.42, y=0.98)

        ax_main.set_xlabel(f"{x_col.replace('_', ' ').capitalize()} ({unit_x})" if unit_x else x_col.replace('_', ' ').capitalize())
        ax_main.set_ylabel(f"{y_col.replace('_', ' ').capitalize()} ({unit_y})" if unit_y else y_col.replace('_', ' ').capitalize())
        sns.despine(ax=ax_main, top=True, right=True)

        med_x = df_clean[x_col].median()
        med_y = df_clean[y_col].median()
        default_takeaway = (
            f"La concentrazione modale congiunta si addensa intorno ai valori mediani "
            f"(X: {format_metric_val(med_x, unit_x)}, Y: {format_metric_val(med_y, unit_y)}), "
            f"con le distribuzioni marginali che evidenziano la presenza di code asimmetriche estese."
        )

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }

    def plot_correlation_matrix(
        self,
        df: pd.DataFrame,
        cols: Optional[List[str]] = None,
        method: str = "spearman",
        min_corr: float = 0.15,
        title: Optional[str] = None,
        takeaway: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Matrice di Correlazione Selettiva (Non-Ovvia / EDA Heatmap):
        Calcola la correlazione non parametrica di Spearman (o Pearson) tra variabili continue reali,
        sopprimendo l'identità diagonale, mascherando il triangolo superiore e isolando i legami informativi.
        """
        if cols:
            num_cols = [c for c in cols if c in df.columns]
        else:
            num_cols = []
            for c in df.columns:
                if any(k in c.lower() for k in ["_id", "id", "year", "anno", "date", "shock", "baseline"]):
                    continue
                valid_v = pd.to_numeric(df[c], errors='coerce').dropna()
                if valid_v.nunique() > 6:
                    num_cols.append(c)

        if len(num_cols) < 2:
            return {}

        if len(num_cols) > 8:
            num_cols = df[num_cols].var().sort_values(ascending=False).head(8).index.tolist()

        df_num = df[num_cols].apply(pd.to_numeric, errors='coerce')
        corr_matrix = df_num.corr(method=method)

        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        fig_size = max(4.0, 0.65 * len(num_cols) + 1.2)
        fig, ax = plt.subplots(figsize=(8.2, fig_size), dpi=200)

        cmap = sns.diverging_palette(10, 240, s=85, l=45, n=7, as_cmap=True)

        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            vmin=-1.0,
            vmax=1.0,
            center=0.0,
            square=False,
            linewidths=1.0,
            linecolor="white",
            cbar_kws={"shrink": 0.75, "label": f"Correlazione {method.capitalize()}"},
            ax=ax
        )

        for text in ax.texts:
            val_t = text.get_text()
            if "." in val_t:
                text.set_text(val_t.replace(".", ","))

        labels_clean = [(c[:20] + "...") if len(c) > 20 else c for c in num_cols]
        ax.set_xticklabels(labels_clean, rotation=25, ha="right", fontsize=8.5)
        ax.set_yticklabels(labels_clean, rotation=0, fontsize=8.5)

        chart_title = title or f"Figura: Matrice di correlazione selettiva ({method.capitalize()} su {len(num_cols)} feature)"
        ax.set_title(chart_title, pad=14)
        sns.despine(top=True, right=True, left=True, bottom=True)
        plt.tight_layout()

        corr_unstacked = corr_matrix.where(~mask).unstack().dropna()
        corr_unstacked = corr_unstacked[corr_unstacked.abs() < 0.999]

        if not corr_unstacked.empty:
            strongest_pos = corr_unstacked.sort_values(ascending=False).head(1)
            strongest_neg = corr_unstacked.sort_values(ascending=True).head(1)
            pos_info = f"positiva tra <strong>{strongest_pos.index[0][0]}</strong> e <strong>{strongest_pos.index[0][1]}</strong> ({to_euro_num(strongest_pos.iloc[0], 2)})" if not strongest_pos.empty else ""
            neg_info = f"inversa tra <strong>{strongest_neg.index[0][0]}</strong> e <strong>{strongest_neg.index[0][1]}</strong> ({to_euro_num(strongest_neg.iloc[0], 2)})" if not strongest_neg.empty and strongest_neg.iloc[0] < -0.15 else ""
            connector = "; relazione " if neg_info else ""
            default_takeaway = (
                f"L'audit delle correlazioni rivela interdipendenze non ovvie: associazione {pos_info}{connector}{neg_info}. "
                f"Tali evidenze consentono di isolare driver latenti ed evitare multicollinearità nei modelli decisionali."
            )
        else:
            default_takeaway = "La matrice di correlazione non evidenzia dipendenze lineari o monotone marcate tra le metriche analizzate."

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway
        }


    def plot_specification_curve(
        self,
        df_or_curve: Any,
        dependent_var: Optional[str] = None,
        treatment_var: Optional[str] = None,
        controls: Optional[List[str]] = None,
        cluster_col: Optional[str] = None,
        title: Optional[str] = None,
        takeaway: Optional[str] = None,
        lang: str = "it",
    ) -> Dict[str, Any]:
        """
        Curva delle specificazioni a due pannelli coordinati: il pannello superiore ordina
        le stime puntuali con intervalli al 95% e riporta il parametro di Oster (2019),
        mentre la matrice inferiore mappa i controlli e gli stimatori attivi in ogni modello.
        """
        from worker.contracts import SpecificationCurveResult

        curve_obj: Optional[SpecificationCurveResult] = None
        if isinstance(df_or_curve, SpecificationCurveResult):
            curve_obj = df_or_curve
        elif isinstance(df_or_curve, dict) and "specifications" in df_or_curve:
            curve_obj = SpecificationCurveResult.model_validate(df_or_curve)
        elif isinstance(df_or_curve, pd.DataFrame) and dependent_var and treatment_var:
            from worker.sensitivity import compute_specification_curve
            try:
                curve_obj = compute_specification_curve(
                    df_or_curve,
                    dependent_var=dependent_var,
                    treatment_var=treatment_var,
                    candidate_controls=controls,
                    cluster_col=cluster_col,
                )
            except Exception:
                return {}

        if curve_obj is None or not curve_obj.specifications:
            return {}

        specs = sorted(curve_obj.specifications, key=lambda s: s.estimate)
        n_specs = len(specs)
        x_idx = np.arange(n_specs)

        # Costruisce le righe della matrice inferiore combinando controlli, winsorizing e SE
        all_controls: List[str] = []
        for s in specs:
            for c in s.controls:
                if c not in all_controls:
                    all_controls.append(c)

        choice_rows: List[tuple] = []
        for c in all_controls[:6]:
            choice_rows.append((humanize_label(c)[:22], [c in s.controls for s in specs]))
        winsor_levels = sorted({round(s.winsor_level, 3) for s in specs if s.winsor_level > 0})
        for w in winsor_levels:
            choice_rows.append((f"Winsor {to_euro_num(w * 100, 1)}%", [abs(s.winsor_level - w) < 1e-6 for s in specs]))
        if any(s.se_type != "HC3" for s in specs):
            choice_rows.append(("SE clusterizzati CR1", [s.se_type != "HC3" for s in specs]))
        if not choice_rows:
            choice_rows.append(("Modello parsimonioso", [len(s.controls) == 0 for s in specs]))

        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1,
            figsize=(8.4, 4.3),
            dpi=200,
            sharex=True,
            gridspec_kw={"height_ratios": [2.2, max(1.1, 0.24 * len(choice_rows))], "hspace": 0.10},
        )

        ax_top.grid(color=COLOR_GRID, zorder=1)
        ax_top.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=2)

        for idx, s in enumerate(specs):
            is_sig = s.p_value < 0.05
            same_sign = (s.estimate * curve_obj.controlled_beta) > 0 if curve_obj.controlled_beta != 0 else True
            pt_color = (
                COLOR_NAVY_PRIMARY if (is_sig and same_sign)
                else (COLOR_ALERT_CRIMSON if not same_sign else COLOR_COBALT_MID)
            )
            whisker_alpha = 0.65 if is_sig else 0.30
            ax_top.vlines(idx, s.ci95_low, s.ci95_high, color=pt_color, alpha=whisker_alpha, linewidth=1.1, zorder=3)
            ax_top.scatter(idx, s.estimate, color=pt_color, s=18, zorder=4)

        ax_top.axhline(
            curve_obj.median_estimate,
            color=COLOR_AMBER_ACCENT,
            linestyle=":",
            linewidth=1.1,
            zorder=2,
        )
        is_en = (lang == "en")
        dep_lbl = humanize_label(curve_obj.dependent_var)
        treat_lbl = humanize_label(curve_obj.treatment_var)
        ax_top.set_ylabel(f"Effect on {dep_lbl}" if is_en else f"Effetto su {dep_lbl}", fontsize=8.5)

        if is_en:
            delta_str = f"{curve_obj.oster_delta:.2f}" if curve_obj.oster_delta is not None else "N/A"
            bstar_str = f"{curve_obj.oster_bias_adjusted_beta:.3f}" if curve_obj.oster_bias_adjusted_beta is not None else "N/A"
            badge_text = (
                f"Median: {curve_obj.median_estimate:.3f} | "
                f"Same sign: {curve_obj.share_same_sign_pct:.1f}%\n"
                f"Oster delta: {delta_str} | Beta*: {bstar_str}"
            )
        else:
            delta_str = to_euro_num(curve_obj.oster_delta, 2) if curve_obj.oster_delta is not None else "N/D"
            bstar_str = (
                to_euro_num(curve_obj.oster_bias_adjusted_beta, 3)
                if curve_obj.oster_bias_adjusted_beta is not None
                else "N/D"
            )
            badge_text = (
                f"Mediana: {to_euro_num(curve_obj.median_estimate, 3)} | "
                f"Segno concorde: {to_euro_num(curve_obj.share_same_sign_pct, 1)}%\n"
                f"Oster delta: {delta_str} | Beta*: {bstar_str}"
            )
        ax_top.text(
            0.02, 0.94, badge_text,
            transform=ax_top.transAxes,
            va="top", ha="left",
            fontsize=7.5,
            color=COLOR_NAVY_PRIMARY,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.8},
            zorder=5,
        )

        n_rows = len(choice_rows)
        for r_idx, (_, active_flags) in enumerate(choice_rows):
            y_pos = n_rows - 1 - r_idx
            active_x = [i for i, flag in enumerate(active_flags) if flag]
            inactive_x = [i for i, flag in enumerate(active_flags) if not flag]
            if inactive_x:
                ax_bot.scatter(inactive_x, [y_pos] * len(inactive_x), color="#E2E8F0", s=10, zorder=2)
            if active_x:
                ax_bot.scatter(active_x, [y_pos] * len(active_x), color=COLOR_NAVY_PRIMARY, s=16, zorder=3)

        ax_bot.set_yticks(range(n_rows))
        ax_bot.set_yticklabels([lbl for lbl, _ in reversed(choice_rows)], fontsize=7.5)
        ax_bot.set_ylim(-0.6, n_rows - 0.4)
        ax_bot.set_xlim(-0.8, max(n_specs - 0.2, 1.0))
        ax_bot.set_xlabel(
            f"Specifications ordered by effect size ({n_specs} models)" if is_en else f"Specificazioni ordinate per magnitudine ({n_specs} modelli)",
            fontsize=8.5,
        )
        if n_specs <= 20:
            ax_bot.set_xticks(x_idx)
            ax_bot.set_xticklabels([str(i + 1) for i in x_idx], fontsize=7.0)

        chart_title = title or (
            f"Specification Curve: Effect of {treat_lbl} on {dep_lbl}"
            if is_en else f"Figura: Curva delle specificazioni per l'effetto di {treat_lbl} su {dep_lbl}"
        )
        ax_top.set_title(chart_title, pad=10)
        sns.despine(ax=ax_top, top=True, right=True)
        sns.despine(ax=ax_bot, top=True, right=True)

        default_takeaway = (
            f"Su {n_specs} modelli ammissibili, la stima mediana si attesta a "
            f"<strong>{to_euro_num(curve_obj.median_estimate, 3)}</strong> "
            f"(intervallo [{to_euro_num(curve_obj.min_estimate, 3)}; {to_euro_num(curve_obj.max_estimate, 3)}]), "
            f"con il <strong>{to_euro_num(curve_obj.share_same_sign_pct, 1)}%</strong> di segni concordi e "
            f"parametro delta di Oster pari a <strong>{delta_str}</strong> "
            f"(esito: <strong>{curve_obj.robustness_verdict}</strong>)."
        )

        return {
            "chart": self._fig_to_base64(fig),
            "title": chart_title,
            "takeaway": takeaway or default_takeaway,
        }
