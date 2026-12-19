"""Visualizzazioni editoriali per Panel Local Projections e Panel ADL in Data Factory OS."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from worker.charts.theme import (
    COLOR_ALERT_CRIMSON,
    COLOR_NAVY_PRIMARY,
    COLOR_SLATE_MUTED,
)
from worker.contracts.panel_econometrics import PanelDynamicsResult


def _style_irf_ax(ax: plt.Axes) -> None:
    ax.axhline(0.0, color="#334155", linewidth=0.9, linestyle="--", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.6, alpha=0.8)


def _plot_irf_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    title: str,
    ylabel: str = "Response (100 * log points)",
    cov_prefix: Optional[str] = "nw",
    color: str = COLOR_NAVY_PRIMARY,
    ylim: Optional[Tuple[float, float]] = None,
) -> None:
    h = df["horizon"].values
    irf = df["irf"].values
    p_str = f"{cov_prefix}_" if cov_prefix else ""
    low95 = df[f"{p_str}low95"].values
    up95 = df[f"{p_str}up95"].values
    low90 = df[f"{p_str}low90"].values
    up90 = df[f"{p_str}up90"].values

    _style_irf_ax(ax)
    ax.fill_between(h, low95, up95, color=color, alpha=0.14, label="95% Band")
    ax.fill_between(h, low90, up90, color=color, alpha=0.28, label="90% Band")
    ax.plot(h, irf, color=color, linewidth=2.1, marker="o", markersize=4.2, label="Point Estimate")
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=8)
    ax.set_xlabel("Horizon (Years)", fontsize=8.8)
    ax.set_ylabel(ylabel, fontsize=8.8)
    ax.set_xticks(h)
    if ylim is not None:
        ax.set_ylim(ylim)


def _shared_ylim(dfs: Sequence[pd.DataFrame], cov_prefix: Optional[str] = "nw") -> Tuple[float, float]:
    p_str = f"{cov_prefix}_" if cov_prefix else ""
    vals: List[float] = []
    for df in dfs:
        vals.extend(df[f"{p_str}low95"].tolist())
        vals.extend(df[f"{p_str}up95"].tolist())
    lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    pad = max(0.05 * (hi - lo), 1e-4)
    return (lo - pad, hi + pad)


class PanelDynamicsChartsMixin:
    """Genera le figure LP e ADL con assi Y unificati e legenda condivisa a livello di figura."""

    def render_panel_dynamics_suite(
        self,
        dynamics: PanelDynamicsResult,
        output_dir: Path,
    ) -> Dict[str, Path]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: Dict[str, Path] = {}

        if dynamics.lp_suite is not None:
            lp = dynamics.lp_suite
            df_1sd = pd.DataFrame([r.model_dump() for r in lp.baseline_1sd])
            df_1pp = pd.DataFrame([r.model_dump() for r in lp.baseline_1pp])
            df_a = pd.DataFrame([r.model_dump() for r in lp.variant_a_growth])
            df_a["irf"] = df_a["irf_cum"]
            df_a["nw_low90"] = df_a["irf_cum"] - 1.65 * df_a["se_nw_cum_approx"]
            df_a["nw_up90"] = df_a["irf_cum"] + 1.65 * df_a["se_nw_cum_approx"]
            df_a["nw_low95"] = df_a["irf_cum"] - 1.96 * df_a["se_nw_cum_approx"]
            df_a["nw_up95"] = df_a["irf_cum"] + 1.96 * df_a["se_nw_cum_approx"]
            df_b = pd.DataFrame([r.model_dump() for r in lp.variant_b_level_tariff])
            df_c = pd.DataFrame([r.model_dump() for r in lp.variant_c_level_output])
            df_d = pd.DataFrame([r.model_dump() for r in lp.variant_d_tariff_path])
            df_t = pd.DataFrame([r.model_dump() for r in lp.timing_lagged_shock])

            # Figura 1: Baseline LP 1 SD (NW vs SCC) con asse Y condiviso
            y1 = (
                min(df_1sd["nw_low95"].min(), df_1sd["scc_low95"].min()) * 1.05,
                max(df_1sd["nw_up95"].max(), df_1sd["scc_up95"].max()) * 1.05,
            )
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=300)
            _plot_irf_panel(axes[0], df_1sd, "Baseline LP (1 SD): Newey-West", cov_prefix="nw", color=COLOR_NAVY_PRIMARY, ylim=y1)
            _plot_irf_panel(axes[1], df_1sd, "Baseline LP (1 SD): Driscoll-Kraay", cov_prefix="scc", color=COLOR_ALERT_CRIMSON, ylim=y1)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5)
            fig.tight_layout(rect=[0, 0, 1, 0.92])
            p1 = out_dir / "fig1_lp_baseline_1sd_nw_vs_scc.png"
            fig.savefig(p1, dpi=300)
            plt.close(fig)
            paths["fig1"] = p1

            # Figura 2: Varianti A-C su scala Y condivisa + Variante D su scala dazi
            y_abc = _shared_ylim([df_a, df_b, df_c], cov_prefix="nw")
            fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), dpi=300)
            _plot_irf_panel(axes[0, 0], df_a, "Variant A: Cumulated Growth LP (1 pp)", color=COLOR_NAVY_PRIMARY, ylim=y_abc)
            _plot_irf_panel(axes[0, 1], df_b, "Variant B: Level-Tariff Shock LP (1 pp)", color=COLOR_NAVY_PRIMARY, ylim=y_abc)
            _plot_irf_panel(axes[1, 0], df_c, "Variant C: Level-Output LP (1 pp)", color=COLOR_NAVY_PRIMARY, ylim=y_abc)
            _plot_irf_panel(axes[1, 1], df_d, "Variant D: Endogenous Tariff Path", ylabel="Tariff Change (pp)", color=COLOR_SLATE_MUTED, ylim=(-0.05, 1.08))
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5)
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            p2 = out_dir / "fig2_lp_variants_a_to_d.png"
            fig.savefig(p2, dpi=300)
            plt.close(fig)
            paths["fig2"] = p2

            # Figura 3: Timing sensitivity su asse Y condiviso
            y3 = _shared_ylim([df_1pp, df_t], cov_prefix="nw")
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=300)
            _plot_irf_panel(axes[0], df_1pp, "Baseline: Contemporaneous Delta Tariff", color=COLOR_NAVY_PRIMARY, ylim=y3)
            _plot_irf_panel(axes[1], df_t, "Lagged Shock: Delta Tariff (t-1)", color=COLOR_ALERT_CRIMSON, ylim=y3)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5)
            fig.tight_layout(rect=[0, 0, 1, 0.92])
            p3 = out_dir / "fig3_lp_timing_sensitivity.png"
            fig.savefig(p3, dpi=300)
            plt.close(fig)
            paths["fig3"] = p3

        if dynamics.adl_suite:
            adl_titles = [
                ("adl_1_dlnGDP_on_dTariff", "ADL 1: Delta lnGDP on Delta Tariff (Cumulated)"),
                ("adl_2_dlnGDP_on_Tariff", "ADL 2: Delta lnGDP on Tariff (Step, Cumulated)"),
                ("adl_3_lnGDP_on_dTariff", "ADL 3: lnGDP on Delta Tariff (Pulse)"),
                ("adl_4_lnGDP_on_Tariff", "ADL 4: lnGDP on Tariff (Step)"),
            ]
            nw_dfs = [pd.DataFrame([r.model_dump() for r in dynamics.adl_suite[k].irf_level_nw]) for k, _ in adl_titles if k in dynamics.adl_suite]
            scc_dfs = [pd.DataFrame([r.model_dump() for r in dynamics.adl_suite[k].irf_level_scc]) for k, _ in adl_titles if k in dynamics.adl_suite]
            y_adl = _shared_ylim([*nw_dfs, *scc_dfs], cov_prefix=None)

            for tag, series_attr, col, fname in [
                ("NW", "irf_level_nw", COLOR_NAVY_PRIMARY, "fig4_adl_4_variants_nw.png"),
                ("Driscoll-Kraay", "irf_level_scc", COLOR_ALERT_CRIMSON, "fig5_adl_4_variants_scc.png"),
            ]:
                fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), dpi=300)
                for ax, (nm, ttl) in zip(axes.flat, adl_titles):
                    sub = pd.DataFrame([r.model_dump() for r in getattr(dynamics.adl_suite[nm], series_attr)])
                    _plot_irf_panel(ax, sub, f"{ttl} [{tag}]", cov_prefix=None, color=col, ylim=y_adl)
                handles, labels = axes[0, 0].get_legend_handles_labels()
                fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5)
                fig.tight_layout(rect=[0, 0, 1, 0.95])
                pf = out_dir / fname
                fig.savefig(pf, dpi=300)
                plt.close(fig)
                paths[fname] = pf

        return paths
