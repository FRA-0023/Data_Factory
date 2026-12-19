"""
Specifica unificata per la generazione di exhibit e visualizzazioni grafiche.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class EconometricExhibitPlan(BaseModel):
    """
    Specifica unificata per la generazione di un exhibit grafico.
    Normalizza qualsiasi dialetto legacy (primary_col/secondary_col, cat_col/metric_col, chart_type/x/y)
    in un contratto univoco consumabile senza errori da ExecutiveReporter e ChartToolkit.
    """
    type: str = Field(
        description=(
            "skewness_distribution, category_ranking, horizontal_ranking, volume_vs_risk, "
            "discontinuity_threshold, conditional_boxplot, violin_distribution, "
            "bivariate_scatter, joint_distribution, correlation_matrix, pareto_concentration, "
            "time_series_line, ardl_irf_comparison, panel_estimator_comparison, rfm_segments, specification_curve"
        )
    )
    title: str = ""
    takeaway: str = ""
    primary_col: str = ""
    secondary_col: Optional[str] = None
    group_col: Optional[str] = None
    unit: str = ""
    unit_x: str = ""
    unit_y: str = ""
    top_n: Optional[int] = None
    threshold: Optional[float] = None
    method: str = "spearman"
    cols: Optional[List[str]] = None
    label_map: Optional[Dict[Any, str]] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        ctype = out.get("type") or out.get("chart_type") or ""
        type_aliases = {
            "bivariate_scatter_regression": "bivariate_scatter",
            "bivariate_regression": "bivariate_scatter",
            "time_series_trend": "time_series_line",
            "line_graph": "time_series_line",
            "line_plot": "time_series_line",
            "correlation_heatmap": "correlation_matrix",
        }
        ctype = type_aliases.get(ctype, ctype)
        out["type"] = ctype

        if not out.get("primary_col"):
            if ctype == "skewness_distribution":
                out["primary_col"] = out.get("metric_col") or out.get("x") or out.get("y") or ""
            elif ctype in ("category_ranking", "horizontal_ranking", "pareto_concentration", "conditional_boxplot", "violin_distribution", "rfm_segments"):
                out["primary_col"] = out.get("cat_col") or out.get("category") or out.get("x") or ""
                out["secondary_col"] = out.get("secondary_col") or out.get("metric_col") or out.get("y")
            elif ctype == "volume_vs_risk":
                out["primary_col"] = out.get("cat_col") or out.get("category") or out.get("x") or ""
                out["secondary_col"] = out.get("secondary_col") or out.get("volume_col") or out.get("metric_col") or out.get("y")
                out["group_col"] = out.get("group_col") or out.get("risk_col")
            elif ctype == "discontinuity_threshold":
                out["primary_col"] = out.get("metric_col") or out.get("x") or ""
                out["secondary_col"] = out.get("secondary_col") or out.get("risk_col") or out.get("y")
            elif ctype in ("bivariate_scatter", "joint_distribution"):
                out["primary_col"] = out.get("x_col") or out.get("x") or out.get("metric_col") or ""
                out["secondary_col"] = out.get("secondary_col") or out.get("y_col") or out.get("y") or out.get("risk_col")
                out["group_col"] = out.get("group_col") or out.get("hue_col") or out.get("category")
            elif ctype == "time_series_line":
                out["primary_col"] = out.get("time_col") or out.get("x") or ""
                out["secondary_col"] = out.get("secondary_col") or out.get("metric_col") or out.get("y")
                out["group_col"] = out.get("group_col") or out.get("entity_col") or out.get("category")
            elif ctype == "rfm_segments":
                out["primary_col"] = out.get("cat_col") or out.get("category") or out.get("x") or "segment"
                out["secondary_col"] = out.get("secondary_col") or out.get("metric_col") or out.get("y") or "monetary"
            elif ctype == "specification_curve":
                out["primary_col"] = out.get("dependent_var") or out.get("y_col") or out.get("y") or ""
                out["secondary_col"] = out.get("secondary_col") or out.get("treatment_var") or out.get("x_col") or out.get("x")
            else:
                out["primary_col"] = out.get("cat_col") or out.get("metric_col") or out.get("x_col") or out.get("x") or ""
                out["secondary_col"] = out.get("secondary_col") or out.get("metric_col") or out.get("y_col") or out.get("y")

        return out

    def to_chart_spec(self) -> Dict[str, Any]:
        """Esporta il dizionario completo con chiavi canoniche e chiavi esplicite per ChartToolkit."""
        spec = self.model_dump(exclude_none=True)
        ctype = self.type
        if ctype == "skewness_distribution":
            spec.setdefault("metric_col", self.primary_col)
        elif ctype in ("category_ranking", "horizontal_ranking", "pareto_concentration", "conditional_boxplot", "violin_distribution", "rfm_segments"):
            spec.setdefault("cat_col", self.primary_col)
            if self.secondary_col:
                spec.setdefault("metric_col", self.secondary_col)
        elif ctype == "volume_vs_risk":
            spec.setdefault("cat_col", self.primary_col)
            if self.secondary_col:
                spec.setdefault("volume_col", self.secondary_col)
            if self.group_col:
                spec.setdefault("risk_col", self.group_col)
        elif ctype == "discontinuity_threshold":
            spec.setdefault("metric_col", self.primary_col)
            if self.secondary_col:
                spec.setdefault("risk_col", self.secondary_col)
        elif ctype in ("bivariate_scatter", "joint_distribution"):
            spec.setdefault("x_col", self.primary_col)
            if self.secondary_col:
                spec.setdefault("y_col", self.secondary_col)
            if self.group_col:
                spec.setdefault("hue_col", self.group_col)
        elif ctype == "time_series_line":
            spec.setdefault("time_col", self.primary_col)
            if self.secondary_col:
                spec.setdefault("metric_col", self.secondary_col)
            if self.group_col:
                spec.setdefault("entity_col", self.group_col)
        elif ctype == "specification_curve":
            spec.setdefault("dependent_var", self.primary_col)
            if self.secondary_col:
                spec.setdefault("treatment_var", self.secondary_col)
        elif ctype == "ardl_irf_comparison":
            spec.setdefault("time_col", self.primary_col)
            if self.secondary_col:
                spec.setdefault("dependent_var", self.secondary_col)
            if self.group_col:
                spec.setdefault("shock_var", self.group_col)
        elif ctype == "panel_estimator_comparison":
            spec.setdefault("entity_col", self.group_col or "entity")
            spec.setdefault("time_col", self.primary_col)
            if self.secondary_col:
                spec.setdefault("dependent_var", self.secondary_col)
        return spec
