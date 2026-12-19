"""
Chart Toolkit — Data Factory OS (Architettura Modulare).
Libreria modulare di visualizzazioni grafiche standardizzate in stile editoriale McKinsey.
"""

from worker.charts.theme import (
    COLOR_NAVY_PRIMARY,
    COLOR_NAVY_SECONDARY,
    COLOR_COBALT_MID,
    COLOR_SLATE_MUTED,
    COLOR_SLATE_LIGHT,
    COLOR_ALERT_CRIMSON,
    COLOR_AMBER_ACCENT,
    COLOR_GRID,
    COLOR_GRID_SUBTLE,
    COLOR_TEXT_INK,
    COLOR_TEXT_BODY,
    COLOR_TEXT_SECONDARY,
    COLOR_BG_SUBTLE,
    COLOR_BG_STRIP,
    get_design_tokens,
    format_localized_num,
    to_euro_num,
    format_metric_val,
    ChartBase,
)
from worker.charts.distributions import DistributionsChartsMixin
from worker.charts.categorical import CategoricalChartsMixin
from worker.charts.relationships import RelationshipsChartsMixin
from worker.charts.panel_dynamics_charts import PanelDynamicsChartsMixin
from worker.charts.timeseries import TimeSeriesChartsMixin


class ChartToolkit(
    ChartBase,
    DistributionsChartsMixin,
    CategoricalChartsMixin,
    RelationshipsChartsMixin,
    TimeSeriesChartsMixin,
    PanelDynamicsChartsMixin,
):
    """
    Collezione di funzioni grafiche certificate per la rappresentazione visiva
    dei fenomeni economici e quantitativi fondamentali.
    """
    pass


__all__ = [
    "COLOR_NAVY_PRIMARY",
    "COLOR_NAVY_SECONDARY",
    "COLOR_COBALT_MID",
    "COLOR_SLATE_MUTED",
    "COLOR_SLATE_LIGHT",
    "COLOR_ALERT_CRIMSON",
    "COLOR_AMBER_ACCENT",
    "COLOR_GRID",
    "COLOR_GRID_SUBTLE",
    "COLOR_TEXT_INK",
    "COLOR_TEXT_BODY",
    "COLOR_TEXT_SECONDARY",
    "COLOR_BG_SUBTLE",
    "COLOR_BG_STRIP",
    "get_design_tokens",
    "format_localized_num",
    "to_euro_num",
    "format_metric_val",
    "ChartBase",
    "ChartToolkit",
]
