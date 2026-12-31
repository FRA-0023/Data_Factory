"""
Definizioni cromatiche unificate, formattatori numerici localizzati e classe base ChartBase per Data Factory OS.
"""

import io
import json
import base64
import threading
from functools import lru_cache
from pathlib import Path
from typing import Dict, Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


_TOKENS_PATH = Path(__file__).resolve().parent.parent / "contracts" / "design_tokens.json"

_DEFAULT_TOKENS: Dict[str, Any] = {
    "version": "1.0.0",
    "colors": {
        "navy_primary": "#00205B",
        "navy_secondary": "#1E3A8A",
        "cobalt_mid": "#2563EB",
        "amber_accent": "#D97706",
        "crimson_alert": "#BE123C",
        "slate_muted": "#64748B",
        "slate_light": "#94A3B8",
        "grid_subtle": "#E2E8F0",
        "grid_faint": "#F1F5F9",
        "text_ink": "#0F172A",
        "text_body": "#1E293B",
        "text_secondary": "#334155",
        "bg_subtle": "#F8FAFC",
        "bg_strip": "#FAFCFE",
    },
    "typography": {
        "heading_font": "EB Garamond",
        "body_font": "Inter",
        "title_size_pt": 21.0,
        "section_header_size_pt": 14.0,
        "subsection_header_size_pt": 11.5,
        "body_size_pt": 10.0,
        "body_line_height": 1.42,
        "table_size_pt": 8.8,
        "chart_base_size_pt": 9.5,
    },
    "layout": {
        "page_size": "A4",
        "margin_top_mm": 16,
        "margin_bottom_mm": 16,
        "margin_left_mm": 18,
        "margin_right_mm": 18,
        "table_max_cols": 6,
        "chart_max_height_mm": 72,
        "dpi_raster": 300,
    },
}


@lru_cache(maxsize=1)
def get_design_tokens() -> Dict[str, Any]:
    """Carica i token visivi condivisi tra Python, R Markdown e Quarto con fallback deterministico."""
    if _TOKENS_PATH.exists():
        try:
            loaded = json.loads(_TOKENS_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "colors" in loaded:
                return loaded
        except (OSError, json.JSONDecodeError):
            pass
    return _DEFAULT_TOKENS


_TOKENS = get_design_tokens()
_COLORS = _TOKENS["colors"]

COLOR_NAVY_PRIMARY = _COLORS["navy_primary"]
COLOR_NAVY_SECONDARY = _COLORS["navy_secondary"]
COLOR_COBALT_MID = _COLORS["cobalt_mid"]
COLOR_SLATE_MUTED = _COLORS["slate_muted"]
COLOR_SLATE_LIGHT = _COLORS["slate_light"]
COLOR_ALERT_CRIMSON = _COLORS["crimson_alert"]
COLOR_AMBER_ACCENT = _COLORS["amber_accent"]
COLOR_GRID = _COLORS["grid_faint"]
COLOR_GRID_SUBTLE = _COLORS["grid_subtle"]
COLOR_TEXT_INK = _COLORS["text_ink"]
COLOR_TEXT_BODY = _COLORS["text_body"]
COLOR_TEXT_SECONDARY = _COLORS["text_secondary"]
COLOR_BG_SUBTLE = _COLORS["bg_subtle"]
COLOR_BG_STRIP = _COLORS["bg_strip"]


def format_localized_num(num: float, decimals: int = 1, lang: str = "it") -> str:
    """Formatta il numero secondo il separatore locale (IT europeo vs EN anglosassone)."""
    if pd.isna(num):
        return "N/A"
    formatted = f"{num:,.{decimals}f}" if decimals > 0 else f"{num:,.0f}"
    if (lang or "it").lower().strip() == "it":
        return formatted.replace(",", "X").replace(".", ",").replace("X", ".")
    return formatted


def to_euro_num(num: float, decimals: int = 1) -> str:
    """Converte un numero in formato europeo: punto per migliaia, virgola per decimali."""
    return format_localized_num(num, decimals=decimals, lang="it")


def format_metric_val(val: float, unit: str = "", lang: str = "it") -> str:
    """
    Formatta i valori numerici rispettando il locale attivo (IT o EN) e compattando le scale aggregate.
    """
    if pd.isna(val):
        return "N/A"

    prefix = f"{unit} " if unit in ["€", "$"] else ""
    if unit in ["€", "$", ""]:
        suffix = ""
    elif unit.startswith("%"):
        suffix = unit
    else:
        suffix = f" {unit}"
    abs_v = abs(val)

    if unit == "MW" and abs_v >= 1000:
        return f"{format_localized_num(val / 1000, 1, lang=lang)} GW"
    elif unit in ["€", "$"] and abs_v >= 1_000_000:
        return f"{prefix}{format_localized_num(val / 1_000_000, 2, lang=lang)} M"
    elif unit in ["€", "$"] and abs_v >= 1_000:
        return f"{prefix}{format_localized_num(val / 1_000, 1, lang=lang)} k"
    elif abs_v >= 1_000:
        return f"{prefix}{format_localized_num(val, 0, lang=lang)}{suffix}"
    elif abs_v >= 1:
        return f"{prefix}{format_localized_num(val, 1, lang=lang)}{suffix}"
    else:
        return f"{prefix}{format_localized_num(val, 2, lang=lang)}{suffix}"


class ChartBase:
    _svg_tls = threading.local()

    def __init__(self):
        sns.set_theme(style="white")
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Segoe UI", "DejaVu Sans", "Liberation Sans", "Arial"],
            "svg.fonttype": "path",
            "svg.hashsalt": "data-factory-os",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.titlecolor": COLOR_NAVY_PRIMARY,
            "axes.labelsize": 8.5,
            "axes.labelcolor": COLOR_TEXT_SECONDARY,
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "grid.color": COLOR_GRID_SUBTLE,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "figure.titlesize": 11.5,
            "figure.titleweight": "bold",
        })
        for name in dir(self):
            if name.startswith("plot_") and callable(getattr(self, name)):
                setattr(self, name, self._with_vector_export(getattr(self, name)))

    @staticmethod
    def _with_vector_export(func):
        """Aggiunge a ogni risultato grafico la versione vettoriale SVG (testo e Base64) accanto al PNG."""
        def wrapper(*args, **kwargs):
            ChartBase._svg_tls.last_svg = None
            res = func(*args, **kwargs)
            svg = getattr(ChartBase._svg_tls, "last_svg", None)
            if isinstance(res, dict) and svg:
                res["svg"] = svg
                res["svg_b64"] = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
            return res
        wrapper.__name__ = getattr(func, "__name__", "plot")
        wrapper.__doc__ = getattr(func, "__doc__", None)
        return wrapper

    @staticmethod
    def _fig_to_base64(fig: plt.Figure) -> str:
        """Converte la figura in PNG ad alta risoluzione e conserva la copia SVG per l'impaginazione vettoriale."""
        svg_buf = io.StringIO()
        fig.savefig(svg_buf, format="svg", bbox_inches="tight", facecolor="white")
        ChartBase._svg_tls.last_svg = svg_buf.getvalue()
        buf = io.BytesIO()
        raster_dpi = int(get_design_tokens().get("layout", {}).get("dpi_raster", 300))
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=raster_dpi, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
