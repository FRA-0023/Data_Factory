"""
Contratti base, ruoli semantici ed etichette editoriali per Data Factory OS.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

KNOWN_ACRONYMS = {
    "id": "ID",
    "kpi": "KPI",
    "gdp": "GDP",
    "pil": "PIL",
    "cpi": "CPI",
    "hhi": "HHI",
    "ebitda": "EBITDA",
    "roi": "ROI",
    "mrr": "MRR",
    "arr": "ARR",
    "ltv": "LTV",
    "clv": "CLV",
    "cac": "CAC",
    "mw": "MW",
    "mwh": "MWh",
    "kw": "kW",
    "kwh": "kWh",
    "eur": "EUR",
    "usd": "USD",
    "pct": "%",
    "iqr": "IQR",
    "vif": "VIF",
    "did": "DiD",
    "rdd": "RDD",
    "ols": "OLS",
}

ARCHETYPE_LABELS = {
    "it": {
        "macro_panel": "Dati panel macroeconomici",
        "risk_credit": "Profilo di rischio e credito",
        "micro_commercial": "Dati commerciali microeconomici",
        "operations_cost": "Efficienza operativa e costi",
        "general_economic": "Analisi economica generale",
    },
    "en": {
        "macro_panel": "Macroeconomic panel data",
        "risk_credit": "Risk and credit profiling",
        "micro_commercial": "Micro-commercial sales data",
        "operations_cost": "Operations and cost efficiency",
        "general_economic": "General economic analysis",
    },
}

ECONOMIC_TERMS_IT = {
    "revenue": "Fatturato",
    "revenues": "Fatturato",
    "sales": "Vendite",
    "spend": "Spesa",
    "spending": "Spesa",
    "cost": "Costo",
    "costs": "Costi",
    "churn": "Abbandono",
    "discount": "Sconto",
    "units": "Unità",
    "region": "Regione",
    "country": "Paese",
    "customer": "Cliente",
    "price": "Prezzo",
    "margin": "Margine",
    "profit": "Profitto",
    "debt": "Debito",
    "capacity": "Capacità",
    "energy": "Energia",
    "volume": "Volume",
    "risk": "Rischio",
    "ticket": "Ticket",
    "tickets": "Ticket",
    "campaign": "Campagna",
    "segment": "Segmento",
}


def humanize_archetype(archetype: str, lang: str = "it") -> str:
    """Restituisce la denominazione editoriale dell'archetipo economico."""
    loc_dict = ARCHETYPE_LABELS.get(lang, ARCHETYPE_LABELS["it"])
    return loc_dict.get(archetype, archetype.replace("_", " ").title())


def humanize_label(
    raw_name: Optional[str],
    custom_labels: Optional[Dict[str, str]] = None,
    lang: Optional[str] = None,
) -> str:
    """
    Converte identificatori tecnici snake_case o nomi di file in etichette editoriali leggibili,
    preservando gli acronimi economici ed eliminando estensioni di file sorgente.
    Se lang='it', traduce i termini economici canonici in italiano formale.
    """
    if not raw_name:
        return ""
    text = str(raw_name).strip()
    if custom_labels and text in custom_labels:
        return custom_labels[text]

    text = re.sub(r"\.(csv|tsv|parquet|pq|dta|xlsx|xls|feather|arrow)$", "", text, flags=re.IGNORECASE)
    text = text.replace("-checkpoint", "")

    if "_" not in text and "-" not in text:
        low = text.lower()
        if low in KNOWN_ACRONYMS:
            return KNOWN_ACRONYMS[low]
        if lang == "it" and low in ECONOMIC_TERMS_IT:
            return ECONOMIC_TERMS_IT[low]
        return text[0].upper() + text[1:] if len(text) > 1 else text.upper()

    tokens = [t for t in re.split(r"[_\-\s]+", text) if t]
    if not tokens:
        return text

    formatted: List[str] = []
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        if low in KNOWN_ACRONYMS:
            formatted.append(KNOWN_ACRONYMS[low])
        elif lang == "it" and low in ECONOMIC_TERMS_IT:
            formatted.append(ECONOMIC_TERMS_IT[low].capitalize() if idx == 0 else ECONOMIC_TERMS_IT[low].lower())
        elif idx == 0:
            formatted.append(tok.capitalize())
        else:
            formatted.append(tok.lower())
    return " ".join(formatted)


class EconomicRole(str, Enum):
    """Ruoli semantici funzionali per isolare le operazioni matematiche ammesse su ciascuna colonna."""
    ENTITY_ID = "entity_id"
    TIME_INDEX = "time_index"
    MONETARY_FLOW = "monetary_flow"
    VOLUME_EXPOSURE = "volume_exposure"
    ECONOMIC_RATIO = "economic_ratio"
    RISK_TARGET = "risk_target"
    CATEGORICAL_SEGMENT = "categorical_segment"
    METADATA_OR_NOISE = "metadata_or_noise"


class IdentificationRegime(str, Enum):
    """Regime di identificazione statistica che governa il lessico ammesso nel deliverable."""
    DESCRIPTIVE_ASSOCIATIVE = "descriptive_associative"
    QUASI_EXPERIMENTAL = "quasi_experimental_identified"


class ColumnRoleAssignment(BaseModel):
    column: str
    role: EconomicRole
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = Field(default="data_introspection", description="data_introspection, semantic_ledger, or llm_classifier")
    detected_type: Optional[str] = None
    sample_values: List[str] = Field(default_factory=list)
    human_label: Optional[str] = None


class EconomicSchemaMapping(BaseModel):
    assignments: Dict[str, ColumnRoleAssignment] = Field(default_factory=dict)
    roles_summary: Dict[str, List[str]] = Field(default_factory=dict)

    def get_columns_by_role(self, role: EconomicRole) -> List[str]:
        return [col for col, a in self.assignments.items() if a.role == role]

    @property
    def time_col(self) -> Optional[str]:
        cols = self.get_columns_by_role(EconomicRole.TIME_INDEX)
        return cols[0] if cols else None

    @property
    def target_col(self) -> Optional[str]:
        cols = self.get_columns_by_role(EconomicRole.RISK_TARGET)
        return cols[0] if cols else None

    @property
    def entity_col(self) -> Optional[str]:
        cols = self.get_columns_by_role(EconomicRole.ENTITY_ID)
        return cols[0] if cols else None

    @property
    def primary_monetary_col(self) -> Optional[str]:
        cols = self.get_columns_by_role(EconomicRole.MONETARY_FLOW)
        return cols[0] if cols else None

    @property
    def primary_volume_col(self) -> Optional[str]:
        cols = self.get_columns_by_role(EconomicRole.VOLUME_EXPOSURE)
        return cols[0] if cols else None
