"""
Inferenza unita di misura e gestione colonne temporali/indice per Data Factory OS.
"""

from pathlib import Path
from typing import Union, Tuple
import pandas as pd

TEMPORAL_AND_INDEX_KEYWORDS = {
    "year", "anno", "date", "data", "time", "timestamp", "period", "periodo",
    "quarter", "trimestre", "month", "mese", "day", "giorno", "week", "settimana",
    "index", "idx", "id", "unnamed", "code", "codice", "iso", "country_code"
}

TARGET_RISK_KEYWORDS = {
    "churn", "churn_risk", "churn_prediction", "churn_probability",
    "risk_score", "risk_prob", "prediction", "predicted", "probability", "default",
    "target", "fraud", "scaduto", "insolvente", "abbandono"
}

FINANCIAL_VALUE_KEYWORDS = {
    "spend", "revenue", "income", "cost", "price", "amount", "clv", "valore",
    "fatturato", "spesa", "margine", "profit", "ebitda", "ricavo", "volume", "capacity", "debt"
}

OPERATIONAL_FRICTION_KEYWORDS = {
    "ticket", "support", "complaint", "delay", "visit", "session", "bounce",
    "click", "discount", "attrito", "reclamo", "ritardo", "loyalty", "score", "tickets"
}

from worker.reader import (
    load_dataset_memory_safe
)

DEMOGRAPHIC_KEYWORDS = {
    "age", "eta", "gender", "sesso", "region", "regione", "area", "city", "citta",
    "state", "stato", "zip", "cap", "address", "indirizzo", "education", "titolo_studio"
}

# MEMORY GUARD: Soglia massima (100MB) per caricamento integrale in RAM
MAX_DATASET_FULL_LOAD_BYTES = 100 * 1024 * 1024
MAX_SAMPLE_ROWS_LARGE_DATASET = 100_000


def load_csv_memory_safe(
    file_path: Union[Path, str],
    max_bytes: int = MAX_DATASET_FULL_LOAD_BYTES,
    sample_rows: int = MAX_SAMPLE_ROWS_LARGE_DATASET
) -> Tuple[pd.DataFrame, bool, int]:
    """
    # Wrapper universale memory-safe per caricamento dataset.
    Supporta .csv, .tsv, .parquet, .dta, .xlsx, .feather.
    Restituisce: (df, is_sampled, total_estimated_rows)
    """
    return load_dataset_memory_safe(file_path, max_bytes=max_bytes, sample_rows=sample_rows)


def infer_unit(col_name: str) -> str:
    """Deduce l'unità di misura dal nome della colonna per garantire coerenza esecutiva."""
    if not col_name:
        return ""
    cl = col_name.lower()
    if any(k in cl for k in ["debt", "debito"]) and any(k in cl for k in ["gdp", "pil"]):
        return "% PIL"
    if any(k in cl for k in ["rate", "growth", "cpi", "inflation", "share", "quota", "tasso", "pct", "percent", "dependency", "score_0_100"]):
        return "%"
    if any(k in cl for k in ["productivity", "hour", "ora", "hourly"]):
        return "USD/h"
    if any(k in cl for k in ["revenue", "sales", "ricav", "prezzo", "fatturato", "cost", "costo", "price", "spend", "income"]):
        return "€"
    if any(k in cl for k in ["capacity", "capacit", "potenza"]):
        return "MW"
    if any(k in cl for k in ["score", "punteggio", "index"]):
        return "pt"
    return ""


def is_index_or_temporal_col(col_name: str) -> bool:
    """Verifica se una colonna è un indice, un codice identificativo o una dimensione temporale."""
    if not col_name:
        return True
    cl = col_name.lower().strip()
    if cl in TEMPORAL_AND_INDEX_KEYWORDS:
        return True
    if any(k in cl for k in ["year", "anno", "date", "data", "shock", "baseline", "period", "timestamp", "created_at", "updated_at", "datetime"]):
        return True
    if cl.endswith(("_id", "_code", "_idx", "_iso", "_year", "_date", "_at", "_time")):
        return True
    return False
