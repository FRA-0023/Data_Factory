"""
Tassonomia Economica & Risoluzione Semantica degli Schemi — Data Factory OS
Classifica ogni colonna di un dataset in un Ruolo Economico Funzionale astratto:
- ENTITY_ID
- TIME_INDEX
- MONETARY_FLOW
- VOLUME_EXPOSURE
- ECONOMIC_RATIO
- RISK_TARGET
- CATEGORICAL_SEGMENT
- METADATA_OR_NOISE

Opera su tre livelli:
1. Introspezione data-first deterministica sul contenuto dei dati (valori, formati, tipi).
2. Semantic Ledger locale persistente (cache zero-token).
3. LLM Zero-Code Semantic Classifier (fallback per colonne opache o ambigue).
"""

import re
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Set

import numpy as np
import pandas as pd

from worker.contracts import EconomicRole, ColumnRoleAssignment, EconomicSchemaMapping

logger = logging.getLogger("data_factory.taxonomy")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class SemanticLedger:
    """
    Memoria semantica persistente della Data Factory.
    Conserva e indicizza le corrispondenze colonna -> ruolo economico
    per azzerare la latenza e il consumo di token sulle ingestion ricorrenti.
    """

    def __init__(self, ledger_path: Optional[Path] = None):
        if ledger_path is None:
            self.ledger_path = Path.cwd() / "results" / "semantic_ledger.json"
        else:
            self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, str] = self._load()

    def _load(self) -> Dict[str, str]:
        if self.ledger_path.exists():
            try:
                return json.loads(self.ledger_path.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning(f"Impossibile leggere il Semantic Ledger ({e}). Inizializzazione vuota.")
                return {}
        return {}

    def get(self, col_name: str) -> Optional[EconomicRole]:
        norm = self._normalize_name(col_name)
        role_str = self._cache.get(norm)
        if role_str:
            try:
                return EconomicRole(role_str)
            except ValueError:
                return None
        return None

    def store(self, col_name: str, role: EconomicRole):
        norm = self._normalize_name(col_name)
        self._cache[norm] = role.value
        self._persist()

    def store_batch(self, mapping: Dict[str, EconomicRole]):
        for col, role in mapping.items():
            self._cache[self._normalize_name(col)] = role.value
        self._persist()

    def _persist(self):
        try:
            self.ledger_path.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Errore nel salvataggio del Semantic Ledger: {e}")

    @staticmethod
    def _normalize_name(name: str) -> str:
        return re.sub(r"[^\w]", "_", str(name).lower().strip()).strip("_")


class SemanticSchemaMapper:
    """
    Risolutore semantico che assegna ruoli economici funzionali alle colonne
    di qualsiasi dataset economico, indipendentemente dalle intestazioni originali.
    """

    TEMPORAL_PATTERNS = [
        r"^\d{4}[-/]\d{2}[-/]\d{2}",       # ISO / Date: 2026-09-04 o 2026/09/04
        r"^\d{2}[-/]\d{2}[-/]\d{4}",       # European / US: 04/09/2026
        r"^\d{4}$",                         # Year alone: 2026
        r"^\d{4}q[1-4]$",                   # Quarter: 2026Q3
        r"^[1-4]q\d{4}$"
    ]

    MONETARY_KEYWORDS = {
        "revenue", "revenues", "sales", "fatturato", "ricavi", "ricavo", "cost", "costs",
        "costo", "costi", "price", "prezzo", "spend", "spesa", "debt", "debito", "income",
        "reddito", "margin", "margine", "profit", "profitto", "ebitda", "valore", "importo",
        "eur", "usd", "gdp", "pil", "wage", "salario"
    }

    VOLUME_KEYWORDS = {
        "quantity", "quantita", "volume", "volumi", "units", "unita", "hours", "ore",
        "tickets", "ticket", "calls", "chiamate", "capacity", "capacita", "mw", "mwh",
        "kw", "kwh", "orders", "ordini", "headcount", "dipendenti", "clicks", "visite"
    }

    RATIO_KEYWORDS = {
        "rate", "tasso", "pct", "percent", "percentage", "quota", "share", "ratio", "rapporto",
        "cpi", "inflation", "inflazione", "yield", "rendimento", "spread", "growth", "crescita",
        "score", "punteggio", "index", "indice", "discount", "sconto"
    }

    TARGET_RISK_KEYWORDS = {
        "churn", "abbandono", "default", "insolvenza", "status", "target", "risk", "rischio",
        "fraud", "frode", "failure", "guasto", "bad", "y", "is_fault", "is_churn", "delinquent"
    }

    ENTITY_KEYWORDS = {
        "id", "code", "codice", "iso", "isin", "ticker", "customer", "cliente", "account",
        "company", "azienda", "entity", "entita", "country", "paese", "state", "stato", "user", "utente"
    }

    def __init__(self, ledger: Optional[SemanticLedger] = None):
        self.ledger = ledger or SemanticLedger()

    def map_dataframe(
        self,
        df: pd.DataFrame,
        sample_rows: int = 200,
        enable_ledger: bool = True,
        llm_classifier_fn: Optional[Any] = None
    ) -> EconomicSchemaMapping:
        """
        Mappa tutte le colonne del DataFrame su EconomicRole.
        Esegue:
        1. Query al SemanticLedger (se abilitato).
        2. Introspezione deterministica data-first sui valori.
        3. LLM Zero-Code Classifier fallback se rimangono feature ambigue.
        """
        assignments: Dict[str, ColumnRoleAssignment] = {}
        unresolved_cols: List[str] = []

        total_rows = len(df)
        sample = df.head(sample_rows)

        for col in df.columns:
            series = sample[col]

            # 1. Controllo Semantic Ledger
            if enable_ledger:
                cached_role = self.ledger.get(col)
                if cached_role:
                    assignments[col] = ColumnRoleAssignment(
                        column=col,
                        role=cached_role,
                        confidence=0.95,
                        source="semantic_ledger",
                        detected_type=str(series.dtype),
                        sample_values=[str(v) for v in series.dropna().head(3).tolist()]
                    )
                    continue

            # 2. Introspezione Deterministica Data-First
            role, conf, detected_type = self._introspect_column(col, series, total_rows)
            sample_vals = [str(v) for v in series.dropna().head(3).tolist()]

            if conf >= 0.70:
                assignments[col] = ColumnRoleAssignment(
                    column=col,
                    role=role,
                    confidence=conf,
                    source="data_introspection",
                    detected_type=detected_type,
                    sample_values=sample_vals
                )
                if enable_ledger and conf >= 0.85:
                    self.ledger.store(col, role)
            else:
                unresolved_cols.append(col)

        # 3. Fallback LLM Zero-Code per colonne con confidenza bassa
        if unresolved_cols and llm_classifier_fn is not None:
            try:
                llm_mappings = llm_classifier_fn(df[unresolved_cols].head(3))
                for col in unresolved_cols:
                    if col in llm_mappings:
                        assigned_role = llm_mappings[col]
                        assignments[col] = ColumnRoleAssignment(
                            column=col,
                            role=assigned_role,
                            confidence=0.85,
                            source="llm_classifier",
                            detected_type=str(df[col].dtype),
                            sample_values=[str(v) for v in df[col].dropna().head(3).tolist()]
                        )
                        if enable_ledger:
                            self.ledger.store(col, assigned_role)
            except Exception as e:
                logger.warning(f"Errore nel fallback LLM Classifier: {e}. Fallback su euristiche conservative.")

        # Per eventuali colonne rimaste ancora non assegnate, assegna fallback conservativo
        for col in df.columns:
            if col not in assignments:
                role, conf, detected_type = self._introspect_column(col, df[col].head(sample_rows), total_rows)
                assignments[col] = ColumnRoleAssignment(
                    column=col,
                    role=role,
                    confidence=conf,
                    source="data_introspection_fallback",
                    detected_type=detected_type,
                    sample_values=[str(v) for v in df[col].dropna().head(3).tolist()]
                )

        # Costruisce il sommario per ruolo
        roles_summary: Dict[str, List[str]] = {}
        for role_enum in EconomicRole:
            roles_summary[role_enum.value] = []
        for col, a in assignments.items():
            roles_summary[a.role.value].append(col)

        return EconomicSchemaMapping(
            assignments=assignments,
            roles_summary=roles_summary
        )

    @staticmethod
    def _matches_keyword(cl: str, keywords: Set[str]) -> bool:
        cl_norm = cl.lower().strip()
        tokens = set(re.split(r"[_\s\-]+", cl_norm))
        for kw in keywords:
            if len(kw) <= 2:
                if cl_norm == kw or kw in tokens or cl_norm.startswith(f"{kw}_") or cl_norm.endswith(f"_{kw}"):
                    return True
            else:
                if kw in cl_norm:
                    return True
        return False

    def _introspect_column(
        self,
        col_name: str,
        series: pd.Series,
        total_rows: int
    ) -> Tuple[EconomicRole, float, str]:
        """
        Analisi combinata di tipo, cardinalità, distribuzione valori e pattern per assegnare il ruolo economico.
        """
        cl = str(col_name).lower().strip()
        clean_series = series.dropna()
        n_unique = clean_series.nunique()

        # CASO 0: Costante o priva di varianza
        if n_unique <= 1 and total_rows > 5:
            return EconomicRole.METADATA_OR_NOISE, 0.90, "constant"

        # CASO 1: Data / Dimensione Temporale (Introspezione vettoriale)
        # Test 1a: Tipo già datetime
        if np.issubdtype(series.dtype, np.datetime64):
            return EconomicRole.TIME_INDEX, 1.0, "datetime64"

        # Test 1b: Pattern stringa temporale
        if clean_series.dtype == "object":
            str_vals = clean_series.astype(str).str.strip()
            date_matches = np.zeros(len(str_vals), dtype=bool)
            for pat in self.TEMPORAL_PATTERNS:
                date_matches |= str_vals.str.match(pat, na=False).values
            if date_matches.mean() >= 0.80:
                return EconomicRole.TIME_INDEX, 0.95, "date_string"

        # Test 1c: Anno come intero (es. 1800 <= x <= 2100)
        if np.issubdtype(series.dtype, np.number) and n_unique > 1:
            vals = clean_series.values
            if np.all(vals >= 1800) and np.all(vals <= 2100) and np.all(np.equal(np.mod(vals, 1), 0)):
                if any(k in cl for k in ["year", "anno", "period", "baseline", "time", "date"]) or n_unique <= 150:
                    return EconomicRole.TIME_INDEX, 0.95, "integer_year"

        # CASO 2: Target Binario di Transizione o Rischio
        if n_unique == 2:
            unique_set = set(clean_series.unique())
            is_zero_one = unique_set.issubset({0, 1, 0.0, 1.0, "0", "1", True, False, "true", "false"})
            if self._matches_keyword(cl, self.TARGET_RISK_KEYWORDS):
                return EconomicRole.RISK_TARGET, 0.95, "binary_risk_keyword"
            if is_zero_one and (cl == "y" or cl.startswith("is_") or cl.startswith("has_")):
                return EconomicRole.RISK_TARGET, 0.90, "binary_indicator"
            if is_zero_one:
                return EconomicRole.RISK_TARGET, 0.75, "binary_generic"
            return EconomicRole.CATEGORICAL_SEGMENT, 0.75, "binary_categorical"

        # CASO 3: Target Multiclasse di Rischio o Rating Ordinale
        if clean_series.dtype == "object" and 2 < n_unique <= 10:
            str_vals = set(clean_series.astype(str).str.strip().str.lower())
            if self._matches_keyword(cl, self.TARGET_RISK_KEYWORDS):
                return EconomicRole.RISK_TARGET, 0.90, "multiclass_risk"
            if str_vals.issubset({"a", "b", "c", "d", "e", "f", "aaa", "aa", "bbb", "bb", "tier 1", "tier 2", "tier 3", "tier 4"}):
                return EconomicRole.RISK_TARGET, 0.90, "ordinal_rating"

        # CASO 4: Identificativo Entità (Entity ID)
        if self._matches_keyword(cl, self.ENTITY_KEYWORDS) or cl.endswith(("_id", "_code", "_iso", "_idx", "_key")):
            if n_unique > total_rows * 0.40 or clean_series.dtype == "object":
                return EconomicRole.ENTITY_ID, 0.90, "entity_id_keyword"

        # Riconoscimento invariante di chiavi primarie ad alta cardinalità anche senza keyword
        if total_rows > 30 and (n_unique / total_rows >= 0.95):
            if clean_series.dtype == "object" or np.issubdtype(series.dtype, np.integer):
                return EconomicRole.ENTITY_ID, 0.85, "high_cardinality_id"

        # CASO 5: Categorie e Segmenti vs Testo Libero Non Strutturato
        if clean_series.dtype == "object" or clean_series.dtype.name == "category":
            if n_unique > 50:
                avg_len = clean_series.astype(str).str.len().mean()
                if avg_len > 35:
                    return EconomicRole.METADATA_OR_NOISE, 0.80, "unstructured_text"
            if n_unique <= 50:
                return EconomicRole.CATEGORICAL_SEGMENT, 0.85, "categorical_dimension"

        # CASO 6: Grandezze Numeriche Continue
        if np.issubdtype(series.dtype, np.number):
            vals = clean_series.values

            # Tassi, percentuali o indici (Economic Ratio)
            is_ratio_name = self._matches_keyword(cl, self.RATIO_KEYWORDS) or "%" in cl
            if is_ratio_name:
                return EconomicRole.ECONOMIC_RATIO, 0.90, "ratio_name"
            if np.all(vals >= 0) and np.all(vals <= 1.0) and n_unique > 10:
                return EconomicRole.ECONOMIC_RATIO, 0.85, "ratio_bounded_0_1"

            # Flussi Monetari (Monetary Flow)
            is_monetary_name = self._matches_keyword(cl, self.MONETARY_KEYWORDS)
            if is_monetary_name:
                return EconomicRole.MONETARY_FLOW, 0.95, "monetary_keyword"

            # Volumi e quantità fisiche (Volume Exposure)
            is_volume_name = self._matches_keyword(cl, self.VOLUME_KEYWORDS)
            if is_volume_name:
                return EconomicRole.VOLUME_EXPOSURE, 0.90, "volume_keyword"

            # Fallback matematico universale per colonne numeriche senza keyword
            # Garantisce che nessuna variabile continua venga scartata dalla pipeline quantitativa.
            if clean_series.dtype in ["float64", "float32"]:
                if np.mean(vals) > 50:
                    return EconomicRole.MONETARY_FLOW, 0.70, "float_continuous_large"
                return EconomicRole.ECONOMIC_RATIO, 0.65, "float_continuous_small"

            if np.issubdtype(series.dtype, np.integer):
                if np.min(vals) >= 0:
                    return EconomicRole.VOLUME_EXPOSURE, 0.70, "integer_volume"
                return EconomicRole.MONETARY_FLOW, 0.60, "integer_generic"

        # Fallback finale
        if clean_series.dtype == "object":
            return EconomicRole.CATEGORICAL_SEGMENT, 0.60, "object_fallback"
        return EconomicRole.METADATA_OR_NOISE, 0.50, "unclassified"
