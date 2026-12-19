"""
Contratti tipizzati per il Facts Manifest: Ground Truth Registry gerarchico e indicizzato
per modello e caso d'uso per ancorare deterministicamente la prosa generata dall'AI.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CoefficientFact(BaseModel):
    """Grandezze numeriche certificate per un singolo regressore/parametro."""
    term: str = Field(..., description="Nome del regressore o interazione (es. treatment_flag)")
    beta_raw: float = Field(..., description="Coefficiente di regressione stimato")
    se: Optional[float] = Field(None, description="Errore standard (cluster-robust)")
    t_stat: Optional[float] = Field(None, description="Statistica t di Student")
    p_value: Optional[float] = Field(None, description="P-value del test bidirezionale")
    ci_95: Optional[List[float]] = Field(None, description="Intervallo di confidenza al 95% [low, high]")
    implied_markup_pct: Optional[str] = Field(None, description="Markup percentuale trasformato: (exp(beta) - 1) * 100 (es. +13.61%)")
    differential_pp: Optional[str] = Field(None, description="Differenziale in punti percentuali per interazioni (es. -6.04 pp)")
    is_statistically_significant: bool = Field(True, description="True se p_value < 0.05")


class ModelFactSample(BaseModel):
    """Contabilità campionaria specifica del modello."""
    nobs: int = Field(..., description="Numero di osservazioni effettive utilizzate nella stima")
    singletons_purged: int = Field(0, description="Numero di osservazioni singleton rimosse dall'algoritmo di de-meaning")
    clusters_count: Optional[Dict[str, int]] = Field(default_factory=dict, description="Cardinalità dei cluster (es. {'id_product': 108244})")
    retention_from_raw_pct: Optional[float] = Field(None, description="Percentuale rispetto al campione grezzo iniziale")


class ModelFactDiagnostics(BaseModel):
    """Metriche diagnostiche e bontà di adattamento."""
    r2: Optional[float] = Field(None, description="R-squared totale")
    within_r2: Optional[float] = Field(None, description="Within R-squared sui residui proiettati")
    adj_r2: Optional[float] = Field(None, description="Adjusted R-squared")
    f_stat: Optional[float] = Field(None, description="Statistica F complessiva")


class ModelFactSpec(BaseModel):
    """Scheda completa dei fatti empirici per una specifica regressione o analisi."""
    model_id: str = Field(..., description="Identificativo univoco (es. m1_baseline, m2_agency, m_heterogeneity)")
    label: str = Field(..., description="Descrizione canonica (es. Colonna (1): Baseline FEs)")
    context: str = Field(..., description="Ruolo econometrico e specificazione (variabile dipendente, cluster, FEs)")
    sample: ModelFactSample
    diagnostics: ModelFactDiagnostics = Field(
        default_factory=lambda: ModelFactDiagnostics(r2=None, within_r2=None, adj_r2=None, f_stat=None)
    )
    coefficients: Dict[str, CoefficientFact] = Field(default_factory=dict, description="Mappa termine -> grandezze certificate")
    sensitivity_procedures: Optional[Dict[str, Dict[str, Any]]] = Field(None, description="Esiti di sensitività associati al modello")


class FactsManifest(BaseModel):
    """
    Registry Gerarchico Tipizzato di Data Factory OS.
    Funge da unica fonte di verità numerica (Ground Truth) da iniettare nel prompt dell'LLM
    per garantire la totale coerenza tra tabelle di stima e prosa esplicativa.
    """
    project_id: str = Field(..., description="Identificativo del progetto o assignment")
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    target_variable: str = Field("price", description="Variabile obiettivo studiata")
    treatment_variable: str = Field("treatment_flag", description="Variabile di trattamento o shock focale")
    data_hygiene_summary: Dict[str, Any] = Field(default_factory=dict, description="Sintesi attrito e campione pulito")
    models: Dict[str, ModelFactSpec] = Field(default_factory=dict, description="Modelli stimati indicizzati per model_id")

    def get_coefficient(self, model_id: str, term: str) -> Optional[CoefficientFact]:
        """Recupera in modo sicuro e non ambiguo i fatti di un regressore in uno specifico modello."""
        m = self.models.get(model_id)
        if not m:
            return None
        return m.coefficients.get(term)

    def get_markup(self, model_id: str, term: str) -> Optional[str]:
        """Restituisce il markup percentuale già calcolato (es. +13.61%), azzerando il rischio di confondere beta e percentuale."""
        c = self.get_coefficient(model_id, term)
        return c.implied_markup_pct if c else None

    def export_json(self, output_path: str | Path) -> Path:
        """Serializza il manifest su disco in formato JSON formattato."""
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> FactsManifest:
        """Carica e valida un manifest da disco."""
        p = Path(path)
        return cls.model_validate_json(p.read_text(encoding="utf-8"))
