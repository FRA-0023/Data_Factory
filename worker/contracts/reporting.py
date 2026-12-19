"""
Contratti tipizzati per la generazione e validazione di deliverable esecutivi, scientifici e tecnici.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Literal, Optional
from pydantic import BaseModel, Field

from worker.contracts.base import IdentificationRegime
from worker.contracts.dossier import DynamicKPIItem
from worker.contracts.exhibits import EconometricExhibitPlan
from worker.i18n import get_default_author, get_default_author_role, get_default_org_name


class AudienceProfile(str, Enum):
    ACADEMIC = "academic"
    EXECUTIVE = "executive"
    TECHNICAL_OPERATIVE = "technical_operative"
    CUSTOM = "custom"


class AnalysisObjective(str, Enum):
    DESCRIPTIVE = "descriptive"
    DIAGNOSTIC_ASSOCIATIVE = "diagnostic_associative"
    CAUSAL_INFERENCE = "causal_inference"
    PREDICTIVE_SEGMENTATION = "predictive_segmentation"


class AudienceEditorialStyle(BaseModel):
    """Specifiche editoriali, terminologiche e grafiche associate al profilo di committenza."""
    masthead_preheader: str
    classification_badge: str
    organization_label: str
    narrative_heading: str
    exhibits_heading: str
    takeaway_header: str
    signature_title: str
    signature_role: str
    signature_credentials: str
    footer_label: str
    forbidden_terms: List[str] = Field(default_factory=list)
    show_roadmap: bool = True
    show_methodology_box: bool = True


def get_audience_editorial_style(
    profile: AudienceProfile,
    lang: str = "it",
    custom_domain: Optional[str] = None,
    org_name: Optional[str] = None,
) -> AudienceEditorialStyle:
    """Restituisce la configurazione editoriale predefinita per il profilo di committenza e la lingua."""
    is_it = (lang == "it")
    resolved_org = (org_name or "").strip() or get_default_org_name()
    org_prefix = f"{resolved_org.upper()} • " if resolved_org else ""
    footer_suffix = f" | {resolved_org}" if resolved_org else ""
    if profile == AudienceProfile.CUSTOM:
        domain_label = (custom_domain or "").strip() or ("Dominio Personalizzato" if is_it else "Custom Domain")
        return AudienceEditorialStyle(
            masthead_preheader=f"{domain_label.upper()} • APPLIED INTELLIGENCE",
            classification_badge="ANALISI SETTORIALE DEDICATA" if is_it else "DEDICATED SECTOR ANALYSIS",
            organization_label=f"{org_prefix}{domain_label.upper()}",
            narrative_heading=f"Analisi quantitativa: {domain_label}" if is_it else f"Quantitative Analysis: {domain_label}",
            exhibits_heading="Evidenze empiriche & driver di settore" if is_it else "Empirical Evidence & Sector Drivers",
            takeaway_header="IMPLICAZIONI OPERATIVE & CONTESTO" if is_it else "OPERATIONAL IMPLICATIONS & CONTEXT",
            signature_title=f"{org_prefix}{domain_label.upper()}",
            signature_role="Analisi quantitativa & advisory settoriale" if is_it else "Quantitative Analysis & Sector Advisory",
            signature_credentials="Deterministic Engine • Domain-Calibrated Synthesis",
            footer_label=(f"Analisi riservata ({domain_label})" if is_it else f"Confidential Analysis ({domain_label})") + footer_suffix,
            forbidden_terms=[],
            show_roadmap=True,
            show_methodology_box=True,
        )
    if profile == AudienceProfile.ACADEMIC:
        return AudienceEditorialStyle(
            masthead_preheader="WORKING PAPER & APPLIED REPORT",
            classification_badge="REVISIONE SCIENTIFICA CONFIDENZIALE" if is_it else "CONFIDENTIAL SCIENTIFIC REVIEW",
            organization_label=f"{org_prefix}EMPIRICAL RESEARCH",
            narrative_heading="Strategia empirica & risultati econometrici" if is_it else "Empirical Strategy & Econometric Results",
            exhibits_heading="Evidenze quantitative & diagnostica di specificazione" if is_it else "Quantitative Evidence & Model Diagnostics",
            takeaway_header="NOTE METODOLOGICHE & SPECIFICAZIONE" if is_it else "METHODOLOGICAL NOTES & SPECIFICATION",
            signature_title=f"{org_prefix}" + ("REVISIONE ECONOMETRICA" if is_it else "ECONOMETRIC REVIEW"),
            signature_role="Econometria applicata & causal inference" if is_it else "Applied Econometrics & Causal Inference",
            signature_credentials="Empirical Identification • Microeconometrics • Robust Diagnostics",
            footer_label=("Documento di ricerca confidenziale" if is_it else "Confidential Research Working Paper") + footer_suffix,
            forbidden_terms=[
                "upside", "quick win", "opportunità di business", "roadmap strategica",
                "leva operativa immediata", "roi esponenziale", "scalabilità immediata",
                "business opportunity", "strategic roadmap", "immediate operational lever", "exponential roi",
            ],
            show_roadmap=False,
            show_methodology_box=True,
        )
    elif profile == AudienceProfile.TECHNICAL_OPERATIVE:
        return AudienceEditorialStyle(
            masthead_preheader="DATA INTEGRITY & STATISTICAL AUDIT",
            classification_badge="VERIFICA TECNICA INTERNA" if is_it else "INTERNAL TECHNICAL AUDIT",
            organization_label=f"{org_prefix}COMPUTATIONAL AUDIT",
            narrative_heading="Audit di igiene, stabilità & attrito campionario" if is_it else "Data Hygiene, Stability & Sample Attrition Audit",
            exhibits_heading="Diagnostica tecnica & verifiche di distribuzione" if is_it else "Technical Diagnostics & Distributional Checks",
            takeaway_header="DIAGNOSTICA TECNICA & REPLICABILITÀ" if is_it else "TECHNICAL DIAGNOSTICS & REPRODUCIBILITY",
            signature_title=f"{org_prefix}" + ("AUDIT DI CONFORMITÀ DATI" if is_it else "DATA COMPLIANCE AUDIT"),
            signature_role="Data engineering & pipeline architecture" if is_it else "Data Engineering & Pipeline Architecture",
            signature_credentials="Deterministic ODCS Pipeline • Polars Engine • Cryptographic Verification",
            footer_label=("Documento tecnico di audit interno" if is_it else "Internal Technical Audit Document") + footer_suffix,
            forbidden_terms=[
                "sinergia di business", "visione d'insieme", "leva di posizionamento", "disruption",
                "business synergy", "big picture vision", "positioning lever", "market disruption",
            ],
            show_roadmap=False,
            show_methodology_box=True,
        )
    # Default: EXECUTIVE
    return AudienceEditorialStyle(
        masthead_preheader="STRATEGIC DECISION MEMO",
        classification_badge="RISERVATO ALLA DIREZIONE" if is_it else "CONFIDENTIAL • EXECUTIVE EYES ONLY",
        organization_label=f"{org_prefix}QUANTITATIVE ADVISORY",
        narrative_heading="Diagnosi di portafoglio ed evidenze empiriche" if is_it else "Portfolio Diagnosis & Empirical Findings",
        exhibits_heading="Evidenze grafiche e analisi dei driver" if is_it else "Visual Evidence & Driver Breakdown",
        takeaway_header="IMPLICAZIONE STRATEGICA • DECISION IMPACT" if is_it else "STRATEGIC IMPLICATION • DECISION IMPACT",
        signature_title=f"{org_prefix}" + ("CONVALIDA DECISIONALE" if is_it else "DECISION SIGN-OFF"),
        signature_role="Direzione strategica & quantitative advisory" if is_it else "Strategic Management & Quantitative Advisory",
        signature_credentials="Decision Sciences • Causal Inference • Antifragile Strategy",
        footer_label=("Documento riservato alla direzione" if is_it else "Confidential Executive Memo") + footer_suffix,
        forbidden_terms=[
            "inversione matriciale", "kernel triangolare", "stimatore non parametrico",
            "matrix inversion", "triangular kernel", "non-parametric estimator",
        ],
        show_roadmap=True,
        show_methodology_box=True,
    )


class TableSpec(BaseModel):
    """Specifica tabellare soggetta al vincolo massimo di 6 colonne nei PDF portrait."""
    caption: str = ""
    headers: List[str]
    rows: List[List[str]]
    note: Optional[str] = None


class DeliverableSection(BaseModel):
    heading: str
    paragraphs: List[str] = Field(default_factory=list, description="Paragrafi di prosa continua organica")
    table: Optional[TableSpec] = None
    exhibit_refs: List[int] = Field(
        default_factory=list,
        description="Indici 1-based delle figure in DeliverableSpec.exhibits da ancorare inline in questa sezione",
    )


class RoadmapItem(BaseModel):
    lever: str = Field(description="Titolo sintetico della leva metodologica o allocativa (max 4 parole)")
    prescription: str = Field(description="Prescrizione operativa ancorata ai numeri del dossier")


class DeliverableSpec(BaseModel):
    """Contratto editoriale completo validato da QualityGate e compilato da ExecutiveReporter."""
    title: str
    preheader: Optional[str] = None
    author: str = Field(default_factory=get_default_author)
    author_role: Optional[str] = Field(
        default_factory=get_default_author_role,
        description="Titolo o ruolo professionale dell'autore (es. ML Engineer, Data Analyst)",
    )
    lang: Literal["it", "en"] = "it"
    audience_profile: AudienceProfile = AudienceProfile.EXECUTIVE
    analysis_objective: AnalysisObjective = AnalysisObjective.DIAGNOSTIC_ASSOCIATIVE
    editorial_style: Optional[AudienceEditorialStyle] = None
    identification_regime: IdentificationRegime = IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE
    kpis: List[DynamicKPIItem] = Field(default_factory=list)
    sections: List[DeliverableSection] = Field(default_factory=list)
    roadmap_heading: Optional[str] = None
    roadmap: List[RoadmapItem] = Field(default_factory=list)
    exhibits: List[EconometricExhibitPlan] = Field(default_factory=list)
    methodology_note: Optional[str] = None
    show_toc: bool = Field(
        default=False,
        description="Abilita indice navigabile delle sezioni nei documenti estesi multipagina",
    )
