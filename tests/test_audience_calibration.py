"""
Test unitari per la calibrazione contestuale dell'audience e dello scoping analitico.
"""

from __future__ import annotations


from worker.contracts import (
    AnalysisObjective,
    AudienceProfile,
    DeliverableSection,
    DeliverableSpec,
    RoadmapItem,
    get_audience_editorial_style,
)
from worker.quality_gate import verify_deliverable_spec
from worker.reporting.html_template import build_mckinsey_html, spec_to_narrative_html


def test_audience_profile_and_objective_defaults():
    spec = DeliverableSpec(title="Analisi esplorativa dei margini")
    assert spec.audience_profile == AudienceProfile.EXECUTIVE
    assert spec.analysis_objective == AnalysisObjective.DIAGNOSTIC_ASSOCIATIVE
    assert spec.editorial_style is None


def test_get_audience_editorial_style_presets():
    acad_it = get_audience_editorial_style(AudienceProfile.ACADEMIC, lang="it")
    assert acad_it.masthead_preheader == "WORKING PAPER & APPLIED REPORT"
    assert "REVISIONE SCIENTIFICA" in acad_it.classification_badge
    assert acad_it.show_roadmap is False
    assert "quick win" in acad_it.forbidden_terms

    exec_it = get_audience_editorial_style(AudienceProfile.EXECUTIVE, lang="it")
    assert exec_it.masthead_preheader == "STRATEGIC DECISION MEMO"
    assert "DIREZIONE" in exec_it.classification_badge
    assert exec_it.show_roadmap is True
    assert "inversione matriciale" in exec_it.forbidden_terms

    tech_it = get_audience_editorial_style(AudienceProfile.TECHNICAL_OPERATIVE, lang="it")
    assert tech_it.masthead_preheader == "DATA INTEGRITY & STATISTICAL AUDIT"
    assert "VERIFICA TECNICA" in tech_it.classification_badge
    assert tech_it.show_roadmap is False
    assert "sinergia di business" in tech_it.forbidden_terms

    # Presets in inglese
    acad_en = get_audience_editorial_style(AudienceProfile.ACADEMIC, lang="en")
    assert "CONFIDENTIAL SCIENTIFIC REVIEW" in acad_en.classification_badge
    assert "METHODOLOGICAL NOTES" in acad_en.takeaway_header


def test_html_template_renders_calibrated_masthead():
    kpis = [{"label": "Fatturato", "sub": "Totale", "val": "100k"}]
    exhibits = [{
        "title": "Distribuzione volumi",
        "takeaway": "Concentrazione elevata nel cluster primario",
        "chart": "dummy_b64"
    }]

    # 1. Academic render
    html_acad = build_mckinsey_html(
        title="Stima econometrica di impatto",
        kpis=kpis,
        narrative_html="<p>Testo empirico.</p>",
        exhibits=exhibits,
        author="Test Analyst",
        lang="it",
        audience_profile=AudienceProfile.ACADEMIC,
    )
    assert "WORKING PAPER" in html_acad
    assert "REVISIONE SCIENTIFICA CONFIDENZIALE" in html_acad
    assert "NOTE METODOLOGICHE" in html_acad

    # 2. Technical render
    html_tech = build_mckinsey_html(
        title="Audit pipeline contratti dati",
        kpis=kpis,
        narrative_html="<p>Testo diagnostico.</p>",
        exhibits=exhibits,
        author="Test Analyst",
        lang="it",
        audience_profile=AudienceProfile.TECHNICAL_OPERATIVE,
    )
    assert "DATA INTEGRITY" in html_tech
    assert "VERIFICA TECNICA INTERNA" in html_tech
    assert "DIAGNOSTICA TECNICA" in html_tech

    # 3. Executive render
    html_exec = build_mckinsey_html(
        title="Allocazione di capitale e margini",
        kpis=kpis,
        narrative_html="<p>Testo strategico.</p>",
        exhibits=exhibits,
        author="Test Analyst",
        lang="it",
        audience_profile=AudienceProfile.EXECUTIVE,
    )
    assert "STRATEGIC DECISION MEMO" in html_exec
    assert "RISERVATO ALLA DIREZIONE" in html_exec
    assert "IMPLICAZIONE STRATEGICA" in html_exec
    assert "DECISION IMPACT" in html_exec


def test_spec_to_narrative_html_roadmap_behavior():
    roadmap = [RoadmapItem(lever="Ribilanciamento", prescription="Allocare il 20% sul canale B")]

    # Nel profilo accademico la roadmap e soppressa
    spec_acad = DeliverableSpec(
        title="Paper empirico",
        audience_profile=AudienceProfile.ACADEMIC,
        roadmap=roadmap,
    )
    html_acad = spec_to_narrative_html(spec_acad)
    assert "roadmap-card" not in html_acad

    # Nel profilo executive la roadmap e renderizzata
    spec_exec = DeliverableSpec(
        title="Memo direzionale",
        audience_profile=AudienceProfile.EXECUTIVE,
        roadmap=roadmap,
    )
    html_exec = spec_to_narrative_html(spec_exec)
    assert "roadmap-card" in html_exec
    assert "Ribilanciamento" in html_exec


def test_quality_gate_audience_forbidden_terms():
    # Profilo accademico con termine proibito commerciale
    spec_invalid_acad = DeliverableSpec(
        title="Stima dei parametri strutturali",
        audience_profile=AudienceProfile.ACADEMIC,
        sections=[
            DeliverableSection(
                heading="Quadro operativo",
                paragraphs=["Questa misura rappresenta un quick win per la redditività immediata."],
            )
        ],
    )
    res_acad = verify_deliverable_spec(spec_invalid_acad)
    assert not res_acad["passed"]
    assert any(iss["rule"] == "audience_forbidden_term" for iss in res_acad["issues"])

    # La stessa frase nel profilo executive e lecita (quick win non fa parte dei termini proibiti per executive)
    spec_exec = DeliverableSpec(
        title="Quadro allocativo del margine",
        audience_profile=AudienceProfile.EXECUTIVE,
        sections=[
            DeliverableSection(
                heading="Quadro operativo",
                paragraphs=["Questa misura rappresenta un quick win per la redditività immediata."],
            )
        ],
    )
    res_exec = verify_deliverable_spec(spec_exec)
    assert not any(iss["rule"] == "audience_forbidden_term" for iss in res_exec["issues"])


def test_quality_gate_objective_scoping():
    # Obiettivo descrittivo con affermazione causale vietata
    spec_invalid_desc = DeliverableSpec(
        title="Statistiche descrittive di vendita",
        analysis_objective=AnalysisObjective.DESCRIPTIVE,
        sections=[
            DeliverableSection(
                heading="Analisi dei trend",
                paragraphs=["I driver causali principali determinano la crescita esponenziale del fatturato."],
            )
        ],
    )
    res_desc = verify_deliverable_spec(spec_invalid_desc)
    assert not res_desc["passed"]
    assert any(iss["rule"] == "objective_scoping_violation" for iss in res_desc["issues"])

    # Con obiettivo causale la citazione e lecita
    spec_causal = DeliverableSpec(
        title="Stima dell'effetto del trattamento",
        analysis_objective=AnalysisObjective.CAUSAL_INFERENCE,
        sections=[
            DeliverableSection(
                heading="Strategia di identificazione",
                paragraphs=["La specificazione include controlli esogeni per stimare l'effetto del trattamento medio."],
            )
        ],
    )
    res_causal = verify_deliverable_spec(spec_causal)
    assert not any(iss["rule"] == "objective_scoping_violation" for iss in res_causal["issues"])


def test_quality_gate_academic_unwanted_roadmap():
    spec_acad_with_roadmap = DeliverableSpec(
        title="Studio econometrico",
        audience_profile=AudienceProfile.ACADEMIC,
        roadmap=[RoadmapItem(lever="Allocazione", prescription="Rimodulare la spesa")],
    )
    res = verify_deliverable_spec(spec_acad_with_roadmap)
    assert not res["passed"]
    assert any(iss["rule"] == "audience_unwanted_roadmap" for iss in res["issues"])


def test_cli_verify_with_audience_override(tmp_path):
    from worker import factory_cli

    spec = DeliverableSpec(
        title="Valutazione del rendimento",
        audience_profile=AudienceProfile.EXECUTIVE,
        sections=[
            DeliverableSection(
                heading="Quadro operativo",
                paragraphs=["Questa misura rappresenta un quick win per la redditività immediata."],
            )
        ],
    )
    spec_path = tmp_path / "test_spec.json"
    spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    # In modalita default executive la verifica passa
    assert factory_cli.main(["verify", str(spec_path)]) == 0

    # Con override --audience academic il termine quick win blocca il gate
    assert factory_cli.main(["verify", str(spec_path), "--audience", "academic"]) == 1

