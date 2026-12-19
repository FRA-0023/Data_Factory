"""
Test di collaudo per FactsManifest gerarchico, AttritionLedger condizionale
e Quality Gate post-render su PDF con rilevamento del collasso tipografico e riconciliazione.
"""

from pathlib import Path
import pytest

from worker.contracts.facts_manifest import (
    CoefficientFact,
    FactsManifest,
    ModelFactDiagnostics,
    ModelFactSample,
    ModelFactSpec,
)
from worker.contracts.cleaning import AttritionLedger, AttritionStage
from worker.quality_gate import verify_pdf_output


def test_facts_manifest_hierarchy_and_lookup(tmp_path: Path):
    """Verifica che il FactsManifest indicizzi univocamente per model_id e prevenga confusioni."""
    m1 = ModelFactSpec(
        model_id="m1_baseline",
        label="Column (1): Baseline FEs",
        context="Product-by-Year and Bidders-by-Year FEs",
        sample=ModelFactSample(nobs=1407727, singletons_purged=89020),
        diagnostics=ModelFactDiagnostics(r2=0.8845),
        coefficients={
            "treatment_flag": CoefficientFact(
                term="treatment_flag",
                beta_raw=0.1489,
                se=0.0065,
                t_stat=22.84,
                p_value=0.0000,
                implied_markup_pct="+16.06%",
            )
        },
    )

    m2 = ModelFactSpec(
        model_id="m2_agency",
        label="Column (2): Full Administrative FEs",
        context="Adding Purchasing Agency-by-Year FEs",
        sample=ModelFactSample(nobs=1404627, singletons_purged=92120),
        diagnostics=ModelFactDiagnostics(r2=0.8930),
        coefficients={
            "treatment_flag": CoefficientFact(
                term="treatment_flag",
                beta_raw=0.1276,
                se=0.0052,
                t_stat=24.32,
                p_value=0.0000,
                implied_markup_pct="+13.61%",
            )
        },
    )

    manifest = FactsManifest(
        project_id="Assignment_2",
        target_variable="log_price",
        treatment_variable="treatment_flag",
        models={"m1_baseline": m1, "m2_agency": m2},
    )

    # Verifica recupero univoco per model_id
    c1 = manifest.get_coefficient("m1_baseline", "treatment_flag")
    assert c1 is not None
    assert c1.beta_raw == 0.1489
    assert c1.implied_markup_pct == "+16.06%"

    c2 = manifest.get_coefficient("m2_agency", "treatment_flag")
    assert c2 is not None
    assert c2.beta_raw == 0.1276
    assert c2.implied_markup_pct == "+13.61%"

    # Verifica serializzazione e ricaricamento
    json_path = tmp_path / "facts_manifest.json"
    manifest.export_json(json_path)
    loaded = FactsManifest.load_json(json_path)
    assert loaded.project_id == "Assignment_2"
    assert loaded.get_markup("m2_agency", "treatment_flag") == "+13.61%"


def test_attrition_ledger_conditional_identification_stage():
    """Verifica l'attivazione condizionale dello stadio di identificazione econometrica (singletons)."""
    base_stage = AttritionStage(
        stage_order=1,
        gate_name="Gate 1: Ingestion & Hygiene",
        rows_before=1496747,
        rows_after=1496747,
        rows_dropped=0,
        retained_pct=100.0,
        rationale="Campione integro",
    )
    ledger = AttritionLedger(
        contract_id="contract_test",
        raw_rows=1496747,
        final_rows=1496747,
        overall_retained_pct=100.0,
        sample_sha256="abc123sha",
        stages=[base_stage],
    )

    # Inizialmente a 1 solo stadio base
    assert len(ledger.stages) == 1
    assert ledger.overall_retained_pct == 100.0

    # Attivazione condizionale dello stadio FEs Singletons
    st2 = ledger.add_identification_stage(
        gate_name="Gate 5: Baseline FEs Singletons Removed",
        rows_after=1407727,
        rationale="Eliminazione cluster a singola osservazione",
    )

    assert len(ledger.stages) == 2
    assert st2.stage_order == 2
    assert st2.rows_dropped == 89020
    assert st2.rows_after == 1407727
    assert ledger.final_rows == 1407727
    assert ledger.overall_retained_pct == 94.05

    # Attivazione condizionale del secondo stadio FEs Agency
    st3 = ledger.add_identification_stage(
        gate_name="Gate 6: Agency FEs Singletons Removed",
        rows_after=1404627,
        rationale="Singletons addizionali da interazione agenzia-anno",
    )
    assert len(ledger.stages) == 3
    assert st3.rows_dropped == 3100
    assert ledger.final_rows == 1404627
    assert ledger.overall_retained_pct == 93.85


def test_verify_pdf_output_on_real_assignment_pdf():
    """Verifica il Quality Gate post-render sulla Technical Note compilata dell'Assignment 2."""
    target_pdf = Path("C:/Documenti/UNIMIB/Data science for Economics/Assignment 2/Technical_Note_Assignment_2.pdf")
    if not target_pdf.exists():
        pytest.skip("PDF non presente localmente per il test di integrazione")

    # Audit senza manifest
    res = verify_pdf_output(target_pdf)
    assert res["pages"] >= 9
    assert res["passed"] is True


def test_code_jargon_quality_gate_and_sanitizer():
    """Verifica il Quality Gate deterministico e il sanitizzatore sul divieto di gergo di codice."""
    from worker.quality_gate import verify_markdown_text
    from worker.reporting.text_sanitizer import strip_code_jargon

    # 1. Test di rilevamento nel Quality Gate
    jargon_text = "Selezioniamo il ritardo tramite selectADL() e stimiamo con dynlm()."
    issues = verify_markdown_text(jargon_text, where="executive_summary")
    rules_flagged = [i["rule"] for i in issues]
    assert "code_jargon" in rules_flagged

    # 2. Test di bonifica nel sanitizzatore testuale
    cleaned = strip_code_jargon("Applichiamo `selectADL()` su dati importati con `pd.read_csv()`.")
    assert "selectADL()" not in cleaned
    assert "pd.read_csv()" not in cleaned
    assert "selezione del modello ADL" in cleaned
    assert "importazione del dataset" in cleaned


def test_bureaucratic_headers_quality_gate_and_sanitizer():
    """Verifica il Quality Gate deterministico e il sanitizzatore sul divieto di etichette burocratiche e lead-in."""
    from worker.quality_gate import verify_markdown_text
    from worker.reporting.text_sanitizer import strip_bureaucratic_headers

    # 1. Test di rilevamento nel Quality Gate per formati inglesi e italiani
    bad_snippets = [
        "**Interpretation of Lag Structure Refinement (Table 3):**\nI risultati indicano convergenza.",
        "Interpretation of Table 1:\nLa stazionarietà è confermata.",
        "**Evidenza Empirica:** La mediana dei ricavi supera la media.",
        "**Azione Raccomandata:** Revisione dei coefficienti operativi.",
        "**Commento ai Dati:** La dispersione è elevata.",
        "**Synthesis of Transitory vs Permanent Uncertainty Shocks (Table 12):**",
        "**Caution on Implied Long-Run Multipliers (Table 11):**",
    ]
    for snippet in bad_snippets:
        issues = verify_markdown_text(snippet, where="section")
        rules = [i["rule"] for i in issues]
        assert "bureaucratic_header" in rules, f"Mancata intercettazione per: {snippet}"

    # Frasi ordinarie non devono essere erroneamente intercettate (zero falsi positivi)
    clean_snippet = "The interpretation of this parameter highlights long-run stability without spurious correlation."
    clean_issues = verify_markdown_text(clean_snippet, where="section")
    clean_rules = [i["rule"] for i in clean_issues]
    assert "bureaucratic_header" not in clean_rules

    # 2. Test di bonifica nel sanitizzatore testuale: rimozione linea standalone
    raw_markdown = (
        "## 2. Dinamiche di Stima\n\n"
        "**Interpretation of Lag Structure Refinement (Table 3):**\n\n"
        "Because unemployment reached the initial maximum lag boundary of 4, we evaluate a sequence.\n\n"
        "**Evidenza Empirica:** La mediana dei ricavi conferma la tesi distributiva."
    )
    sanitized = strip_bureaucratic_headers(raw_markdown)
    assert "**Interpretation of Lag Structure Refinement (Table 3):**" not in sanitized
    assert "Because unemployment reached" in sanitized
    assert "**Evidenza Empirica:**" not in sanitized
    assert "La mediana dei ricavi conferma la tesi distributiva." in sanitized


def test_p_value_formatting_and_inequality_ghost_detection():
    """Verifica |pval e il blocco deterministico di disuguaglianze p-value false nel Quality Gate."""
    import pandas as pd
    from worker.contracts import AudienceProfile, DeliverableSection, DeliverableSpec, OLSRegressionResult, RegressionCoefficient
    from worker.econometric_engine import EconometricEngine
    from worker.provenance import format_p_value, format_provenance_value, interpolate_text
    from worker.quality_gate import verify_deliverable_spec
    from worker.taxonomy import SemanticSchemaMapper

    assert format_p_value(0.0002, lang="en") == "< 0.001"
    assert format_p_value(0.0022, lang="en") == "= 0.0022"
    assert format_provenance_value(0.0022, fmt="pval", lang="it") == "= 0,0022"

    df = pd.DataFrame({
        "ip_growth": [1.0, -2.0, 0.5, 1.5, -1.0, 2.0, 0.2, -0.4, 1.1, -0.8],
        "unc": [0.1, 0.8, 0.2, 0.1, 0.6, 0.1, 0.3, 0.4, 0.2, 0.5],
        "unrate": [5.0, 5.5, 5.1, 4.9, 5.3, 4.8, 5.0, 5.2, 4.9, 5.4],
    })
    mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="macro_check", lang="en")
    dossier.ols_models = [
        OLSRegressionResult(
            dependent_var="ip_growth",
            se_type="HC1",
            n_obs=775,
            r_squared=0.56,
            adj_r_squared=0.55,
            coefficients=[
                RegressionCoefficient(
                    term="unc",
                    estimate=-277.99,
                    std_error=90.51,
                    t_stat=-3.071,
                    p_value=0.0022,
                    ci95_low=-455.39,
                    ci95_high=-100.59,
                ),
                RegressionCoefficient(
                    term="unrate",
                    estimate=-11.13,
                    std_error=2.05,
                    t_stat=-5.43,
                    p_value=0.0000,
                    ci95_low=-15.15,
                    ci95_high=-7.11,
                ),
            ],
        )
    ]

    # Caso 1: p < 0.001 associato a 'unc' deve fallire (unc ha p = 0.0022 anche se unrate ha p = 0.0000)
    bad_spec = DeliverableSpec(
        title="Uncertainty Shock Analysis",
        lang="en",
        audience_profile=AudienceProfile.ACADEMIC,
        sections=[
            DeliverableSection(
                heading="Stationary Estimates",
                paragraphs=[
                    "Contemporaneous macro uncertainty unc exerts a negative effect (beta = -277.99, HC1 p < 0.001)."
                ],
            )
        ],
    )
    bad_gate = verify_deliverable_spec(bad_spec, dossier)
    assert bad_gate["passed"] is False
    assert any(i["rule"] == "ghost_statistic" and "p < 0.001" in i["detail"] for i in bad_gate["issues"])

    # Caso 2: puntatore dinamico {{dossier...|pval}} produce '= 0.0022' e supera il Quality Gate
    good_spec = DeliverableSpec(
        title="Uncertainty Shock Analysis",
        lang="en",
        audience_profile=AudienceProfile.ACADEMIC,
        sections=[
            DeliverableSection(
                heading="Stationary Estimates",
                paragraphs=[
                    "Contemporaneous macro uncertainty unc exerts a negative effect (beta = {{dossier.ols_models[0].coefficients[unc].estimate}}, HC1 p {{dossier.ols_models[0].coefficients[unc].p_value|pval}})."
                ],
            )
        ],
    )
    resolved_txt, unres = interpolate_text(good_spec.sections[0].paragraphs[0], dossier, lang="en")
    assert not unres
    assert "HC1 p = 0.0022" in resolved_txt
    good_gate = verify_deliverable_spec(good_spec, dossier)
    assert good_gate["passed"] is True


def test_verify_pdf_output_catches_p_value_inequality_mismatch(tmp_path: Path):
    """Verifica che verify_pdf_output rilevi disuguaglianze p < 0.001 incoerenti col FactsManifest."""
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "mismatch.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Contemporaneous uncertainty unc has estimate -277.99 (HC1 p < 0.001).")
    doc.save(str(pdf_path))
    doc.close()

    manifest = FactsManifest(
        project_id="Part2",
        target_variable="g",
        treatment_variable="unc",
        models={
            "m1": ModelFactSpec(
                model_id="m1",
                label="ADL(4,2,10,2)",
                context="Full sample",
                sample=ModelFactSample(nobs=775),
                diagnostics=ModelFactDiagnostics(r2=0.56),
                coefficients={
                    "unc": CoefficientFact(
                        term="unc",
                        beta_raw=-277.99,
                        se=90.51,
                        t_stat=-3.071,
                        p_value=0.0022,
                    )
                },
            )
        },
    )

    res = verify_pdf_output(pdf_path, facts_manifest=manifest, min_bytes=100)
    assert res["passed"] is False
    assert any(i["rule"] == "p_value_inequality_mismatch" for i in res["issues"])


def test_verify_rmd_provenance_catches_hardcoded_p_inequality(tmp_path: Path):
    """Verifica che verify_rmd_provenance intercetti disuguaglianze statiche tipo 'HC1 $p < 0.001$'."""
    from worker.quality_gate import verify_rmd_provenance

    bad_rmd = tmp_path / "bad_p.Rmd"
    bad_rmd.write_text(
        "---\ntitle: Test\n---\n\n"
        "Macro uncertainty exerts a contractionary effect ($\\hat{\\beta}_{\\text{unc}} = `r round(b, 2)`$, HC1 $p < 0.001$).\n",
        encoding="utf-8",
    )
    res_bad = verify_rmd_provenance(bad_rmd, check_lexical=False)
    assert res_bad["passed"] is False
    assert any(i["rule"] == "hardcoded_parameter_in_rmd_prose" for i in res_bad["issues"])

    good_rmd = tmp_path / "good_p.Rmd"
    good_rmd.write_text(
        "---\ntitle: Test\n---\n\n"
        "Macro uncertainty exerts a contractionary effect ($\\hat{\\beta}_{\\text{unc}} = `r round(b, 2)`$, HC1 $p = `r round(pv, 4)`$).\n",
        encoding="utf-8",
    )
    res_good = verify_rmd_provenance(good_rmd, check_lexical=False)
    assert res_good["passed"] is True


def test_verbal_metric_ghost_numbers_small_p_tolerance_and_collapsed_lists(tmp_path: Path):
    """Verifica chiusura dei 4 gap anti-allucinazione: metriche verbali (RMSE around X), tolleranza su valori < 1, Rmd tau/phi e liste PDF collassate."""
    import pandas as pd
    from worker.contracts import AudienceProfile, DeliverableSection, DeliverableSpec, OLSRegressionResult, RegressionCoefficient
    from worker.econometric_engine import EconometricEngine
    from worker.quality_gate import verify_deliverable_spec, verify_pdf_output, verify_rmd_provenance
    from worker.taxonomy import SemanticSchemaMapper

    df = pd.DataFrame({
        "g": [1.2, -0.5, 2.1, 0.8, -1.1, 1.9, 0.4, -0.2, 1.5, 0.3],
        "x": [0.2, 0.5, 0.1, 0.3, 0.7, 0.2, 0.4, 0.5, 0.3, 0.4],
    })
    mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="ghost_audit", lang="en")
    dossier.ols_models = [
        OLSRegressionResult(
            dependent_var="g",
            se_type="HC1",
            n_obs=10,
            r_squared=0.42,
            adj_r_squared=0.35,
            coefficients=[
                RegressionCoefficient(
                    term="x",
                    estimate=-8.50,
                    std_error=3.75,
                    t_stat=-2.27,
                    p_value=0.0520,
                    ci95_low=-16.98,
                    ci95_high=-0.02,
                )
            ],
        )
    ]

    # 1. Frasi discorsive tipo Part 1 ('RMSEs concentrated around 6.55', 'phi_3 = 2.457', 'p = 0.012' contro 0.052) devono fallire
    ghost_spec = DeliverableSpec(
        title="Forecast Audit",
        lang="en",
        audience_profile=AudienceProfile.ACADEMIC,
        sections=[
            DeliverableSection(
                heading="Holdout Accuracy",
                paragraphs=[
                    "Specifications perform comparably, with RMSEs concentrated around 6.55 and phi_3 = 2.457 (p = 0.0120)."
                ],
            )
        ],
    )
    gate_ghost = verify_deliverable_spec(ghost_spec, dossier)
    assert gate_ghost["passed"] is False
    ghost_details = " | ".join(i["detail"] for i in gate_ghost["issues"] if i["rule"] == "ghost_statistic")
    assert "6.55" in ghost_details
    assert "2.457" in ghost_details
    assert "0.0120" in ghost_details

    # 2. Overclaim epistemico su Ljung-Box deve essere bloccato
    wn_spec = DeliverableSpec(
        title="Residual Check",
        lang="en",
        audience_profile=AudienceProfile.ACADEMIC,
        sections=[
            DeliverableSection(
                heading="Diagnostics",
                paragraphs=["The residuals are genuine white noise across all tested lags."],
            )
        ],
    )
    gate_wn = verify_deliverable_spec(wn_spec, dossier)
    assert any(i["rule"] == "causal_overclaim" for i in gate_wn["issues"])

    # 3. verify_rmd_provenance blocca RMSE verbali e statistiche LaTeX hardcoded (\tau_3, \phi_3)
    bad_part1_rmd = tmp_path / "part1_ghost.Rmd"
    bad_part1_rmd.write_text(
        "---\ntitle: Test\n---\n\n"
        "Validation yields RMSEs concentrated around 6.55 and $\\phi_3 = 2.457$.\n",
        encoding="utf-8",
    )
    rmd_res = verify_rmd_provenance(bad_part1_rmd, check_lexical=False)
    assert rmd_res["passed"] is False
    assert len([i for i in rmd_res["issues"] if i["rule"] == "hardcoded_parameter_in_rmd_prose"]) >= 2

    # 4. verify_pdf_output intercetta liste con trattini collassate da Pandoc (': - Item 1 - Item 2')
    fitz = pytest.importorskip("fitz")
    collapsed_pdf = tmp_path / "collapsed.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "The divergence occurs here: - ARMA(1,2) decays smoothly. - ARMA(3,3) oscillates.")
    doc.save(str(collapsed_pdf))
    doc.close()
    pdf_res = verify_pdf_output(collapsed_pdf, min_bytes=100)
    assert any(i["rule"] == "collapsed_list_marker" for i in pdf_res["issues"])

