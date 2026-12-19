"""Test di convergenza visiva, tipografica e contrattuale tra Python, R Markdown e Quarto."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from worker.charts import (
    COLOR_ALERT_CRIMSON,
    COLOR_AMBER_ACCENT,
    COLOR_NAVY_PRIMARY,
    COLOR_NAVY_SECONDARY,
    COLOR_SLATE_MUTED,
    format_localized_num,
    get_design_tokens,
)
from worker.contracts import (
    DeliverableSection,
    DeliverableSpec,
    DynamicKPIItem,
    EconometricExhibitPlan,
    TableSpec,
)
from worker.econometric_engine import EconometricEngine
from worker.quality_gate import verify_rmd_provenance
from worker.reader import load_dataset_memory_safe
from worker.reporting.html_template import build_mckinsey_html, spec_to_narrative_html
from worker.reporting.quarto_bridge import (
    build_brand_yaml_content,
    compile_r_deliverable,
    export_r_deliverable_context,
    find_rscript,
)
from worker.reporting.reporter import ExecutiveReporter
from worker.taxonomy import SemanticSchemaMapper


ROOT_DIR = Path(__file__).resolve().parent.parent


def _compute_sample_dossier():
    dataset_path = ROOT_DIR / "data" / "sample_sales.csv"
    df, _, _ = load_dataset_memory_safe(dataset_path)
    mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
    return EconometricEngine.compute_dossier(df, mapping, dataset_name=dataset_path.stem, lang="en")


def test_design_tokens_and_python_theme_parity():
    tokens = get_design_tokens()
    colors = tokens["colors"]
    assert COLOR_NAVY_PRIMARY == colors["navy_primary"] == "#00205B"
    assert COLOR_NAVY_SECONDARY == colors["navy_secondary"] == "#1E3A8A"
    assert COLOR_AMBER_ACCENT == colors["amber_accent"] == "#D97706"
    assert COLOR_ALERT_CRIMSON == colors["crimson_alert"] == "#BE123C"
    assert COLOR_SLATE_MUTED == colors["slate_muted"] == "#64748B"

    assert format_localized_num(1820.5, decimals=1, lang="it") == "1.820,5"
    assert format_localized_num(1820.5, decimals=1, lang="en") == "1,820.5"


def test_html_template_booktabs_margins_and_toc():
    spec = DeliverableSpec(
        title="Analisi multipagina di portafoglio",
        lang="it",
        show_toc=True,
        sections=[
            DeliverableSection(
                heading="Sintesi Operativa",
                paragraphs=["Il margine mediano si mantiene stabile nel campione osservato."],
                table=TableSpec(
                    caption="Riepilogo per canale",
                    headers=["Canale", "Valore"],
                    rows=[["Enterprise", "1.250"]],
                ),
            ),
            DeliverableSection(
                heading="Distribuzione Territoriale",
                paragraphs=["La concentrazione resta elevata nei distretti primari."],
            ),
        ],
    )
    placed: set[int] = set()
    narrative = spec_to_narrative_html(spec, exhibits=None, placed_out=placed)
    assert 'id="sec-1"' in narrative
    assert 'id="sec-2"' in narrative

    html = build_mckinsey_html(
        title=spec.title,
        kpis=[{"label": "Ricavi", "sub": "Mediana", "val": "1.250 €"}],
        narrative_html=narrative,
        exhibits=[],
        author=spec.author,
        lang=spec.lang,
        show_toc=True,
        toc_items=[s.heading for s in spec.sections],
    )
    assert "margin: 16mm 18mm 16mm 18mm;" in html
    assert "border-collapse: collapse;" in html
    assert 'class="toc-box"' in html
    assert "Indice dei Contenuti" in html
    # Nessuna intestazione di sezione figure vuota quando gli exhibit sono assenti o tutti inline
    assert "Evidenze grafiche e analisi dei driver" not in html


def test_inline_exhibits_placed_without_duplication(tmp_path: Path):
    spec = DeliverableSpec(
        title="Report con figure ancorate",
        lang="it",
        show_toc=True,
        kpis=[DynamicKPIItem(label="Ricavi", sub="Mediana", value="1.820 €")],
        exhibits=[
            EconometricExhibitPlan(
                type="category_ranking",
                cat_col="region",
                metric_col="revenue",
                title="Distribuzione per regione",
                takeaway="Il segmento primario guida il portafoglio.",
            ),
            EconometricExhibitPlan(
                type="skewness_distribution",
                metric_col="revenue",
                title="Asimmetria dei ricavi",
                takeaway="La coda destra supera la mediana.",
            ),
        ],
        sections=[
            DeliverableSection(
                heading="Analisi Regionale",
                paragraphs=["La distribuzione per area geografica emerge in Figura 1."],
                exhibit_refs=[1],
            ),
            DeliverableSection(
                heading="Coda Distributiva",
                paragraphs=["La dispersione complessiva appare in Figura 2."],
                exhibit_refs=[2],
            ),
        ],
    )
    reporter = ExecutiveReporter(output_dir=tmp_path)
    out = reporter.render_deliverable_spec(ROOT_DIR / "data" / "sample_sales.csv", spec)
    assert out["pdf"] is not None and out["pdf"].exists()
    assert out["pdf"].stat().st_size > 10000


def test_brand_yaml_matches_design_tokens_and_rmd_passes_provenance():
    brand_text = (ROOT_DIR / "templates" / "_brand.yml").read_text(encoding="utf-8")
    assert brand_text.strip() == build_brand_yaml_content().strip()

    prov = verify_rmd_provenance(ROOT_DIR / "templates" / "report_extended.Rmd")
    assert prov["passed"] is True, f"Violazioni provenance in report_extended.Rmd: {prov['issues']}"


def test_r_invariants_and_helpers_consume_dossier(tmp_path: Path):
    rscript = find_rscript()
    if rscript is None:
        pytest.skip("Rscript non installato nell'ambiente corrente")

    dossier = _compute_sample_dossier()
    ctx = export_r_deliverable_context(dossier, tmp_path)
    assert ctx["dossier"].exists()
    assert ctx["tokens"].exists()

    tokens = get_design_tokens()
    check_script = tmp_path / "verify_r_bridge.R"
    check_script.write_text(
        f"""
source({json.dumps(str(ROOT_DIR / "templates" / "r_report_helpers.R"))})
stopifnot(COL_EXECUTIVE_NAVY == {json.dumps(tokens["colors"]["navy_primary"])})
stopifnot(COL_EXECUTIVE_BLUE == {json.dumps(tokens["colors"]["navy_secondary"])})
stopifnot(COL_EXECUTIVE_AMBER == {json.dumps(tokens["colors"]["amber_accent"])})
stopifnot(COL_EXECUTIVE_ORANGE == {json.dumps(tokens["colors"]["amber_accent"])})
stopifnot(COL_EXECUTIVE_CRIMSON == {json.dumps(tokens["colors"]["crimson_alert"])})
stopifnot(COL_EXECUTIVE_SLATE == {json.dumps(tokens["colors"]["slate_muted"])})
stopifnot(format_counts_comma(12500) == "12,500")
stopifnot(format_counts_locale(12500, lang = "it") == "12.500")
stopifnot(format_counts_locale(12500, lang = "en") == "12,500")
d <- load_factory_dossier({json.dumps(str(ctx["dossier"]))})
kpis <- extract_kpi_table(d, lang = "en")
stopifnot(nrow(kpis) >= 1)
p <- plot_univariate_skewness_r(d, lang = "en")
stopifnot(inherits(p, "ggplot"))
cat("R_BRIDGE_OK\\n")
""",
        encoding="utf-8",
    )
    proc = subprocess.run([str(rscript), str(check_script)], cwd=str(ROOT_DIR), capture_output=True, text=True)
    assert proc.returncode == 0, f"Errore esecuzione R: {proc.stderr}"
    assert "R_BRIDGE_OK" in proc.stdout


def test_r_markdown_pdf_compilation_end_to_end(tmp_path: Path):
    rscript = find_rscript()
    if rscript is None:
        pytest.skip("Rscript non installato nell'ambiente corrente")

    probe = subprocess.run(
        [
            str(rscript),
            "-e",
            "cat(rmarkdown::pandoc_available() && requireNamespace('tinytex', quietly=TRUE) && tinytex::is_tinytex())",
        ],
        capture_output=True,
        text=True,
    )
    if "TRUE" not in probe.stdout:
        pytest.skip("Pandoc o TinyTeX non completi per la compilazione PDF LaTeX")

    dossier = _compute_sample_dossier()
    ctx = export_r_deliverable_context(dossier, tmp_path)
    res = compile_r_deliverable(
        template_path=ROOT_DIR / "templates" / "report_extended.Rmd",
        output_dir=tmp_path,
        output_file="extended_r_test.pdf",
        params={
            "report_title": "Sample Sales Econometric Dossier",
            "author": "Test Analyst",
            "author_role": "Senior ML Engineer",
            "dossier_path": str(ctx["dossier"]),
            "attrition_path": "",
            "lang": "en",
        },
        engine="rmarkdown",
    )
    assert res["status"] == "ok", f"Compilazione R Markdown fallita: {res.get('stderr')}"
    pdf_out = Path(res["output_path"])
    assert pdf_out.exists() and pdf_out.stat().st_size > 10000


def test_docs_math_has_no_hash_and_author_is_configurable(monkeypatch):
    import re
    from fastapi.testclient import TestClient
    from worker.api import app

    for doc_rel in (
        "docs/ECONOMETRIC_SPECIFICATIONS.md",
        "docs/it/CALCOLI_ECONOMETRICI_E_BACKEND_GUIDE.md",
    ):
        doc_path = ROOT_DIR / doc_rel
        if not doc_path.exists():
            continue
        doc_text = doc_path.read_text(encoding="utf-8")
        math_blocks = re.findall(r"\$\$.*?\$\$|\$[^$\n]+\$", doc_text, flags=re.DOTALL)
        assert all("#" not in block for block in math_blocks), f"Trovato '#' in blocco matematico in {doc_rel}"

    from worker.contracts.reporting import AudienceProfile, get_audience_editorial_style
    monkeypatch.delenv("DATA_FACTORY_ORG_NAME", raising=False)
    for prof in AudienceProfile:
        default_style = get_audience_editorial_style(prof, lang="en")
        assert "data factory os" not in default_style.organization_label.lower()
        assert "data factory os" not in default_style.signature_title.lower()
        assert "data factory os" not in default_style.footer_label.lower()

    monkeypatch.setenv("DATA_FACTORY_AUTHOR", "Test Configurable Author")
    monkeypatch.setenv("DATA_FACTORY_AUTHOR_ROLE", "Lead Machine Learning Engineer")
    monkeypatch.setenv("DATA_FACTORY_ORG_NAME", "Acme Quant Lab")
    style = get_audience_editorial_style(AudienceProfile.EXECUTIVE, lang="en")
    assert "ACME QUANT LAB" in style.organization_label
    assert "Acme Quant Lab" in style.footer_label
    assert "name: Acme Quant Lab" in build_brand_yaml_content()
    client = TestClient(app)
    ui_html = client.get("/").text
    assert 'value="Test Configurable Author"' in ui_html
    assert 'value="Lead Machine Learning Engineer"' in ui_html

    res = client.post(
        "/api/v1/analyze-sync",
        json={
            "csv_path": "data/sample_sales.csv",
            "objective": "Identify discount leakage and margin churn drivers",
            "author": "Custom API Author",
            "author_role": "Senior Quantitative Data Analyst",
            "lang": "en",
            "dry_run": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["author"] == "Custom API Author"
    assert data["author_role"] == "Senior Quantitative Data Analyst"
    audit_payload = json.loads(Path(data["audit_path"]).read_text(encoding="utf-8"))
    assert audit_payload["author"] == "Custom API Author"
