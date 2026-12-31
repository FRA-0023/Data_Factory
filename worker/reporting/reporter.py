"""
Orchestratore principale ExecutiveReporter per Data Factory OS.
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import html as html_lib
import json
import re
import uuid
from datetime import datetime
import pandas as pd
import markdown

from worker.contracts import (
    DeliverableSpec,
    EconometricDossier,
)
from worker.charts import (
    ChartToolkit,
    to_euro_num,
    COLOR_NAVY_PRIMARY,
    COLOR_ALERT_CRIMSON,
)
from worker.profiler import DataProfiler
from worker.reader import load_dataset_memory_safe
from worker.table_layout import enforce_table_column_limit_html
from worker.i18n import (
    get_locale,
    detect_language,
    get_default_author,
    get_default_author_role,
)

from worker.provenance import resolve_deliverable_spec
from worker.reporting.text_sanitizer import (
    sanitize_excessive_bold,
    italicize_in_text_citations,
    clean_corporate_slop,
    strip_code_jargon,
    strip_bureaucratic_headers,
)
from worker.reporting.pdf_compiler import find_headless_browser, compile_pdf
from worker.reporting.html_template import (
    format_kpi_box_html,
    chart_img_tag,
    build_mckinsey_html,
    spec_to_narrative_html,
)
from worker.reporting.chart_dispatcher import (
    parse_and_generate_charts,
    detect_dataset_profile,
    build_dynamic_kpis,
    build_fallback_exhibits,
)


class ExecutiveReporter:
    """
    Costruisce deliverable aziendali di standard consulenziale (McKinsey style).
    Architettura universale: impagina dinamicamente exhibit selezionati autonomamente
    dall'agente tramite ChartToolkit, con fallback integrato su profilazione dati.
    """

    # Deleghe statiche e funzioni per retrocompatibilità
    _find_headless_browser = staticmethod(find_headless_browser)
    _compile_pdf = staticmethod(compile_pdf)
    _build_mckinsey_html = staticmethod(build_mckinsey_html)
    _spec_to_narrative_html = staticmethod(spec_to_narrative_html)
    _format_kpi_box_html = staticmethod(format_kpi_box_html)
    _chart_img_tag = staticmethod(chart_img_tag)
    _detect_dataset_profile = staticmethod(detect_dataset_profile)
    _build_dynamic_kpis = staticmethod(build_dynamic_kpis)
    _clean_corporate_slop = staticmethod(clean_corporate_slop)
    _sanitize_excessive_bold = staticmethod(sanitize_excessive_bold)
    _strip_code_jargon = staticmethod(strip_code_jargon)
    _strip_bureaucratic_headers = staticmethod(strip_bureaucratic_headers)

    def _parse_and_generate_charts(
        self,
        chart_specs: List[Dict[str, Any]],
        df: pd.DataFrame,
        profile: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        return parse_and_generate_charts(self.toolkit, chart_specs, df, profile)


    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = Path(output_dir or Path.cwd() / "results").resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.toolkit = ChartToolkit()

    def generate_report(
        self,
        csv_path: Path,
        analyst_result: Dict[str, Any],
        title: Optional[str] = None,
        author: Optional[str] = None,
        lang: Optional[str] = None,
        audience_profile: Optional[str] = None,
        custom_domain: Optional[str] = None,
        author_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Estrae il titolo, raccoglie le visualizzazioni decise dall'agente (o generate via fallback)
        e compila il PDF finale a layout dinamico con supporto bilingue (IT/EN).
        """
        resolved_author = (author or "").strip() or get_default_author()
        resolved_author_role = (author_role or "").strip() or get_default_author_role()
        csv_file = Path(csv_path)
        df, _, _ = load_dataset_memory_safe(csv_file)
        clean_stem = csv_file.stem.replace("-checkpoint", "")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_id = f"report_{clean_stem}_{timestamp}"

        # 1. Traccia tecnica di audit archiviata esclusivamente in JSON
        audit_path = self.output_dir / f"audit_{report_id}.json"
        audit_data = {
            "timestamp": datetime.now().isoformat(),
            "report_id": report_id,
            "author": resolved_author,
            "source_dataset_path": str(csv_file.resolve()),
            "dataset_rows": len(df),
            "dataset_columns": list(df.columns),
            "iterations_used": analyst_result.get("iterations", 0),
            "code_executions": analyst_result.get("code_executions", 0),
            "api_calls_count": analyst_result.get("api_calls", 0),
            "model_used": analyst_result.get("model", "mistral-small-latest"),
            "warning": analyst_result.get("warning")
        }
        audit_path.write_text(json.dumps(audit_data, indent=2, ensure_ascii=False), encoding="utf-8")

        # 2. Estrazione dinamica e probabilistica del Titolo Strategico (in sentence case)
        report_text = analyst_result.get("report", "")
        extracted_title = title
        clean_lines = []
        for line in report_text.splitlines():
            stripped = line.strip()
            upper = stripped.upper()
            if any(upper.startswith(p) for p in ["# TITOLO:", "TITOLO:", "# TITLE:", "TITLE:", "# MEMORANDUM:", "MEMORANDUM:"]):
                extracted_title = re.sub(r"^#?\s*(?:TITOLO|TITLE|MEMORANDUM):\s*", "", stripped, flags=re.IGNORECASE).strip()
            else:
                clean_lines.append(line)
        cleaned_report_markdown = strip_bureaucratic_headers(
            strip_code_jargon(clean_corporate_slop(italicize_in_text_citations(sanitize_excessive_bold("\n".join(clean_lines).strip()))))
        )

        # Profilazione semantica del dataset
        profile = detect_dataset_profile(df)

        if not extracted_title:
            extracted_title = profile["default_title"]

        # 3. Calcolo KPI dinamici per il quadro di sintesi
        if analyst_result.get("dossier") and analyst_result["dossier"].get("kpis"):
            kpis = [
                {"label": k["label"], "sub": k["sub"], "val": k["value"]}
                for k in analyst_result["dossier"]["kpis"]
            ]
        else:
            kpis = build_dynamic_kpis(df, profile)
        audit_data["kpis"] = kpis
        audit_path.write_text(json.dumps(audit_data, indent=2, ensure_ascii=False), encoding="utf-8")


        # 4. Parsing delle visualizzazioni guidate dall'agente (Agent-Driven Charting)
        chart_specs = []
        charts_match = re.search(r"```(?:charts|json)?\s*(\[\s*\{.*?\}\s*\])\s*```", cleaned_report_markdown, re.DOTALL)
        if charts_match:
            try:
                chart_specs = json.loads(charts_match.group(1))
                # Rimuove il blocco di codice dal markdown per evitare di renderizzare JSON a display
                cleaned_report_markdown = cleaned_report_markdown[:charts_match.start()] + cleaned_report_markdown[charts_match.end():]
                cleaned_report_markdown = cleaned_report_markdown.strip()
            except Exception:
                chart_specs = []

        exhibits = parse_and_generate_charts(self.toolkit, chart_specs, df, profile)

        # Fallback automatico se l'agente non ha specificato grafici validi o se < 2
        if len(exhibits) < 2:
            exhibits = build_fallback_exhibits(self.toolkit, df, profile)

        # Rilevamento lingua deterministico se non esplicita
        if not lang:
            lang = detect_language(cleaned_report_markdown + " " + (extracted_title or ""))
        loc = get_locale(lang)

        # Verifica della presenza della conclusione esecutiva nel testo
        has_conclusion = any(k in cleaned_report_markdown.lower() for k in ["conclusion", "roadmap", "sintesi direzionale", "priorit"])
        if not has_conclusion:
            sec4_title = "Conclusions & Strategic Roadmap" if lang == "en" else "Conclusioni & Roadmap Operativa"
            cleaned_report_markdown += f"\n\n## 4. {sec4_title}\n{loc['default_conclusion']}\n"
            if lang == "en":
                cleaned_report_markdown += (
                    "1. **Real distribution and median anchoring**: Supercede arithmetic means in planning and budget allocation, anchoring operational targets to actual median figures.\n"
                    "2. **Proactive oversight of risk clusters and anomalies**: Establish systematic monitoring on entities and cohorts located beyond identified dispersion thresholds.\n"
                    "3. **Formalization of governance rules on core drivers**: Bind ordinary concessions to strict risk-adjusted return criteria and verify data completeness.\n"
                )
            else:
                cleaned_report_markdown += (
                    "1. **Ancoraggio alle distribuzioni reali e mediane**: Superare l'utilizzo delle medie aritmetiche nei processi di pianificazione di budget e allocazione risorse, calibrando gli obiettivi sui valori mediani effettivi.\n"
                    "2. **Presidio proattivo dei cluster di rischio e anomalie**: Istituire un monitoraggio sistematico sulle entità e segmenti collocati oltre le soglie critiche identificate nelle analisi di dispersione.\n"
                    "3. **Formalizzazione di regole di governance sui driver chiave**: Vincolare le concessioni e le politiche ordinarie a criteri rigorosi di rendimento corretto per il rischio e verifica della completezza dei dati.\n"
                )

        # 5. Parsing del markdown in HTML semantico con supporto tabelle ed extra
        formatted_narrative = enforce_table_column_limit_html(markdown.markdown(
            cleaned_report_markdown,
            extensions=["extra", "tables", "nl2br", "sane_lists"]
        ))

        # 6. Assemblaggio HTML editoriale McKinsey
        html_content = build_mckinsey_html(
            title=extracted_title,
            kpis=kpis,
            narrative_html=formatted_narrative,
            exhibits=exhibits,
            author=resolved_author,
            lang=lang,
            audience_profile=audience_profile,
            custom_domain=custom_domain,
            author_role=resolved_author_role,
        )

        temp_html_path = self.output_dir / f"temp_{report_id}_{uuid.uuid4().hex[:6]}.html"
        temp_html_path.write_text(html_content, encoding="utf-8")

        # 7. Compilazione deterministica del PDF vettoriale
        pdf_path = self.output_dir / f"{report_id}.pdf"
        compile_pdf(temp_html_path, pdf_path)

        # 8. Rimozione HTML intermedio
        if temp_html_path.exists():
            try:
                temp_html_path.unlink()
            except OSError:
                pass

        return {
            "pdf": pdf_path if pdf_path.exists() else None,
            "audit": audit_path
        }

    def render_deliverable_spec(
        self,
        csv_path: Path,
        spec: DeliverableSpec,
        dossier: Optional[EconometricDossier] = None,
    ) -> Dict[str, Any]:
        """Compila il PDF vettoriale a partire da un DeliverableSpec validato (percorso usato da Antigravity)."""
        if dossier is not None:
            spec = resolve_deliverable_spec(spec, dossier)
        csv_file = Path(csv_path)
        df, _, _ = load_dataset_memory_safe(csv_file)
        profile = detect_dataset_profile(df)
        exhibits = parse_and_generate_charts(self.toolkit,
            [
                {
                    **e.to_chart_spec(),
                    **(
                        {"spec_curve": dossier.sensitivity_analysis}
                        if e.type == "specification_curve" and dossier is not None and dossier.sensitivity_analysis is not None
                        else {}
                    ),
                }
                for e in spec.exhibits
            ], df, profile, lang=spec.lang
        )
        if len(exhibits) < 2:
            exhibits = build_fallback_exhibits(self.toolkit, df, profile)
        kpis = [{"label": k.label, "sub": k.sub, "val": k.value} for k in spec.kpis] or build_dynamic_kpis(df, profile)
        placed_exhibits: set[int] = set()
        narrative_html = enforce_table_column_limit_html(
            spec_to_narrative_html(spec, exhibits=exhibits, placed_out=placed_exhibits)
        )
        toc_items = [sec.heading for sec in spec.sections] if spec.show_toc else None
        html_content = build_mckinsey_html(
            title=spec.title,
            kpis=kpis,
            narrative_html=narrative_html,
            exhibits=exhibits,
            author=spec.author,
            author_role=spec.author_role,
            lang=spec.lang,
            audience_profile=spec.audience_profile,
            editorial_style=spec.editorial_style,
            show_toc=spec.show_toc,
            toc_items=toc_items,
            skip_exhibit_indices=placed_exhibits,
        )
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_id = f"report_{csv_file.stem.replace('-checkpoint', '')}_{timestamp}"
        temp_html = self.output_dir / f"temp_{report_id}_{uuid.uuid4().hex[:6]}.html"
        temp_html.write_text(html_content, encoding="utf-8")
        pdf_path = self.output_dir / f"{report_id}.pdf"
        compile_pdf(temp_html, pdf_path)
        try:
            temp_html.unlink()
        except OSError:
            pass
        return {"pdf": pdf_path if pdf_path.exists() else None, "report_id": report_id}

    def generate_eda1_report(
        self,
        csv_path: Path,
        author: Optional[str] = None,
        lang: str = "en",
        author_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Compilatore del Dossier Tecnico EDA 1 (Pre-Pulizia) su TUTTE le colonne del dataset.
        Produce un memorandum di standard consulenziale e quantitativo con tutte le tabelle univariate,
        bivariate, correlazioni, due popolazioni e prescrizioni per la pipeline di Data Engineering.
        """
        resolved_author = (author or "").strip() or get_default_author()
        resolved_author_role = (author_role or "").strip() or get_default_author_role()
        author_display = f"{resolved_author} ({resolved_author_role})" if resolved_author_role else resolved_author
        csv_file = Path(csv_path)
        dossier = DataProfiler.build_full_eda1_dossier(csv_file)
        clean_stem = csv_file.stem.replace("-checkpoint", "")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_id = f"dossier_eda1_{clean_stem}_{timestamp}"
        loc = get_locale(lang)
        curr_date = datetime.now().strftime("%d %B %Y" if lang == "it" else "%B %d, %Y")

        audit_path = self.output_dir / f"audit_{report_id}.json"
        audit_path.write_text(json.dumps(dossier, indent=2, default=str, ensure_ascii=False), encoding="utf-8")

        # Tabella 1: Inventario Colonne
        inv_rows = []
        for c in dossier["column_inventory"]:
            role_badge = f'<span class="badge-role">{html_lib.escape(str(c["role"]))}</span>'
            inv_rows.append(f"""<tr>
                <td><strong>{html_lib.escape(str(c['name']))}</strong></td>
                <td>{role_badge}</td>
                <td><code>{html_lib.escape(str(c['dtype']))}</code></td>
                <td style="text-align: right;">{c['non_null']:,}</td>
                <td style="text-align: right;">{html_lib.escape(str(c['null_pct_str']))}</td>
                <td style="text-align: right;">{c['nunique']:,}</td>
                <td style="font-size: 8pt; color: #475569;">{html_lib.escape(str(c['sample_values']))}</td>
            </tr>""")
        inv_table_html = "".join(inv_rows)

        # Tabella 2: Statistiche Descrittive Univariate
        univ_rows = []
        for s in dossier["univariate_stats"]:
            skew_flag = f' <span class="badge-skew">{loc.get("skew_right", "coda destra")}</span>' if s['skewness'] > 1.0 else (f' <span class="badge-skew">{loc.get("skew_left", "coda sinistra")}</span>' if s['skewness'] < -1.0 else '')
            univ_rows.append(f"""<tr>
                <td><strong>{html_lib.escape(str(s['column']))}</strong></td>
                <td style="text-align: right;">{s['count']:,}</td>
                <td style="text-align: right;">{to_euro_num(s['mean'], 1)}</td>
                <td style="text-align: right;">{to_euro_num(s['std'], 1)}</td>
                <td style="text-align: right;">{to_euro_num(s['min'], 1)}</td>
                <td style="text-align: right;">{to_euro_num(s['q25'], 1)}</td>
                <td style="text-align: right; font-weight: bold; color: {COLOR_NAVY_PRIMARY};">{to_euro_num(s['median'], 1)}</td>
                <td style="text-align: right;">{to_euro_num(s['q75'], 1)}</td>
                <td style="text-align: right;">{to_euro_num(s['max'], 1)}</td>
                <td style="text-align: right;">{to_euro_num(s['iqr'], 1)}</td>
                <td style="text-align: right;">{to_euro_num(s['skewness'], 2)}{skew_flag}</td>
                <td style="text-align: right;">{to_euro_num(s['outliers_pct'], 1)}% ({s['outliers_count']:,})</td>
            </tr>""")
        univ_table_html = "".join(univ_rows)

        # Tabella 3: Correlazioni Target
        corr_section_html = ""
        if dossier["target_correlations"]:
            t_col = html_lib.escape(str(dossier.get("target_col", "Target")))
            c_rows = []
            for cr in dossier["target_correlations"]:
                sign_p = "+" if cr['pearson_r'] >= 0 else ""
                sign_s = "+" if cr['spearman_rho'] >= 0 else ""
                p_color = COLOR_ALERT_CRIMSON if abs(cr['pearson_r']) >= 0.5 else COLOR_NAVY_PRIMARY
                c_rows.append(f"""<tr>
                    <td><strong>{html_lib.escape(str(cr['feature']))}</strong></td>
                    <td style="text-align: right; font-weight: bold; color: {p_color};">{sign_p}{to_euro_num(cr['pearson_r'], 3)}</td>
                    <td style="text-align: right;">{sign_s}{to_euro_num(cr['spearman_rho'], 3)}</td>
                    <td>{html_lib.escape(str(cr['relationship']))}</td>
                </tr>""")
            corr_section_html = f"""
            <div class="content-section">
                <h2 class="section-header">Ranking Correlazioni Bivariate con il Target ({t_col})</h2>
                <table class="editorial-table">
                    <thead>
                        <tr>
                            <th>Feature Numerica</th>
                            <th style="text-align: right;">Pearson r</th>
                            <th style="text-align: right;">Spearman &rho;</th>
                            <th>Intensit&agrave; Relazione</th>
                        </tr>
                    </thead>
                    <tbody>
                        {''.join(c_rows)}
                    </tbody>
                </table>
            </div>"""

        # Tabella 4: Confronto a Due Popolazioni
        two_pop_html = ""
        if dossier["two_population_comparison"]:
            pop_rows = []
            for p in dossier["two_population_comparison"]:
                sign_d = "+" if p['delta_mean_pct'] >= 0 else ""
                sign_med = "+" if p['delta_median_pct'] >= 0 else ""
                flag_class = "flag-critica" if p['divergence_flag'] == "CRITICA" else ("flag-significativa" if p['divergence_flag'] == "SIGNIFICATIVA" else "flag-stabile")
                pop_rows.append(f"""<tr>
                    <td><strong>{html_lib.escape(str(p['feature']))}</strong></td>
                    <td style="text-align: right;">{to_euro_num(p['class_0_mean'], 1)}</td>
                    <td style="text-align: right; font-weight: bold; color: {COLOR_ALERT_CRIMSON};">{to_euro_num(p['class_1_mean'], 1)}</td>
                    <td style="text-align: right; font-weight: bold;">{sign_d}{to_euro_num(p['delta_mean_pct'], 1)}%</td>
                    <td style="text-align: right;">{to_euro_num(p['class_0_median'], 1)}</td>
                    <td style="text-align: right;">{to_euro_num(p['class_1_median'], 1)}</td>
                    <td style="text-align: right;">{sign_med}{to_euro_num(p['delta_median_pct'], 1)}%</td>
                    <td><span class="badge-flag {flag_class}">{html_lib.escape(str(p['divergence_flag']))}</span></td>
                </tr>""")
            b_target = dossier.get("binary_target") or "Target"
            safe_b_target = html_lib.escape(str(b_target))
            is_churn_target = "churn" in b_target.lower()
            lbl_0 = f"Clienti Stabili (0: {dossier['class_0_count']:,})" if is_churn_target else f"{safe_b_target} = 0 ({dossier['class_0_count']:,})"
            lbl_1 = f"Clienti a Rischio Churn (1: {dossier['class_1_count']:,})" if is_churn_target else f"{safe_b_target} = 1 ({dossier['class_1_count']:,})"
            col_hdr_0 = "Stabili" if is_churn_target else f"{safe_b_target}=0"
            col_hdr_1 = "Churn" if is_churn_target else f"{safe_b_target}=1"

            two_pop_html = f"""
            <div class="content-section">
                <h2 class="section-header">Confronto a Due Popolazioni: {lbl_0} vs {lbl_1}</h2>
                <table class="editorial-table">
                    <thead>
                        <tr>
                            <th>Feature</th>
                            <th style="text-align: right;">Media ({col_hdr_0})</th>
                            <th style="text-align: right;">Media ({col_hdr_1})</th>
                            <th style="text-align: right;">&Delta;% Media</th>
                            <th style="text-align: right;">Mediana ({col_hdr_0})</th>
                            <th style="text-align: right;">Mediana ({col_hdr_1})</th>
                            <th style="text-align: right;">&Delta;% Mediana</th>
                            <th>Divergenza</th>
                        </tr>
                    </thead>
                    <tbody>
                        {''.join(pop_rows)}
                    </tbody>
                </table>
            </div>"""

        # Sezione 5: Variabili Categoriche
        cat_rows = []
        for cat in dossier["categorical_insights"]:
            cat_rows.append(f"""<tr>
                <td style="width: 25%;"><strong>{html_lib.escape(str(cat['column']))}</strong></td>
                <td>{html_lib.escape(str(cat['top_categories']))}</td>
            </tr>""")
        cat_table_html = f"""
        <div class="content-section">
            <h2 class="section-header">Distribuzione Dimensioni Categoriche e Tassi Condizionati</h2>
            <table class="editorial-table">
                <thead>
                    <tr>
                        <th>Dimensione</th>
                        <th>Ripartizione Categorie &amp; Quota Rischio</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(cat_rows)}
                </tbody>
            </table>
        </div>""" if cat_rows else ""

        # Sezione 6: Prescrizioni di Pre-Cleaning
        presc_items = "".join([f"<li>{html_lib.escape(str(item))}</li>" for item in dossier["prescriptions"]])

        html_dossier = f"""<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <title>EDA 1 Technical Dossier | {html_lib.escape(clean_stem)}</title>
    <link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,500;0,700;1,500&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        @page {{
            size: A4 landscape;
            margin: 12mm 14mm 12mm 14mm;
            @bottom-left {{
                content: "Dossier Tecnico EDA 1 (Pre-Pulizia) | Data Factory OS";
                font-family: 'Inter', sans-serif;
                font-size: 7.5pt;
                color: #64748b;
                border-top: 1px solid #cbd5e1;
                padding-top: 4px;
            }}
            @bottom-right {{
                content: "Pagina " counter(page);
                font-family: 'Inter', sans-serif;
                font-size: 7.5pt;
                color: #64748b;
                border-top: 1px solid #cbd5e1;
                padding-top: 4px;
            }}
        }}
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #1e293b;
            background: #ffffff;
            margin: 0;
            padding: 0;
            font-size: 9px;
            line-height: 1.4;
        }}
        .mckinsey-bar {{
            height: 3.5px;
            background: {COLOR_NAVY_PRIMARY};
            width: 100%;
            margin-bottom: 12px;
        }}
        .memo-preheader {{
            font-size: 9px;
            font-weight: 700;
            color: {COLOR_NAVY_PRIMARY};
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 3px;
        }}
        h1.memo-title {{
            font-family: 'EB Garamond', Georgia, serif;
            font-size: 20px;
            font-weight: 700;
            color: {COLOR_NAVY_PRIMARY};
            margin: 0 0 8px 0;
            line-height: 1.2;
        }}
        .meta-strip {{
            border-top: 1.5px solid {COLOR_NAVY_PRIMARY};
            border-bottom: 1px solid #e2e8f0;
            padding: 5px 0;
            margin-bottom: 14px;
            font-size: 9.5px;
            color: #475569;
            display: flex;
            gap: 20px;
        }}
        .content-section {{
            margin-bottom: 16px;
            page-break-inside: avoid;
        }}
        h2.section-header {{
            font-family: 'EB Garamond', Georgia, serif;
            font-size: 13.5px;
            font-weight: 700;
            color: {COLOR_NAVY_PRIMARY};
            margin: 0 0 6px 0;
            border-bottom: 1px solid #cbd5e1;
            padding-bottom: 3px;
        }}
        .editorial-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 8.5pt;
            font-variant-numeric: tabular-nums;
            line-height: 1.35;
            margin-bottom: 8px;
        }}
        .editorial-table thead th {{
            background-color: #f8fafc;
            color: {COLOR_NAVY_PRIMARY};
            font-weight: 700;
            text-align: left;
            padding: 5px 6px;
            border-top: 2px solid {COLOR_NAVY_PRIMARY};
            border-bottom: 1.25px solid {COLOR_NAVY_PRIMARY};
        }}
        .editorial-table tbody td {{
            padding: 4px 6px;
            border-bottom: 1px solid #e2e8f0;
            color: #334155;
        }}
        .editorial-table tbody tr:nth-child(even) td {{
            background-color: #fafcfe;
        }}
        .editorial-table tbody tr:last-child td {{
            border-bottom: 1.5px solid {COLOR_NAVY_PRIMARY};
        }}
        .badge-role {{
            display: inline-block;
            padding: 1px 4px;
            font-size: 7px;
            font-weight: 600;
            border-radius: 2px;
            background: #e2e8f0;
            color: #334155;
        }}
        .badge-skew {{
            font-size: 7px;
            font-weight: 600;
            color: {COLOR_ALERT_CRIMSON};
        }}
        .badge-flag {{
            padding: 1px 5px;
            font-size: 7px;
            font-weight: 700;
            border-radius: 2px;
        }}
        .flag-critica {{
            background: #fee2e2;
            color: #991b1b;
        }}
        .flag-significativa {{
            background: #fef3c7;
            color: #92400e;
        }}
        .flag-stabile {{
            background: #f1f5f9;
            color: #64748b;
        }}
        .prescriptions-box {{
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-left: 3px solid {COLOR_NAVY_PRIMARY};
            padding: 8px 12px;
            font-size: 8.5px;
            line-height: 1.45;
        }}
        .prescriptions-box ul {{
            margin: 4px 0 0 14px;
            padding: 0;
        }}
        .prescriptions-box li {{
            margin-bottom: 3px;
        }}
    </style>
</head>
<body>
    <div class="mckinsey-bar"></div>
    <div class="memo-preheader">{loc.get('eda1_preheader', 'Dossier Tecnico di Esplorazione Preliminare (EDA 1: Pre-Pulizia)')}</div>
    <h1 class="memo-title">{loc.get('eda1_title', 'Audit Strutturale ed Econometrico sulle {cols} Feature del Dataset').format(cols=dossier['total_cols'])}</h1>

    <div class="meta-strip">
        <span>Dataset: <strong>{html_lib.escape(str(dossier['file_name']))}</strong></span>
        <span>Campioni: <strong>{dossier['total_rows']:,} {loc.get('eda1_samples_label', 'osservazioni')}</strong></span>
        <span>Dimensioni: <strong>{dossier['total_cols']} {loc.get('eda1_features_label', 'feature censite')}</strong></span>
        <span>Data: <strong>{curr_date}</strong></span>
        <span>{loc.get('eda1_meta_analyst', 'Analista')}: <strong>{html_lib.escape(author_display)}</strong></span>
    </div>

    <div class="content-section">
        <h2 class="section-header">{loc.get('eda1_sec1_title', '1. Inventario e Profilazione Metadati (Tutte le {cols} Colonne)').format(cols=dossier['total_cols'])}</h2>
        <table class="editorial-table">
            <thead>
                <tr>
                    <th>{loc.get('eda1_inv_col', 'Colonna')}</th>
                    <th>{loc.get('eda1_inv_role', 'Ruolo Semantico')}</th>
                    <th>{loc.get('eda1_inv_dtype', 'Tipo Nativo')}</th>
                    <th style="text-align: right;">{loc.get('eda1_inv_valid', 'Validi')}</th>
                    <th style="text-align: right;">{loc.get('eda1_inv_missing', 'Missing %')}</th>
                    <th style="text-align: right;">{loc.get('eda1_inv_cardinality', 'Cardinalità')}</th>
                    <th>{loc.get('eda1_inv_sample', 'Range / Esempi')}</th>
                </tr>
            </thead>
            <tbody>
                {inv_table_html}
            </tbody>
        </table>
    </div>

    <div class="content-section">
        <h2 class="section-header">{loc.get('eda1_sec2_title', '2. Tavola Statistica Descrittiva Univariata (Feature Numeriche)')}</h2>
        <table class="editorial-table">
            <thead>
                <tr>
                    <th>Feature</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_n', 'N')}</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_mean', 'Media')}</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_std', 'Std Dev')}</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_min', 'Min')}</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_q25', 'Q25')}</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_median', 'Mediana')}</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_q75', 'Q75')}</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_max', 'Max')}</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_iqr', 'IQR')}</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_skew', 'Skewness')}</th>
                    <th style="text-align: right;">{loc.get('eda1_univ_outliers', 'Outlier %')}</th>
                </tr>
            </thead>
            <tbody>
                {univ_table_html}
            </tbody>
        </table>
    </div>

    {corr_section_html}
    {two_pop_html}
    {cat_table_html}

    <div class="content-section">
        <h2 class="section-header">{loc.get('eda1_sec6_title', 'Diagnosi di Igiene &amp; Prescrizioni per la Pipeline di Data Engineering')}</h2>
        <div class="prescriptions-box">
            <strong>{loc.get('eda1_state_detected', 'Stato Rilevato')}:</strong> {html_lib.escape(str(dossier['hygiene_summary'].get('eda1_summary', loc.get('eda1_hygiene_verified', 'Igiene verificata.'))))}
            <ul>
                {presc_items}
            </ul>
        </div>
    </div>
</body>
</html>"""

        temp_html = self.output_dir / f"temp_{report_id}_{uuid.uuid4().hex[:6]}.html"
        temp_html.write_text(enforce_table_column_limit_html(html_dossier), encoding="utf-8")

        pdf_path = self.output_dir / f"{report_id}.pdf"
        compile_pdf(temp_html, pdf_path)

        if temp_html.exists():
            try:
                temp_html.unlink()
            except OSError:
                pass

        return {
            "pdf": pdf_path if pdf_path.exists() else None,
            "audit": audit_path,
            "dossier": dossier
        }
