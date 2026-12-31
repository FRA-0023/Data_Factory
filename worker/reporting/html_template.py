"""
Motore di templating HTML/CSS e layouting a due pagine stile McKinsey per Data Factory OS.
"""

from typing import Dict, Any, List, Optional, Union
import html as html_lib
import re
import markdown

from datetime import datetime
from worker.contracts import (
    DeliverableSpec,
    AudienceProfile,
    AudienceEditorialStyle,
    get_audience_editorial_style,
)
from worker.table_layout import limit_table_columns
from worker.i18n import get_locale
from worker.charts import (
    COLOR_NAVY_PRIMARY,
    COLOR_NAVY_SECONDARY,
    COLOR_ALERT_CRIMSON,
    COLOR_AMBER_ACCENT,
    COLOR_SLATE_MUTED,
    COLOR_TEXT_SECONDARY,
    get_design_tokens,
)
from worker.reporting.styles import build_report_css

def format_kpi_box_html(k: Dict[str, Any]) -> str:
    """
    Formatta il singolo box KPI con layout a due livelli (Main Value + Sub-Dettaglio):
    Previene sovrapposizioni e troncamenti di testo, garantendo perfetta leggibilità su viewport A4.
    """
    label = k.get("label", "").strip()
    main_val = k.get("main")
    sub_val = k.get("sub")

    if not main_val or not sub_val:
        raw_val = str(k.get("val", "")).strip()
        if "(" in raw_val and ")" in raw_val:
            m_part, s_part = raw_val.split("(", 1)
            main_val = m_part.strip()
            sub_val = "(" + s_part.strip()
        elif "/mese" in raw_val:
            main_val = raw_val.replace("/mese", "").strip()
            sub_val = "al mese esposto"
        elif " " in raw_val and any(c.isdigit() for c in raw_val):
            parts = raw_val.split(" ", 1)
            if any(k_word in parts[1].lower() for k_word in ["anomalie", "record", "impianti", "transazioni", "clienti"]):
                main_val = parts[0].strip()
                sub_val = parts[1].strip()
            else:
                main_val = raw_val
                sub_val = ""
        else:
            main_val = raw_val
            sub_val = ""

    main_len = len(str(main_val))
    font_style = ""
    if main_len > 15:
        font_style = ' style="font-size: 13px;"'
    elif main_len > 11:
        font_style = ' style="font-size: 14.5px;"'

    sub_html = f'<div class="kpi-sub">{html_lib.escape(str(sub_val))}</div>' if sub_val else ''

    # Determinazione semantica dell'accento cromatico del KPI
    accent_color = COLOR_NAVY_PRIMARY
    lower_txt = f"{label} {sub_val} {main_val}".lower()
    if any(w in lower_txt for w in ["rischio", "churn", "criticit", "default", "scarto", "anomali"]):
        accent_color = COLOR_ALERT_CRIMSON
    elif any(w in lower_txt for w in ["pareto", "top 20", "concentrazion", "hhi", "oligopolio", "quota top"]):
        accent_color = COLOR_AMBER_ACCENT

    return f"""<div class="kpi-box kpi-card" style="border-top: 3px solid {accent_color};">
            <div class="kpi-label">{html_lib.escape(str(label))}</div>
            <div class="kpi-main"{font_style}>{html_lib.escape(str(main_val))}</div>
            {sub_html}
        </div>"""

def chart_img_tag(ex: Dict[str, Any], alt: str) -> str:
    """Preferisce l'SVG vettoriale e ripiega sul PNG se la versione vettoriale manca."""
    safe_alt = str(alt).replace('"', "&quot;")
    if ex.get("svg_b64"):
        return f'<img class="vector-chart" src="data:image/svg+xml;base64,{ex["svg_b64"]}" alt="{safe_alt}">'
    return f'<img src="data:image/png;base64,{ex["chart"]}" alt="{safe_alt}">'


def _resolve_editorial_style(
    lang: str,
    audience_profile: Optional[Union[AudienceProfile, str]] = None,
    editorial_style: Optional[AudienceEditorialStyle] = None,
    custom_domain: Optional[str] = None,
) -> tuple[AudienceProfile, AudienceEditorialStyle]:
    """Risolve profilo di audience e configurazione editoriale evitando duplicazioni tra percorsi inline ed epiloghi."""
    if isinstance(audience_profile, str):
        try:
            resolved_profile = AudienceProfile(audience_profile)
        except ValueError:
            resolved_profile = AudienceProfile.EXECUTIVE
    elif isinstance(audience_profile, AudienceProfile):
        resolved_profile = audience_profile
    else:
        resolved_profile = AudienceProfile.EXECUTIVE

    style = editorial_style or get_audience_editorial_style(
        resolved_profile, lang=lang, custom_domain=custom_domain
    )
    return resolved_profile, style


def render_exhibit_card_html(
    ex: Dict[str, Any],
    idx: int,
    loc: Dict[str, Any],
    style: AudienceEditorialStyle,
) -> str:
    """Genera la singola card grafica con numerazione progressiva coerente sia inline sia in appendice."""
    title_raw = ex.get("title", "").strip()
    clean_title = re.sub(r"^(?:figura|exhibit|figure)\s*\d*\s*[:.-]?\s*", "", title_raw, flags=re.I).strip()
    if not clean_title:
        clean_title = loc.get("default_exhibit_title", "Evidenza quantitativa e analisi dei driver")
    ex_title = f"{loc.get('figure_label', 'Figura')} {idx}: {clean_title}"

    raw_takeaway = ex.get("takeaway", "").strip()
    formatted_takeaway = markdown.markdown(raw_takeaway, extensions=["extra"]).strip()
    if formatted_takeaway.startswith("<p>") and formatted_takeaway.endswith("</p>"):
        inner_takeaway = formatted_takeaway[3:-4]
    else:
        inner_takeaway = formatted_takeaway

    return f"""<div class="exhibit-container exhibit-card">
            <div class="exhibit-header">
                <div class="exhibit-tag-group">
                    <span class="exhibit-pill">{html_lib.escape((loc.get('figure_label', 'Figura')).upper())} {idx}</span>
                    <span class="exhibit-title">{html_lib.escape(clean_title)}</span>
                </div>
            </div>
            <div class="chart-frame">
                {chart_img_tag(ex, ex_title)}
            </div>
            <div class="strategic-takeaway">
                <div class="takeaway-badge">{html_lib.escape(style.takeaway_header)}</div>
                <p>{inner_takeaway}</p>
            </div>
        </div>"""


def build_mckinsey_html(
    title: str,
    kpis: List[Dict[str, str]],
    narrative_html: str,
    exhibits: List[Dict[str, str]],
    author: str,
    lang: str = "it",
    audience_profile: Optional[Union[AudienceProfile, str]] = None,
    editorial_style: Optional[AudienceEditorialStyle] = None,
    custom_domain: Optional[str] = None,
    show_toc: bool = False,
    toc_items: Optional[List[str]] = None,
    skip_exhibit_indices: Optional[set[int]] = None,
    author_role: Optional[str] = None,
) -> str:
    """Assembla il codice HTML editoriale con token grafici unificati, gabbia A4 multipagina ed exhibit dinamici."""
    loc = get_locale(lang)
    tokens = get_design_tokens()
    layout_tok = tokens.get("layout", {})
    typo_tok = tokens.get("typography", {})
    curr_date = datetime.now().strftime("%d %B %Y" if lang == "it" else "%B %d, %Y")

    resolved_profile, style = _resolve_editorial_style(
        lang=lang,
        audience_profile=audience_profile,
        editorial_style=editorial_style,
        custom_domain=custom_domain,
    )
    resolved_signature_role = (author_role or "").strip() or style.signature_role

    if resolved_profile == AudienceProfile.ACADEMIC:
        masthead_gradient = f"linear-gradient(90deg, {COLOR_NAVY_PRIMARY} 0%, {COLOR_TEXT_SECONDARY} 70%, {COLOR_SLATE_MUTED} 100%)"
        meta_domain = "Econometria Applicata & Identificazione Empirica" if lang == "it" else "Applied Econometrics & Empirical Identification"
    elif resolved_profile == AudienceProfile.TECHNICAL_OPERATIVE:
        masthead_gradient = f"linear-gradient(90deg, {COLOR_NAVY_PRIMARY} 0%, #0F766E 70%, #0D9488 100%)"
        meta_domain = "Integrità Dati, Contratti ODCS & Replicabilità" if lang == "it" else "Data Integrity, ODCS Contracts & Reproducibility"
    elif resolved_profile == AudienceProfile.CUSTOM:
        masthead_gradient = f"linear-gradient(90deg, {COLOR_NAVY_PRIMARY} 0%, #4338CA 70%, #6366F1 100%)"
        domain_txt = (custom_domain or "").strip()
        meta_domain = domain_txt if domain_txt else ("Dominio Analitico Personalizzato" if lang == "it" else "Custom Analytical Domain")
    else:
        masthead_gradient = f"linear-gradient(90deg, {COLOR_NAVY_PRIMARY} 0%, {COLOR_NAVY_SECONDARY} 65%, {COLOR_AMBER_ACCENT} 100%)"
        meta_domain = "Econometria & Strategia di Portafoglio" if lang == "it" else "Econometrics & Portfolio Strategy"

    meta_lbl_author = "AUTORE:" if lang == "it" else "AUTHOR:"
    meta_lbl_date = "DATA:" if lang == "it" else "DATE:"
    meta_lbl_domain = "AMBITO:" if lang == "it" else "DOMAIN:"
    meta_lbl_class = "CLASSIFICAZIONE:" if lang == "it" else "CLASSIFICATION:"

    kpi_boxes_html = "".join([format_kpi_box_html(k) for k in kpis])

    skipped = skip_exhibit_indices or set()
    exhibits_html_list = [
        render_exhibit_card_html(ex, idx, loc, style)
        for idx, ex in enumerate(exhibits, 1)
        if idx not in skipped
    ]
    exhibits_html = "".join(exhibits_html_list)

    toc_html = ""
    if show_toc and toc_items:
        toc_title = "Indice dei Contenuti" if lang == "it" else "Table of Contents"
        toc_entries = "".join(
            f'<li class="toc-entry"><a href="#sec-{i}">{i}. {html_lib.escape(str(item))}</a></li>'
            for i, item in enumerate(toc_items, 1)
        )
        toc_html = f'<nav class="toc-box"><div class="toc-title">{toc_title}</div><ol class="toc-list">{toc_entries}</ol></nav>'

    exhibits_section_html = (
        f"""<div class="content-section">
        <h2 class="section-header">{style.exhibits_heading}</h2>
        {exhibits_html}
    </div>"""
        if exhibits_html
        else ""
    )

    m_top = layout_tok.get("margin_top_mm", 16)
    m_right = layout_tok.get("margin_right_mm", 18)
    m_bottom = layout_tok.get("margin_bottom_mm", 16)
    m_left = layout_tok.get("margin_left_mm", 18)
    body_lh = typo_tok.get("body_line_height", 1.42)
    body_pt = typo_tok.get("body_size_pt", 10.0)
    table_pt = typo_tok.get("table_size_pt", 8.8)

    report_css = build_report_css(
        m_top=m_top,
        m_right=m_right,
        m_bottom=m_bottom,
        m_left=m_left,
        footer_label=style.footer_label,
        page_label=loc.get("page_label", "Pagina"),
        masthead_gradient=masthead_gradient,
        body_pt=body_pt,
        body_lh=body_lh,
        table_pt=table_pt,
    )

    safe_title = html_lib.escape(str(title))
    safe_author = html_lib.escape(str(author))
    safe_domain = html_lib.escape(str(meta_domain))
    safe_role = html_lib.escape(str(resolved_signature_role))

    return f"""<!DOCTYPE html>
<html lang="{html_lib.escape(str(lang))}">
<head>
<meta charset="UTF-8">
<title>{safe_title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,500;0,700;1,500&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">

{report_css}

</head>
<body>
<div class="report-page">
    <div class="memo-masthead">
        <div class="masthead-bar"></div>
        <div class="masthead-meta-row">
            <div class="masthead-badge-group">
                <span class="badge-memo">{html_lib.escape(style.masthead_preheader)}</span>
                <span class="badge-confidential">{html_lib.escape(style.classification_badge)}</span>
            </div>
            <div class="masthead-org">{html_lib.escape(style.organization_label)}</div>
        </div>
        <h1 class="memo-title">{safe_title}</h1>
        <div class="metadata-strip">
            <div class="meta-item"><span class="meta-label">{meta_lbl_author}</span> <span class="meta-val">{safe_author}</span></div>
            <div class="meta-item"><span class="meta-label">{meta_lbl_date}</span> <span class="meta-val">{curr_date}</span></div>
            <div class="meta-item"><span class="meta-label">{meta_lbl_domain}</span> <span class="meta-val">{safe_domain}</span></div>
            <div class="meta-item"><span class="meta-label">{meta_lbl_class}</span> <span class="meta-val">{html_lib.escape(style.classification_badge)}</span></div>
        </div>
    </div>

    <div class="kpi-container">
        {kpi_boxes_html}
    </div>

    {toc_html}

    <div class="content-section">
        <h2 class="section-header">{html_lib.escape(style.narrative_heading)}</h2>
        <div class="editorial-body">
            {narrative_html}
        </div>
    </div>

    {exhibits_section_html}

    <div class="memo-signature-container">
        <div class="memo-signature-box">
            <div class="sig-seal">
                <span class="sig-crest">&#9830;</span>
                <span class="sig-meta">{html_lib.escape(style.signature_title)}</span>
            </div>
            <div class="sig-name">{safe_author}</div>
            <div class="sig-role">{safe_role}</div>
            <div class="sig-credentials">{html_lib.escape(style.signature_credentials)}</div>
        </div>
    </div>
</div>
</body>
</html>"""


def spec_to_narrative_html(
    spec: DeliverableSpec,
    exhibits: Optional[List[Dict[str, Any]]] = None,
    placed_out: Optional[set[int]] = None,
) -> str:
    """Converte le sezioni strutturate in HTML semantico, supportando tabelle e figure ancorate inline."""
    import html as html_lib
    loc = get_locale(spec.lang)
    _, style = _resolve_editorial_style(
        lang=spec.lang,
        audience_profile=spec.audience_profile,
        editorial_style=spec.editorial_style,
    )
    parts: List[str] = []
    for s_idx, sec in enumerate(spec.sections, 1):
        sec_attr = f' id="sec-{s_idx}"' if spec.show_toc else ""
        parts.append(f"<h3{sec_attr}>{html_lib.escape(sec.heading)}</h3>")
        for para in sec.paragraphs:
            body = markdown.markdown(para, extensions=["extra"]).strip()
            parts.append(body if body.startswith("<p>") else f"<p>{body}</p>")
        if sec.table:
            rows = [list(sec.table.headers)] + [list(r) for r in sec.table.rows]
            blocks = limit_table_columns(rows)
            for idx, block in enumerate(blocks):
                head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in block[0])
                body = "".join("<tr>" + "".join(f"<td>{html_lib.escape(c)}</td>" for c in r) + "</tr>" for r in block[1:])
                cap = f"<p><em>{html_lib.escape(sec.table.caption)}</em></p>" if (sec.table.caption and idx == 0) else ""
                note_html = f'<p class="table-note">{html_lib.escape(sec.table.note)}</p>' if (sec.table.note and idx == len(blocks) - 1) else ""
                parts.append(f"{cap}<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>{note_html}")
        if exhibits and sec.exhibit_refs:
            for ref_idx in sec.exhibit_refs:
                if 1 <= ref_idx <= len(exhibits):
                    parts.append(render_exhibit_card_html(exhibits[ref_idx - 1], ref_idx, loc, style))
                    if placed_out is not None:
                        placed_out.add(ref_idx)
    show_roadmap = True
    if spec.editorial_style is not None:
        show_roadmap = spec.editorial_style.show_roadmap
    elif spec.audience_profile in (AudienceProfile.ACADEMIC, AudienceProfile.TECHNICAL_OPERATIVE):
        show_roadmap = False

    if spec.roadmap and show_roadmap:
        if spec.roadmap_heading:
            parts.append(f"<h3>{html_lib.escape(spec.roadmap_heading)}</h3>")
        cards = []
        for idx, r in enumerate(spec.roadmap, 1):
            cards.append(f"""
            <div class="roadmap-card">
                <div class="roadmap-badge">0{idx}</div>
                <div class="roadmap-content">
                    <div class="roadmap-lever">{html_lib.escape(r.lever)}</div>
                    <div class="roadmap-desc">{html_lib.escape(r.prescription)}</div>
                </div>
            </div>""")
        parts.append(f'<div class="roadmap-grid">{"".join(cards)}</div>')
    if spec.methodology_note:
        if spec.audience_profile == AudienceProfile.ACADEMIC:
            method_tag = "ASSUMPTIONS & IDENTIFICATION:" if spec.lang == "en" else "ASSUNZIONI & IDENTIFICAZIONE:"
        elif spec.audience_profile == AudienceProfile.TECHNICAL_OPERATIVE:
            method_tag = "COMPLIANCE & REPRODUCIBILITY:" if spec.lang == "en" else "CONFORMITÀ & REPLICABILITÀ:"
        else:
            method_tag = "METHODOLOGICAL NOTE:" if spec.lang == "en" else "PRESIDIO METODOLOGICO:"
        parts.append(f'<div class="methodology-note"><span class="methodology-tag">{method_tag}</span> {html_lib.escape(spec.methodology_note)}</div>')
    return "\n".join(parts)
