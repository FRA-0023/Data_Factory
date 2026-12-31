"""Fogli di stile CSS parametrici per i report editoriali HTML/PDF di Data Factory OS."""

from worker.charts import (
    COLOR_BG_STRIP,
    COLOR_BG_SUBTLE,
    COLOR_GRID_SUBTLE,
    COLOR_NAVY_PRIMARY,
    COLOR_SLATE_MUTED,
    COLOR_TEXT_BODY,
    COLOR_TEXT_SECONDARY,
)


def _escape_css_string(value: str) -> str:
    """Sanitizza stringhe dinamiche interpolate in content CSS dentro <style>."""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("<", "\\3c ")
        .replace(">", "\\3e ")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def build_report_css(
    *,
    m_top: float,
    m_right: float,
    m_bottom: float,
    m_left: float,
    footer_label: str,
    page_label: str,
    masthead_gradient: str,
    body_pt: float,
    body_lh: float,
    table_pt: float,
) -> str:
    """Restituisce il blocco <style>...</style> per la gabbia editoriale A4."""
    safe_footer = _escape_css_string(footer_label)
    safe_page = _escape_css_string(page_label)
    return f"""<style>
    @page {{
        size: A4 portrait;
        margin: {m_top}mm {m_right}mm {m_bottom}mm {m_left}mm;
        @bottom-left {{
            content: "{safe_footer}";
            font-family: 'Inter', -apple-system, sans-serif;
            font-size: 7.5pt;
            color: {COLOR_SLATE_MUTED};
            border-top: 1px solid {COLOR_GRID_SUBTLE};
            padding-top: 4px;
        }}
        @bottom-right {{
            content: "{safe_page} " counter(page);
            font-family: 'Inter', -apple-system, sans-serif;
            font-size: 7.5pt;
            color: {COLOR_SLATE_MUTED};
            border-top: 1px solid {COLOR_GRID_SUBTLE};
            padding-top: 4px;
        }}
    }}

    body {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        color: #1e293b;
        background: #ffffff;
        margin: 0;
        padding: 0;
        line-height: 1.55;
        -webkit-font-smoothing: antialiased;
    }}

    .report-page {{
        max-width: 820px;
        margin: 0 auto;
        background: #ffffff;
    }}

    .memo-masthead {{
        margin-bottom: 20px;
    }}

    .masthead-bar {{
        height: 4px;
        background: {masthead_gradient};
        border-radius: 2px;
        width: 100%;
        margin-bottom: 12px;
    }}

    .masthead-meta-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
    }}

    .masthead-badge-group {{
        display: flex;
        gap: 6px;
        align-items: center;
    }}

    .badge-memo {{
        background: #00205B;
        color: #ffffff;
        font-size: 7pt;
        font-weight: 700;
        padding: 2.5px 7px;
        border-radius: 3px;
        letter-spacing: 0.07em;
        text-transform: uppercase;
    }}

    .badge-confidential {{
        background: #F1F5F9;
        color: #64748B;
        border: 1px solid #CBD5E1;
        font-size: 7pt;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 3px;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }}

    .masthead-org {{
        font-size: 7pt;
        font-weight: 700;
        color: #64748B;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }}

    h1.memo-title {{
        font-family: 'EB Garamond', Georgia, serif;
        font-size: 21pt;
        font-weight: 700;
        color: #091E42;
        line-height: 1.22;
        margin: 6px 0 12px 0;
        letter-spacing: -0.015em;
    }}

    .metadata-strip {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-top: 1px solid #CBD5E1;
        border-bottom: 1px solid #E2E8F0;
        padding: 5px 2px;
        margin-bottom: 20px;
        background: #FAFCFE;
    }}

    .meta-item {{
        font-size: 8pt;
        color: #334155;
    }}

    .meta-label {{
        font-weight: 700;
        color: #64748B;
        font-size: 7pt;
        letter-spacing: 0.04em;
        margin-right: 3px;
    }}

    .meta-val {{
        font-weight: 600;
        color: #0F172A;
    }}

    .kpi-container {{
        display: flex;
        justify-content: space-between;
        align-items: stretch;
        gap: 10px;
        margin-bottom: 22px;
        page-break-inside: avoid;
    }}

    .kpi-card {{
        flex: 1 1 0;
        min-width: 0;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 5px;
        padding: 8px 10px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        text-align: left;
        position: relative;
    }}

    .kpi-label {{
        font-size: 7.8pt;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 700;
        line-height: 1.25;
        min-height: 18px;
        margin-bottom: 2px;
        white-space: normal;
        word-break: normal;
    }}

    .kpi-main {{
        font-family: 'EB Garamond', Georgia, serif;
        font-size: 18px;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.15;
        letter-spacing: -0.01em;
        white-space: normal;
        word-break: break-word;
        overflow: hidden;
    }}

    .kpi-sub {{
        font-family: 'Inter', sans-serif;
        font-size: 7.8pt;
        color: #64748b;
        font-weight: 500;
        line-height: 1.2;
        margin-top: 3px;
        white-space: normal;
    }}

    .content-section {{
        margin-bottom: 26px;
    }}

    h2.section-header {{
        font-family: 'EB Garamond', Georgia, serif;
        font-size: 14pt;
        font-weight: 700;
        color: #091E42;
        border-bottom: 1.5px solid #00205B;
        padding-bottom: 4px;
        margin: 20px 0 12px 0;
        letter-spacing: 0.01em;
        page-break-after: avoid;
    }}

    .editorial-body {{
        font-size: {body_pt}pt;
        color: {COLOR_TEXT_BODY};
        line-height: {body_lh};
    }}

    .editorial-body h1, .editorial-body h2, .editorial-body h3, .editorial-body h4 {{
        font-family: 'EB Garamond', Georgia, serif;
        font-weight: 700;
        line-height: 1.25;
        color: #091E42;
        page-break-after: avoid;
        break-after: avoid;
    }}

    .editorial-body h1, .editorial-body h2 {{
        font-size: 13.5pt;
        margin: 18px 0 8px 0;
        border-bottom: 1px solid {COLOR_GRID_SUBTLE};
        padding-bottom: 3px;
    }}

    .editorial-body h3 {{
        font-size: 11.5pt;
        margin: 14px 0 6px 0;
        border-left: 3.5px solid {COLOR_NAVY_PRIMARY};
        padding-left: 8px;
    }}

    .editorial-body h4 {{
        font-family: 'Inter', -apple-system, sans-serif;
        font-size: 10pt;
        color: {COLOR_NAVY_PRIMARY};
        margin: 12px 0 4px 0;
    }}

    .editorial-body p {{
        margin: 0 0 9px 0;
        orphans: 3;
        widows: 3;
    }}

    .editorial-body strong {{
        color: #091E42;
        font-weight: 600;
    }}

    .toc-box {{
        background: {COLOR_BG_SUBTLE};
        border: 1px solid {COLOR_GRID_SUBTLE};
        border-left: 3.5px solid {COLOR_NAVY_PRIMARY};
        border-radius: 4px;
        padding: 10px 14px;
        margin: 0 0 20px 0;
        page-break-inside: avoid;
        break-inside: avoid;
    }}

    .toc-title {{
        font-family: 'Inter', sans-serif;
        font-size: 7.8pt;
        font-weight: 700;
        color: {COLOR_NAVY_PRIMARY};
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 6px;
    }}

    .toc-list {{
        margin: 0;
        padding-left: 16px;
        columns: 2;
        column-gap: 20px;
    }}

    .toc-entry {{
        font-size: 8.5pt;
        color: {COLOR_TEXT_SECONDARY};
        line-height: 1.45;
        break-inside: avoid;
    }}

    .toc-entry a {{
        color: {COLOR_TEXT_SECONDARY};
        text-decoration: none;
    }}

    /* Allineamento allo stile booktabs: filetti orizzontali netti senza griglie verticali o box chiusi */
    .editorial-body table {{
        width: 100%;
        border-collapse: collapse;
        margin: 14px 0;
        font-size: {table_pt}pt;
        font-variant-numeric: tabular-nums;
        line-height: 1.38;
    }}

    .editorial-body thead {{
        display: table-header-group;
    }}

    .editorial-body tbody tr {{
        page-break-inside: avoid;
        break-inside: avoid;
    }}

    .editorial-body thead th {{
        background-color: {COLOR_BG_SUBTLE};
        color: {COLOR_NAVY_PRIMARY};
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        font-size: 7.8pt;
        text-transform: uppercase;
        text-align: left;
        padding: 7px 9px;
        border-top: 2px solid {COLOR_NAVY_PRIMARY};
        border-bottom: 1.25px solid {COLOR_NAVY_PRIMARY};
        border-left: none;
        border-right: none;
        letter-spacing: 0.04em;
    }}

    .editorial-body tbody td {{
        padding: 6px 9px;
        border-bottom: 1px solid {COLOR_GRID_SUBTLE};
        border-left: none;
        border-right: none;
        color: {COLOR_TEXT_SECONDARY};
    }}

    .editorial-body tbody tr:nth-child(even) td {{
        background-color: {COLOR_BG_STRIP};
    }}

    .editorial-body tbody tr:last-child td {{
        border-bottom: 1.5px solid {COLOR_NAVY_PRIMARY};
    }}

    .table-note {{
        font-size: 8.0pt;
        color: #475569;
        font-style: italic;
        margin: -8px 0 14px 0;
        line-height: 1.35;
    }}

    .roadmap-grid {{
        display: flex;
        flex-direction: column;
        gap: 8px;
        margin: 12px 0 16px 0;
        page-break-inside: avoid;
    }}

    .roadmap-card {{
        display: flex;
        align-items: flex-start;
        gap: 12px;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 3.5px solid #00205B;
        border-radius: 4px;
        padding: 8px 12px;
    }}

    .roadmap-badge {{
        font-family: 'EB Garamond', Georgia, serif;
        font-size: 14pt;
        font-weight: 700;
        color: #00205B;
        line-height: 1;
        min-width: 24px;
    }}

    .roadmap-content {{
        flex: 1;
    }}

    .roadmap-lever {{
        font-family: 'Inter', sans-serif;
        font-size: 9.5pt;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 2px;
    }}

    .roadmap-desc {{
        font-size: 9pt;
        color: #334155;
        line-height: 1.35;
    }}

    .editorial-body ul, .editorial-body ol {{
        margin: 6px 0 12px 0;
        padding-left: 18px;
    }}

    .editorial-body li {{
        margin-bottom: 4px;
        line-height: {body_lh};
        color: {COLOR_TEXT_BODY};
    }}

    .methodology-note {{
        background: #FAFCFE;
        border: 1px solid #E2E8F0;
        border-radius: 4px;
        padding: 8px 12px;
        font-size: 8pt;
        color: #475569;
        font-style: italic;
        margin-top: 14px;
        line-height: 1.35;
    }}

    .methodology-tag {{
        font-style: normal;
        font-weight: 700;
        color: #00205B;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }}

    .exhibit-card {{
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 20px;
        page-break-inside: avoid;
        overflow: hidden;
    }}

    .exhibit-header {{
        background: #f8fafc;
        border-bottom: 1px solid #e2e8f0;
        padding: 7px 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }}

    .exhibit-tag-group {{
        display: flex;
        align-items: center;
        gap: 8px;
    }}

    .exhibit-pill {{
        background: #00205B;
        color: #ffffff;
        font-size: 7.5pt;
        font-weight: 700;
        padding: 2px 7px;
        border-radius: 3px;
        letter-spacing: 0.05em;
    }}

    .exhibit-title {{
        font-family: 'EB Garamond', Georgia, serif;
        font-size: 11pt;
        font-weight: 700;
        color: #0f172a;
    }}

    .exhibit-type-badge {{
        font-size: 7pt;
        font-weight: 600;
        color: #64748b;
        background: #e2e8f0;
        padding: 1px 6px;
        border-radius: 3px;
        letter-spacing: 0.04em;
    }}

    .chart-frame {{
        background: #ffffff;
        padding: 8px 10px 4px 10px;
        text-align: center;
    }}

    .chart-frame img {{
        max-width: 100%;
        max-height: 72mm;
        width: auto;
        height: auto;
        margin: 0 auto;
        display: block;
    }}

    .strategic-takeaway {{
        background: #f1f5f9;
        border-top: 1px solid #e2e8f0;
        border-left: 3.5px solid #00205B;
        padding: 8px 12px;
        font-size: 8.8pt;
        color: #334155;
        line-height: 1.4;
    }}

    .takeaway-badge {{
        font-size: 7pt;
        font-weight: 700;
        color: #00205B;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 3px;
    }}

    .strategic-takeaway p {{
        margin: 0;
    }}

    .strategic-takeaway strong {{
        color: #0f172a;
        font-weight: 600;
    }}

    .memo-signature-container {{
        margin-top: 26px;
        display: flex;
        justify-content: flex-end;
        page-break-inside: avoid;
    }}

    .memo-signature-box {{
        border-top: 1.5px solid #00205B;
        padding-top: 8px;
        text-align: right;
        min-width: 240px;
    }}

    .sig-seal {{
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 4px;
        margin-bottom: 4px;
    }}

    .sig-crest {{
        color: #D97706;
        font-size: 9pt;
    }}

    .sig-meta {{
        font-size: 6.5pt;
        font-weight: 700;
        color: #64748B;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }}

    .sig-name {{
        font-family: 'EB Garamond', Georgia, serif;
        font-style: italic;
        font-size: 14pt;
        font-weight: 700;
        color: #00205B;
        margin-bottom: 2px;
    }}

    .sig-role {{
        font-family: 'Inter', -apple-system, sans-serif;
        font-size: 8.5pt;
        font-weight: 600;
        color: #334155;
        line-height: 1.25;
    }}

    .sig-credentials {{
        font-family: 'Inter', sans-serif;
        font-size: 7pt;
        color: #64748B;
        margin-top: 3px;
        letter-spacing: 0.02em;
    }}

    @media print {{
        body {{
            background: #ffffff;
            padding: 0;
        }}
        .report-page {{
            border: none;
            box-shadow: none;
            padding: 0;
            max-width: 100%;
        }}
        .exhibit-card {{
            page-break-inside: avoid;
        }}
        .kpi-container {{
            page-break-inside: avoid;
        }}
        .memo-signature-container {{
            page-break-inside: avoid;
        }}
        .roadmap-card {{
            page-break-inside: avoid;
        }}
    }}
</style>"""
