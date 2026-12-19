"""
Package di Reporting Esecutivo e Compilazione PDF per Data Factory OS.
"""

from worker.reporting.reporter import ExecutiveReporter
from worker.reporting.pdf_compiler import find_headless_browser, compile_pdf
from worker.reporting.html_template import build_mckinsey_html, spec_to_narrative_html
from worker.reporting.quarto_bridge import (
    build_brand_yaml_content,
    compile_r_deliverable,
    export_r_deliverable_context,
    find_quarto,
    find_rscript,
    sync_brand_tokens_yaml,
)
from worker.reporting.text_sanitizer import (
    sanitize_excessive_bold,
    italicize_in_text_citations,
    clean_corporate_slop,
    strip_code_jargon,
    strip_bureaucratic_headers,
)

__all__ = [
    "ExecutiveReporter",
    "find_headless_browser",
    "compile_pdf",
    "build_mckinsey_html",
    "spec_to_narrative_html",
    "build_brand_yaml_content",
    "sync_brand_tokens_yaml",
    "export_r_deliverable_context",
    "find_rscript",
    "find_quarto",
    "compile_r_deliverable",
    "sanitize_excessive_bold",
    "italicize_in_text_citations",
    "clean_corporate_slop",
    "strip_code_jargon",
    "strip_bureaucratic_headers",
]
