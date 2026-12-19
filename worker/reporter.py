"""
Shim di retrocompatibilita per worker.reporter.
Reindirizza in modo trasparente al package modulare worker.reporting.
"""

from worker.reporting import (
    ExecutiveReporter,
    find_headless_browser,
    compile_pdf,
    build_mckinsey_html,
    spec_to_narrative_html,
    sanitize_excessive_bold as _sanitize_excessive_bold,
    clean_corporate_slop as _clean_corporate_slop,
    strip_code_jargon as _strip_code_jargon,
)

__all__ = [
    "ExecutiveReporter",
    "find_headless_browser",
    "compile_pdf",
    "build_mckinsey_html",
    "spec_to_narrative_html",
    "_sanitize_excessive_bold",
    "_clean_corporate_slop",
    "_strip_code_jargon",
]
