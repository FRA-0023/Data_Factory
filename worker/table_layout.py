"""
Vincolo di larghezza per le tabelle nei PDF portrait: oltre 6 colonne la tabella viene
trasposta (se le righe rientrano nel limite) oppure spezzata in blocchi che ripetono la prima colonna.
"""

from __future__ import annotations

import re
from typing import List

MAX_COLS = 6

_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
_CELL_RE = re.compile(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", re.DOTALL | re.IGNORECASE)


def _parse(table_html: str) -> List[List[str]]:
    rows = []
    for row in _ROW_RE.findall(table_html):
        cells = [c.strip() for c in _CELL_RE.findall(row)]
        if cells:
            rows.append(cells)
    return rows


def _render(rows: List[List[str]], css_class: str = "") -> str:
    cls = f' class="{css_class}"' if css_class else ""
    head = "".join(f"<th>{c}</th>" for c in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[1:])
    return f"<table{cls}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def limit_table_columns(rows: List[List[str]], max_cols: int = MAX_COLS) -> List[List[List[str]]]:
    """Restituisce una o più tabelle (liste di righe) con al massimo max_cols colonne ciascuna."""
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    if width <= max_cols:
        return [rows]
    if len(rows) <= max_cols:
        return [[list(col) for col in zip(*rows)]]
    blocks = []
    step = max_cols - 1
    for start in range(1, width, step):
        idx = [0] + list(range(start, min(start + step, width)))
        blocks.append([[r[i] for i in idx] for r in rows])
    return blocks


def enforce_table_column_limit_html(html: str, max_cols: int = MAX_COLS) -> str:
    """Applica il limite di colonne a ogni tabella HTML presente nel documento."""
    def _fix(match: re.Match) -> str:
        rows = _parse(match.group(0))
        if not rows or max(len(r) for r in rows) <= max_cols:
            return match.group(0)
        cls = re.search(r'class="([^"]*)"', match.group(0))
        css = cls.group(1) if cls else ""
        return "".join(_render(b, css) for b in limit_table_columns(rows, max_cols))

    return _TABLE_RE.sub(_fix, html)
