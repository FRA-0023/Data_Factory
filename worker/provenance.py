"""
Risoluzione deterministica di puntatori di provenienza ({{dossier.<path>}}) ed estrazione esaustiva
delle grandezze numeriche certificate dall'EconometricDossier per prevenire statistiche fantasma.
"""

from __future__ import annotations

import bisect
import math
import re
from typing import Any, List, Optional, Tuple

from pydantic import BaseModel

from worker.contracts import (
    DeliverableSection,
    DeliverableSpec,
    DynamicKPIItem,
    EconometricDossier,
    EconometricExhibitPlan,
    RoadmapItem,
    TableSpec,
)

PROVENANCE_TOKEN_RE = re.compile(
    r"\{\{\s*dossier\.([a-zA-Z0-9_.\[\]\-]+)(?:\|([a-zA-Z0-9_.%]+))?\s*\}\}"
)
_SEGMENT_RE = re.compile(r"([a-zA-Z0-9_\-]+)(?:\[([^\]]+)\])?")
_LOOKUP_KEYS = ("term", "feature", "column", "id", "rq_id", "label", "category", "segment_name")


def extract_provenance_tokens(text: str) -> List[Tuple[str, str, Optional[str]]]:
    """Estrae tutte le triple (token_intero, path_dossier, formato_opzionale) presenti nel testo."""
    return [(m.group(0), m.group(1), m.group(2)) for m in PROVENANCE_TOKEN_RE.finditer(text or "")]


def resolve_dossier_path(dossier: EconometricDossier, path_expr: str) -> Tuple[bool, Any]:
    """
    Naviga in sola lettura la gerarchia dell'EconometricDossier senza ricorrere a eval dinamico.
    Supporta indici interi (coefficients[1]) e chiavi semantiche (coefficients[discount]).
    """
    current: Any = dossier
    parts = [p for p in path_expr.strip().split(".") if p]
    if not parts:
        return False, None

    for part in parts:
        m = _SEGMENT_RE.fullmatch(part)
        if not m:
            return False, None
        attr_name, selector = m.group(1), m.group(2)

        if attr_name.startswith("_"):
            return False, None

        if isinstance(current, dict):
            if attr_name in current:
                current = current[attr_name]
            else:
                matched_key = next((k for k in current if str(k).lower() == attr_name.lower()), None)
                if matched_key is None:
                    return False, None
                current = current[matched_key]
        elif isinstance(current, BaseModel):
            model_fields = type(current).model_fields
            computed_fields = type(current).model_computed_fields
            if attr_name not in model_fields and attr_name not in computed_fields:
                return False, None
            current = getattr(current, attr_name)
        elif hasattr(current, attr_name):
            val = getattr(current, attr_name)
            if callable(val):
                return False, None
            current = val
        else:
            return False, None

        if current is None:
            return False, None

        if selector is not None:
            sel = selector.strip().strip("'\"")
            if isinstance(current, (list, tuple)):
                if re.fullmatch(r"-?\d+", sel):
                    idx = int(sel)
                    if -len(current) <= idx < len(current):
                        current = current[idx]
                    else:
                        return False, None
                else:
                    found = None
                    for item in current:
                        for lk in _LOOKUP_KEYS:
                            val = item.get(lk) if isinstance(item, dict) else getattr(item, lk, None)
                            if val is not None and str(val).lower() == sel.lower():
                                found = item
                                break
                        if found is not None:
                            break
                    if found is None:
                        return False, None
                    current = found
            elif isinstance(current, dict):
                if sel in current:
                    current = current[sel]
                else:
                    matched_key = next((k for k in current if str(k).lower() == sel.lower()), None)
                    if matched_key is None:
                        return False, None
                    current = current[matched_key]
            else:
                return False, None

        if current is None:
            return False, None

    return True, current


def format_p_value(val: float, threshold: float = 0.001, decimals: int = 4, lang: str = "it") -> str:
    """Formatta un p-value con soglia adattiva: '< 0.001' sotto soglia, '= 0.0022' altrimenti."""
    if math.isnan(val) or math.isinf(val):
        return "N/D" if lang == "it" else "N/A"
    if val < threshold:
        thresh_s = f"{threshold:.3f}".replace(".", ",") if lang == "it" else f"{threshold:.3f}"
        return f"< {thresh_s}"
    num_s = f"{val:.{decimals}f}"
    if lang == "it":
        num_s = num_s.replace(".", ",")
    return f"= {num_s}"


def format_provenance_value(val: Any, fmt: Optional[str] = None, lang: str = "it") -> str:
    """Formatta un valore scalare risolto dal dossier rispettando le convenzioni numeriche della lingua."""
    if isinstance(val, str):
        return val
    if isinstance(val, bool):
        return ("vero" if val else "falso") if lang == "it" else ("true" if val else "false")
    if isinstance(val, int):
        if fmt == "raw":
            return str(val)
        s = f"{val:,}"
        return s.replace(",", ".") if lang == "it" else s
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return "N/D" if lang == "it" else "N/A"
        if fmt in ("p", "pval", "p_val"):
            return format_p_value(val, lang=lang)
        if fmt == "raw":
            return str(val)
        if fmt == "int":
            s = f"{int(round(val)):,}"
            return s.replace(",", ".") if lang == "it" else s
        if fmt == "pct":
            num_s = f"{val:.1f}"
            return (num_s.replace(".", ",") if lang == "it" else num_s) + "%"
        if fmt and re.fullmatch(r"\.\d+f", fmt):
            num_s = format(val, fmt)
            return num_s.replace(".", ",") if lang == "it" else num_s

        # Precisione adattiva: preserva i decimali significativi per p-value o elasticita ridotte
        abs_v = abs(val)
        if 0.0 < abs_v < 0.01:
            num_s = f"{val:.4f}"
        elif abs_v >= 1000.0:
            s = f"{val:,.1f}"
            return s.replace(",", "_").replace(".", ",").replace("_", ".") if lang == "it" else s
        else:
            num_s = f"{val:.2f}"
        return num_s.replace(".", ",") if lang == "it" else num_s

    return str(val)


def interpolate_text(text: str, dossier: EconometricDossier, lang: str = "it") -> Tuple[str, List[str]]:
    """Sostituisce i placeholder {{dossier.<path>}} restituendo il testo risolto e i puntatori falliti."""
    if not text or "{{" not in text:
        return text, []

    unresolved: List[str] = []

    def _repl(match: re.Match) -> str:
        full_tok, path_expr, fmt = match.group(0), match.group(1), match.group(2)
        ok, val = resolve_dossier_path(dossier, path_expr)
        if not ok:
            unresolved.append(full_tok)
            return full_tok
        return format_provenance_value(val, fmt=fmt, lang=lang)

    resolved = PROVENANCE_TOKEN_RE.sub(_repl, text)
    return resolved, unresolved


def resolve_deliverable_spec(spec: DeliverableSpec, dossier: EconometricDossier) -> DeliverableSpec:
    """Risolve in modo immutabile tutti i puntatori simbolici di un DeliverableSpec sul dossier fornito."""
    lang = spec.lang

    def _res(s: Optional[str]) -> Optional[str]:
        if s is None:
            return None
        out, _ = interpolate_text(s, dossier, lang=lang)
        return out

    new_kpis = [
        DynamicKPIItem(
            label=_res(k.label) or "",
            sub=_res(k.sub) or "",
            value=_res(k.value) or "",
        )
        for k in spec.kpis
    ]

    new_sections: List[DeliverableSection] = []
    for sec in spec.sections:
        new_table = None
        if sec.table:
            new_table = TableSpec(
                caption=_res(sec.table.caption) or "",
                headers=[_res(h) or "" for h in sec.table.headers],
                rows=[[_res(cell) or "" for cell in row] for row in sec.table.rows],
                note=_res(sec.table.note),
            )
        new_sections.append(
            DeliverableSection(
                heading=_res(sec.heading) or "",
                paragraphs=[_res(p) or "" for p in sec.paragraphs],
                table=new_table,
                exhibit_refs=list(sec.exhibit_refs),
            )
        )

    new_roadmap = [
        RoadmapItem(
            lever=_res(r.lever) or "",
            prescription=_res(r.prescription) or "",
        )
        for r in spec.roadmap
    ]

    new_exhibits: List[EconometricExhibitPlan] = []
    for ex in spec.exhibits:
        ex_copy = ex.model_copy(
            update={
                "title": _res(ex.title) or "",
                "takeaway": _res(ex.takeaway) or "",
            }
        )
        new_exhibits.append(ex_copy)

    return spec.model_copy(
        update={
            "title": _res(spec.title) or "",
            "preheader": _res(spec.preheader),
            "kpis": new_kpis,
            "sections": new_sections,
            "roadmap_heading": _res(spec.roadmap_heading),
            "roadmap": new_roadmap,
            "exhibits": new_exhibits,
            "methodology_note": _res(spec.methodology_note),
        }
    )


def parse_number_candidates(raw: str) -> List[float]:
    """
    Genera tutte le interpretazioni numeriche plausibili di una stringa localizzata IT/EN
    (inclusi suffissi di scala k/M) per azzerare falsi positivi tra separatori delle migliaia e decimali.
    """
    s = raw.strip()
    multiplier = 1.0
    if s and s[-1] in ("k", "K"):
        multiplier = 1_000.0
        s = s[:-1].strip()
    elif s and s[-1] in ("m", "M"):
        multiplier = 1_000_000.0
        s = s[:-1].strip()

    s = re.sub(r"[^\d.,\-+]", "", s)
    if not s or s in ("-", "+", ".", ","):
        return []

    candidates: List[float] = []
    try:
        if "," in s and "." in s:
            if s.rfind(",") > s.rfind("."):
                # Formato europeo 1.250,50
                candidates.append(float(s.replace(".", "").replace(",", ".")) * multiplier)
            else:
                # Formato anglosassone 1,250.50
                candidates.append(float(s.replace(",", "")) * multiplier)
        elif "," in s:
            if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+", s):
                candidates.append(float(s.replace(",", "")) * multiplier)
            candidates.append(float(s.replace(",", ".")) * multiplier)
        elif "." in s:
            if re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3})+", s):
                candidates.append(float(s.replace(".", "")) * multiplier)
            candidates.append(float(s) * multiplier)
        else:
            candidates.append(float(s) * multiplier)
    except ValueError:
        return []

    return [c for c in candidates if math.isfinite(c)]


_NON_METRIC_STRING_KEYS = frozenset({
    "decision_rationale",
    "summary_text",
    "rationale",
    "period",
    "where",
    "detail",
    "methodology_note",
    "context",
    "label",
})


def harvest_dossier_numbers(dossier: EconometricDossier) -> List[float]:
    """
    Raccoglie ricorsivamente ogni scalare numerico certificato nel dossier (incluse le forme scalate
    in migliaia, milioni e punti percentuali) escludendo campi testuali discorsivi o date che
    inquinerebbero il pool numerico con interi spuri.
    """
    raw_dump = dossier.model_dump(
        exclude={"schema_mapping", "human_labels", "recommended_exhibits", "sample_sha256", "dataset_name"}
    )
    collected: List[float] = []

    def _walk(node: Any, key_hint: str = "") -> None:
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, (int, float)):
            v = float(node)
            if math.isfinite(v):
                collected.append(v)
                collected.append(abs(v))
                if abs(v) <= 1.0:
                    collected.append(v * 100.0)
                    collected.append(abs(v) * 100.0)
                if abs(v) >= 1_000.0:
                    collected.append(v / 1_000.0)
                    collected.append(abs(v) / 1_000.0)
                if abs(v) >= 1_000_000.0:
                    collected.append(v / 1_000_000.0)
                    collected.append(abs(v) / 1_000_000.0)
        elif isinstance(node, str):
            if key_hint in _NON_METRIC_STRING_KEYS:
                return
            for tok in re.findall(r"[-+]?\d+(?:[.,]\d+)*(?:[eE][+-]?\d+)?(?:\s?[kKmM])?", node):
                if "e" in tok.lower():
                    try:
                        sci_v = float(tok.replace(",", "."))
                        if math.isfinite(sci_v):
                            collected.append(sci_v)
                            collected.append(abs(sci_v))
                    except ValueError:
                        pass
                    continue
                for c in parse_number_candidates(tok):
                    collected.append(c)
                    collected.append(abs(c))
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(v, str(k))
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item, key_hint)

    _walk(raw_dump)
    return sorted(set(collected))


def matches_allowed_number(candidates: List[float], allowed: List[float]) -> bool:
    """
    Verifica se almeno un'interpretazione del numero citato coincide con un dato reale del dossier.
    Scala la tolleranza sulla magnitudine per impedire che p-value o elasticità ridotte (es. 0.05)
    approvino falsi positivi lontani un ordine di grandezza (es. 0.12 o 0.01).
    """
    if not allowed or not candidates:
        return False
    # Supporta sia liste già ordinate (da harvest_dossier_numbers) sia liste arbitrarie passate nei test
    sorted_allowed = allowed if all(allowed[i] <= allowed[i + 1] for i in range(len(allowed) - 1)) else sorted(allowed)
    for c in candidates:
        tol_c = 0.0055 if abs(c) < 1.0 else max(0.06, 0.015 * abs(c))
        lo = bisect.bisect_left(sorted_allowed, c - tol_c * 1.1 - 1e-6)
        hi = bisect.bisect_right(sorted_allowed, c + tol_c * 1.1 + 1e-6)
        for idx in range(max(0, lo - 1), min(len(sorted_allowed), hi + 1)):
            a = sorted_allowed[idx]
            scale = max(abs(c), abs(a))
            tol = max(0.0055, 0.02 * abs(a)) if scale < 1.0 else max(0.06, 0.015 * abs(a))
            if abs(c - a) <= tol:
                return True
    return False


_P_KEY_RE = re.compile(r"(?:^p_?val(?:ue)?$|_p_?val(?:ue)?$|_p$)", re.IGNORECASE)


def harvest_dossier_p_values(dossier: EconometricDossier) -> List[float]:
    """Estrae tutti i p-value certificati dal dossier per verificare disuguaglianze testuali (es. p < 0.001)."""
    raw_dump = dossier.model_dump(
        exclude={"schema_mapping", "human_labels", "recommended_exhibits", "sample_sha256", "dataset_name"}
    )
    pvals: List[float] = []

    def _walk(node: Any, key_hint: str = "") -> None:
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, (int, float)):
            v = float(node)
            if math.isfinite(v) and 0.0 <= v <= 1.0 and _P_KEY_RE.search(key_hint):
                pvals.append(v)
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(v, str(k))
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item, key_hint)

    _walk(raw_dump)
    return pvals


def harvest_dossier_term_p_values(dossier: EconometricDossier) -> dict[str, List[float]]:
    """Mappa ciascun termine econometrico (es. 'unc') alla lista dei suoi p-value certificati nel dossier."""
    raw_dump = dossier.model_dump(
        exclude={"schema_mapping", "human_labels", "recommended_exhibits", "sample_sha256", "dataset_name"}
    )
    by_term: dict[str, List[float]] = {}

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            term_val = node.get("term") or node.get("feature") or node.get("variable")
            pv = node.get("p_value")
            if isinstance(term_val, str) and isinstance(pv, (int, float)) and not isinstance(pv, bool):
                v = float(pv)
                if math.isfinite(v) and 0.0 <= v <= 1.0:
                    by_term.setdefault(term_val.strip().lower(), []).append(v)
            for val in node.values():
                _walk(val)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(raw_dump)
    return by_term
