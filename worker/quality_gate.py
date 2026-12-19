"""
Quality gate editoriale e statistico: verifica deterministica di un DeliverableSpec (o di un testo Markdown)
prima della compilazione e del PDF dopo la compilazione, con risoluzione dei puntatori di provenienza
e blocco integrale delle statistiche fantasma su percentuali, valute e parametri econometrici.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from worker.contracts import (
    AnalysisObjective,
    AudienceProfile,
    DeliverableSpec,
    EconometricDossier,
    IdentificationRegime,
    get_audience_editorial_style,
)
from worker.provenance import (
    PROVENANCE_TOKEN_RE,
    extract_provenance_tokens,
    harvest_dossier_numbers,
    harvest_dossier_p_values,
    harvest_dossier_term_p_values,
    matches_allowed_number,
    parse_number_candidates,
    resolve_deliverable_spec,
    resolve_dossier_path,
)

NEGATIVE_CONTRAST = [
    r"\bnon\s+(?:è|e'|sono|era|erano|sarà)\b[^.\n]{0,80}[,;]?\s*\b(?:ma|bensì|bensi)\b",
    r"\b(?:isn't|aren't|is not|are not|was not|were not)\b[^.\n]{0,80}[,;]?\s*\b(?:but|rather)\b",
    r"\bnot\s+(?:just|only|merely)\b[^.\n]{0,60}\bbut\b",
]
PAREN_DASH = [r"\s[-–—]\s[^.\n]{1,80}\s[-–—]\s", r"&mdash;", r"\u2014"]
BUZZWORDS = [
    "seamless", "cutting-edge", "game-changer", "moat", "zero-permission", "dual-yield",
    "gioca un ruolo cruciale", "navigare il panorama", "è fondamentale notare", "in un mondo in cui",
    "ecco il punto", "quello che nessuno ti dice",
]
CAUSAL_OVERCLAIM = [
    "dimostra che", "conferma il reato", "prova che", "causa diretta", "è la causa",
    "proves that", "demonstrates that", "systematically inflate", "public wealth extraction",
    "permanent structural surcharge", "provides no insulation", "establishes that",
    "confirms the structural stability", "eliminates sample selection bias",
    "eliminating sample selection bias", "rumore bianco confermato", "genuine white noise",
    "residuals are white noise", "i residui sono rumore bianco",
]
SNAKE_CASE = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")
FILE_EXT = re.compile(r"\b[\w\-]+\.(?:csv|parquet|xlsx|dta|feather)\b", re.IGNORECASE)
FUNCTION_CALL = re.compile(r"\b(?!(?:min|max|ln|exp|sin|cos)\b)[a-zA-Z_][a-zA-Z0-9_]{2,}\s*\(\s*\)", re.IGNORECASE)
KNOWN_CODE_ROUTINES = [
    r"\b(?:selectADL|dynlm|compute_irf|boot_irf|long_run_adl|read_csv|to_datetime|adfuller|kpss|coint|ols)\s*\(",
    r"\b(?:pd|np|scipy|statsmodels|sklearn)\.[a-zA-Z_]\w*",
]
BUREAUCRATIC_HEADER_PATTERNS = [
    re.compile(
        r"(?im)^\s*(?:#{1,6}\s+)?\*\*(?:interpretation\s+of|interpretazione\s+(?:della|del|di|dei)|synthesis\s+of|sintesi\s+(?:della|del|dei|delle|di)|caution\s+on|attenzione\s+su|evidenza\s+empirica|azione\s+raccomandata|implicazione\s+strategica|commento\s+ai\s+dati|empirical\s+evidence|recommended\s+action)\b[^*]*\*\*",
    ),
    re.compile(
        r"(?im)^\s*(?:#{1,6}\s+)?(?:interpretation\s+of|interpretazione\s+(?:della|del|di|dei)|synthesis\s+of|sintesi\s+(?:della|del|dei|delle|di)|caution\s+on|attenzione\s+su|evidenza\s+empirica|azione\s+raccomandata|implicazione\s+strategica|commento\s+ai\s+dati|empirical\s+evidence|recommended\s+action)\b[^:\n]*:",
    ),
]
BOLD = re.compile(r"\*\*(.+?)\*\*|<strong>(.+?)</strong>", re.DOTALL)

_PCT_CLAIM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?\s?%")
_METHOD_CI_CONTEXT_RE = re.compile(
    r"(?:confidenza|confidence|ic|ci|intervallo|livello|alpha|winsor\w*)\s*(?:al|del|at|of|=)?\s*[-+]?\d+(?:[.,]\d+)?\s?%"
    r"|[-+]?\d+(?:[.,]\d+)?\s?%\s*(?:ci|ic|confidence|confidenza)",
    re.IGNORECASE,
)
_CURRENCY_PREFIX_RE = re.compile(r"(?:€|\$|£|\bEUR\b|\bUSD\b)\s*([-+]?\d+(?:[.,]\d+)*(?:\s?[kKmM])?)")
_CURRENCY_SUFFIX_RE = re.compile(r"([-+]?\d+(?:[.,]\d+)*(?:\s?[kKmM])?)\s*(?:€|\$|£|\bEUR\b|\bUSD\b|\bMW\b)")
_STAT_PARAM_RE = re.compile(
    r"(?:"
    r"(?:\\[a-zA-Z]+(?:_\{?[0-9a-zA-Z\\]+\}?)?|\b(?:p-value|p_value|rho|R2|R²|beta|ATT|LATE|Gini|HHI|VIF|delta|RMSE|RMSEs|MAE|MAPE|sMAPE|AIC|BIC|HQIC|LR|DW|SE|tau_[0-9a-z]+|phi_[0-9a-z]+)\b)"
    r"\s*(?:=|≈|~|pari a|intorno a|attorno a|circa|equal to|at|around|approximately|concentrated around|of(?:\s+(?:approximately|around|about))?)"
    r"|\b(?:p|r|t|z|F|Q)\b\s*(?:=|≈|~|pari a|equal to)"
    r")\s*([-+]?\d+(?:[.,]\d+)*(?:e[-+]?\d+)?)",
    re.IGNORECASE,
)
_P_INEQUALITY_RE = re.compile(
    r"\b(?:p-value|p_value|p\s*-?\s*val|p)\s*(<=|>=|<|>|≤|≥)\s*"
    r"(0[.,]\d+|10\^\{?(-?\d+)\}?|\d+(?:[.,]\d+)?e[-+]?\d+)",
    re.IGNORECASE,
)


def _parse_p_bound(m: re.Match) -> Optional[float]:
    if m.group(3):
        try:
            return 10.0 ** int(m.group(3))
        except ValueError:
            return None
    raw = m.group(2).replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        return None


def _inequality_holds(val: float, op: str, bound: float) -> bool:
    if op == "<":
        return val < bound
    if op in ("<=", "≤"):
        return val <= bound
    if op == ">":
        return val > bound
    if op in (">=", "≥"):
        return val >= bound
    return False


def _spec_text(spec: DeliverableSpec) -> Dict[str, str]:
    chunks: Dict[str, str] = {"title": spec.title}
    if spec.preheader:
        chunks["preheader"] = spec.preheader
    for i, k in enumerate(spec.kpis):
        chunks[f"kpi[{i}]"] = f"{k.label} {k.sub} {k.value}"
    for i, sec in enumerate(spec.sections):
        table_txt = ""
        if sec.table:
            rows_txt = " ".join(" ".join(r) for r in sec.table.rows)
            table_txt = f" {sec.table.caption} {' '.join(sec.table.headers)} {rows_txt} {sec.table.note or ''}"
        chunks[f"section[{i}]"] = f"{sec.heading} {' '.join(sec.paragraphs)}{table_txt}".strip()
    for i, r in enumerate(spec.roadmap):
        chunks[f"roadmap[{i}]"] = f"{r.lever}. {r.prescription}"
    for i, e in enumerate(spec.exhibits):
        chunks[f"exhibit[{i}]"] = f"{e.title} {e.takeaway}"
    if spec.methodology_note:
        chunks["methodology"] = spec.methodology_note
    return chunks


_NEGATION_WINDOW_RE = re.compile(
    r"\b(?:non|not|never|cannot|can't|no|nessun[ao]?|senza|lungi\s+dal|does\s+not|do\s+not|did\s+not|doesn't|don't|didn't|fail\s+to|fails\s+to|neither|nor)\b",
    re.IGNORECASE,
)


def _is_negated_in_window(text_lower: str, match_start: int, window: int = 35) -> bool:
    """Verifica se una frase potenzialmente assertiva è preceduta da una negazione esplicita nella stessa proposizione."""
    prefix = text_lower[max(0, match_start - window):match_start]
    # Arresta la finestra al confine di frase o proposizione precedente per evitare falsi match da frasi contigue.
    last_sep = max(prefix.rfind("."), prefix.rfind(";"), prefix.rfind("\n"))
    if last_sep != -1:
        prefix = prefix[last_sep + 1:]
    return bool(_NEGATION_WINDOW_RE.search(prefix))


def verify_markdown_text(
    text: str,
    where: str = "text",
    max_bold_pct: float = 5.0,
    allow_backtick_identifiers: bool = False,
) -> List[Dict[str, str]]:
    """Applica i controlli lessicali e tipografici a un singolo blocco di testo."""
    issues: List[Dict[str, str]] = []
    # Rimuove eventuali token di provenienza prima del controllo snake_case per evitare falsi positivi sui path JSON
    clean_for_lex = PROVENANCE_TOKEN_RE.sub("0", text)
    low = clean_for_lex.lower()

    def add(rule: str, detail: str) -> None:
        issues.append({"where": where, "rule": rule, "detail": detail})

    for pat in NEGATIVE_CONTRAST:
        m = re.search(pat, low)
        if m:
            add("negative_contrast", m.group(0)[:100])
    for pat in PAREN_DASH:
        m = re.search(pat, clean_for_lex)
        if m:
            add("parenthetical_dash", m.group(0)[:100].strip())
    for word in BUZZWORDS:
        if word in low:
            add("buzzword", word)
    for phrase in CAUSAL_OVERCLAIM:
        for m in re.finditer(re.escape(phrase), low):
            if not _is_negated_in_window(low, m.start()):
                add("causal_overclaim", phrase)
                break

    code_check_text = re.sub(r"`[^`]+`", " ", clean_for_lex) if allow_backtick_identifiers else clean_for_lex
    plain = BOLD.sub(lambda m: m.group(1) or m.group(2) or "", code_check_text)
    for m in SNAKE_CASE.finditer(plain):
        add("raw_identifier", m.group(0))
        break
    m = FILE_EXT.search(clean_for_lex)
    if m:
        add("source_filename", m.group(0))
    for pat in KNOWN_CODE_ROUTINES:
        m = re.search(pat, code_check_text, re.IGNORECASE)
        if m:
            add("code_jargon", m.group(0))
            break
    m = FUNCTION_CALL.search(code_check_text)
    if m:
        add("code_jargon", m.group(0))
    for header_pat in BUREAUCRATIC_HEADER_PATTERNS:
        m = header_pat.search(clean_for_lex)
        if m:
            add("bureaucratic_header", m.group(0).strip())
            break
    words = len(re.findall(r"\w+", clean_for_lex))
    bold_words = sum(len(re.findall(r"\w+", (b[0] or b[1]))) for b in BOLD.findall(clean_for_lex))
    if words >= 40 and 100.0 * bold_words / words > max_bold_pct:
        add("bold_density", f"{100.0 * bold_words / words:.1f}% > {max_bold_pct}%")
    return issues


def _check_p_inequalities(
    where: str,
    text: str,
    term_p_values: Optional[Dict[str, List[float]]] = None,
    global_p_values: Optional[List[float]] = None,
    rule_name: str = "ghost_statistic",
) -> List[Dict[str, str]]:
    """Verifica che le disuguaglianze p-value (es. 'p < 0.001') siano soddisfatte dai valori certificati."""
    issues: List[Dict[str, str]] = []
    if not term_p_values and not global_p_values:
        return issues

    for m in _P_INEQUALITY_RE.finditer(text):
        op = m.group(1)
        bound = _parse_p_bound(m)
        if bound is None:
            continue
        win_start = max(0, m.start() - 120)
        # Ignora i punti decimali (es. -277.99) nella ricerca del confine di frase precedente
        sent_breaks = [
            win_start + b.end()
            for b in re.finditer(r"(?<!\d)\.(?!\d)|\n", text[win_start : m.start()])
        ]
        if sent_breaks:
            win_start = sent_breaks[-1]
        win_txt = text[win_start : m.end()].lower()

        matched_terms = [
            t for t in (term_p_values or {})
            if len(t) >= 2 and re.search(r"\b" + re.escape(t) + r"\b", win_txt)
        ]
        if matched_terms and term_p_values:
            if not any(_inequality_holds(pv, op, bound) for t in matched_terms for pv in term_p_values[t]):
                issues.append({
                    "where": where,
                    "rule": rule_name,
                    "detail": f"{m.group(0).strip()} incoerente con p-value certificato per {matched_terms}",
                })
        elif global_p_values and not any(_inequality_holds(pv, op, bound) for pv in global_p_values):
            issues.append({
                "where": where,
                "rule": rule_name,
                "detail": f"{m.group(0).strip()} non soddisfatto da alcun p-value certificato",
            })
    return issues


def _check_numeric_grounding(
    where: str,
    text: str,
    allowed: List[float],
    p_values: Optional[List[float]] = None,
    term_p_values: Optional[Dict[str, List[float]]] = None,
) -> List[Dict[str, str]]:
    """Verifica che percentuali, importi monetari, parametri e disuguaglianze p-value esistano nel dossier."""
    issues: List[Dict[str, str]] = []
    text_no_ci = _METHOD_CI_CONTEXT_RE.sub(" ", text)

    for m in _PCT_CLAIM_RE.finditer(text_no_ci):
        raw_tok = m.group(0)
        cands = parse_number_candidates(raw_tok.replace("%", ""))
        if cands and not matches_allowed_number(cands, allowed):
            issues.append({"where": where, "rule": "ghost_statistic", "detail": raw_tok.strip()})

    for reg in (_CURRENCY_PREFIX_RE, _CURRENCY_SUFFIX_RE):
        for m in reg.finditer(text):
            raw_num = m.group(1)
            cands = parse_number_candidates(raw_num)
            if cands and not matches_allowed_number(cands, allowed):
                issues.append({"where": where, "rule": "ghost_statistic", "detail": m.group(0).strip()})

    for m in _STAT_PARAM_RE.finditer(text):
        raw_num = m.group(1)
        cands = parse_number_candidates(raw_num)
        try:
            sci_val = float(raw_num.replace(",", "."))
            if sci_val not in cands:
                cands.append(sci_val)
        except ValueError:
            pass
        if cands and not matches_allowed_number(cands, allowed):
            issues.append({"where": where, "rule": "ghost_statistic", "detail": m.group(0).strip()})

    issues.extend(_check_p_inequalities(where, text, term_p_values=term_p_values, global_p_values=p_values))
    return issues


_TABLE_META_ROW_RE = re.compile(
    r"^(?:observations|obs\.?|p-value|p value|fixed effects|clustering|adjusted r|within r|sample size|osservazioni|campione)\b",
    re.IGNORECASE,
)
_TABLE_ID_HDR_RE = re.compile(r"\b(?:id|code|codice|cap|zip|isbn|cf|p\.?iva|year|anno)\b", re.IGNORECASE)
_RAW_LARGE_INT_RE = re.compile(r"^\s*\d{5,}\s*$")
_PLACEHOLDER_CELLS = {"", "-", "--", "—", "n/a", "na"}


def verify_deliverable_spec(
    spec: DeliverableSpec,
    dossier: Optional[EconometricDossier] = None,
    max_cols: int = 6,
) -> Dict[str, Any]:
    """
    Verifica completa di puntatori di provenienza, struttura, lessico, tabelle,
    modestia causale e ancoraggio empirico su tutte le famiglie numeriche del dossier.
    """
    issues: List[Dict[str, str]] = []

    raw_chunks = _spec_text(spec)
    for where, text in raw_chunks.items():
        for full_tok, path_expr, _ in extract_provenance_tokens(text):
            if dossier is None:
                issues.append({"where": where, "rule": "unresolved_provenance_pointer", "detail": full_tok})
            else:
                ok, _ = resolve_dossier_path(dossier, path_expr)
                if not ok:
                    issues.append({"where": where, "rule": "unresolved_provenance_pointer", "detail": full_tok})

    evaluated_spec = resolve_deliverable_spec(spec, dossier) if dossier is not None else spec
    eval_chunks = _spec_text(evaluated_spec)

    allow_bt = evaluated_spec.audience_profile == AudienceProfile.TECHNICAL_OPERATIVE
    for where, text in eval_chunks.items():
        if where.startswith("kpi["):
            continue
        issues.extend(verify_markdown_text(text, where, allow_backtick_identifiers=allow_bt))

    for i, sec in enumerate(evaluated_spec.sections):
        if sec.table:
            if len(sec.table.headers) > max_cols:
                issues.append({
                    "where": f"section[{i}].table", "rule": "table_columns",
                    "detail": f"{len(sec.table.headers)} colonne, massimo {max_cols}",
                })
            for r_idx, row in enumerate(sec.table.rows):
                for c_idx, cell in enumerate(row):
                    hdr = sec.table.headers[c_idx] if c_idx < len(sec.table.headers) else ""
                    if not _TABLE_ID_HDR_RE.search(hdr) and _RAW_LARGE_INT_RE.match(str(cell)):
                        issues.append({
                            "where": f"section[{i}].table.row[{r_idx}]",
                            "rule": "unformatted_table_count",
                            "detail": f"Conteggio intero senza separatori delle migliaia nella colonna '{hdr}': '{cell}'",
                        })
                if len(row) >= 3 and _TABLE_META_ROW_RE.match(str(row[0]).strip()):
                    if all(str(c).strip().lower() in _PLACEHOLDER_CELLS for c in row[2:]):
                        issues.append({
                            "where": f"section[{i}].table.row[{r_idx}]",
                            "rule": "blank_trailing_table_cells",
                            "detail": f"Celle vuote o trattini nelle colonne finali per '{row[0]}'; spostare in TableSpec.note",
                        })
        for p in sec.paragraphs:
            if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", p):
                issues.append({"where": f"section[{i}]", "rule": "bullet_in_prose", "detail": p[:60]})

    total_exhibits = len(evaluated_spec.exhibits)
    for where, text in eval_chunks.items():
        if where.startswith("section[") or where.startswith("roadmap["):
            for m_fig in _FIGURE_REF_RE.finditer(text):
                fig_idx = int(m_fig.group(1))
                if total_exhibits > 0 and fig_idx > total_exhibits:
                    issues.append({
                        "where": where,
                        "rule": "invalid_figure_reference",
                        "detail": f"Riferimento a '{m_fig.group(0)}' in prosa ma il deliverable definisce solo {total_exhibits} figure/exhibit.",
                    })

    full_text = " ".join(eval_chunks.values()).lower()
    regime = dossier.identification_regime if dossier else evaluated_spec.identification_regime
    if regime == IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE:
        for term in ("driver causali", "causal driver", "effetto causale", "causal effect"):
            for m in re.finditer(r"\b" + re.escape(term) + r"\b", full_text):
                if not _is_negated_in_window(full_text, m.start()):
                    issues.append({"where": "document", "rule": "causal_modesty", "detail": term})
                    break

    # 1. Verifica termini vietati specifici per audience profile
    style = evaluated_spec.editorial_style or get_audience_editorial_style(
        evaluated_spec.audience_profile, lang=evaluated_spec.lang
    )
    for term in style.forbidden_terms:
        pat = r"\b" + re.escape(term.lower()) + r"\b"
        if re.search(pat, full_text):
            issues.append({
                "where": "document",
                "rule": "audience_forbidden_term",
                "detail": f"{term} (vietato nel profilo {evaluated_spec.audience_profile.value})",
            })

    # 2. Verifica coerenza roadmap per profilo
    if evaluated_spec.audience_profile in (AudienceProfile.ACADEMIC, AudienceProfile.TECHNICAL_OPERATIVE):
        if evaluated_spec.roadmap and not (evaluated_spec.editorial_style and evaluated_spec.editorial_style.show_roadmap):
            issues.append({
                "where": "roadmap",
                "rule": "audience_unwanted_roadmap",
                "detail": f"Roadmap non ammessa nel profilo {evaluated_spec.audience_profile.value}",
            })

    # 3. Verifica scoping epistemico dell'obiettivo analitico
    obj = evaluated_spec.analysis_objective
    if obj == AnalysisObjective.DESCRIPTIVE:
        descriptive_forbidden = [
            "driver causali", "causal driver", "effetto causale", "causal effect",
            "stima di impatto", "impatto causale", "att", "late", "effetto del trattamento",
            "treatment effect", "controfattuale", "counterfactual",
        ]
        for term in descriptive_forbidden:
            pat = r"\b" + re.escape(term.lower()) + r"\b"
            for m in re.finditer(pat, full_text):
                if not _is_negated_in_window(full_text, m.start()):
                    issues.append({
                        "where": "document",
                        "rule": "objective_scoping_violation",
                        "detail": f"Termine causale '{term}' incompatibile con obiettivo {obj.value}",
                    })
                    break

    if dossier:
        allowed = harvest_dossier_numbers(dossier)
        p_vals = harvest_dossier_p_values(dossier)
        term_p_vals = harvest_dossier_term_p_values(dossier)
        for where, text in eval_chunks.items():
            issues.extend(
                _check_numeric_grounding(
                    where, text, allowed, p_values=p_vals, term_p_values=term_p_vals
                )
            )

    return {"passed": not issues, "issues": issues, "issue_count": len(issues)}


COLLAPSED_LIST_PATS = [
    # Riga che inizia con un marcatore elenco puntato e ne contiene un secondo consecutivo sulla stessa riga
    re.compile(r"^\s*[•*]\s+.*?\s+[•*]\s+"),
    # Riga che inizia con '1.' e concatena '2.' sulla medesima riga senza a capo
    re.compile(r"^\s*1\.\s+.*?\s+2\.\s+"),
    # Lista Markdown con trattini collassata dopo due punti per assenza di riga vuota prima dell'elenco
    re.compile(r":\s+[-–]\s+\S.*?\s+[-–]\s+\S"),
]


def verify_pdf_output(
    pdf_path: Path,
    facts_manifest: Optional[Any] = None,
    check_lexical: bool = False,
    max_words_per_page: int = 450,
    min_bytes: int = 5_000,
) -> Dict[str, Any]:
    """
    Controllo deterministico post-render su deliverable PDF vettoriale:
    1. Integrità fisica: esistenza file, firma %PDF-, dimensione minima e conteggio pagine.
    2. Audit tipografico anti-collasso Pandoc: intercetta elenchi compressi su singola riga.
    3. Riconciliazione fatti numerici: segnala confusione tra coefficiente beta grezzo e markup percentuale effettivo.
    4. Filtri lessicali opzionali (se check_lexical=True): contrasti negativi, trattini e buzzword.
    """
    p = Path(pdf_path)
    issues: List[Dict[str, str]] = []
    if not p.exists():
        return {"passed": False, "issues": [{"where": str(p), "rule": "missing_pdf", "detail": "file assente"}], "pages": 0}
    raw = p.read_bytes()
    if not raw.startswith(b"%PDF-"):
        issues.append({"where": p.name, "rule": "pdf_header", "detail": "firma %PDF- assente"})
    if len(raw) < min_bytes:
        issues.append({"where": p.name, "rule": "pdf_size", "detail": f"{len(raw)} byte"})

    # Tentativo di estrazione testuale ad alta fedeltà tramite PyMuPDF
    fitz_mod = None
    try:
        import fitz
        fitz_mod = fitz
    except ImportError:
        pass

    pages = 0
    if fitz_mod is not None:
        try:
            doc = fitz_mod.open(str(p))
            pages = len(doc)
            for page_idx in range(pages):
                page_txt = doc[page_idx].get_text()
                where = f"page[{page_idx + 1}]"

                # 1. Controllo densità parole per pagina
                word_count = len(re.findall(r"\w+", page_txt))
                if word_count > max_words_per_page:
                    issues.append({
                        "where": where,
                        "rule": "page_word_budget",
                        "detail": f"{word_count} parole > budget {max_words_per_page}",
                    })

                # 2. Controllo tipografico anti-collasso Pandoc sugli elenchi
                for line in page_txt.splitlines():
                    clean_l = line.strip()
                    for pat in COLLAPSED_LIST_PATS:
                        if pat.search(clean_l):
                            issues.append({
                                "where": where,
                                "rule": "collapsed_list_marker",
                                "detail": f"Marcatori elenco multipli concatenati su singola riga: '{clean_l[:80]}...'",
                            })

                # 3. Controlli lessicali opzionali
                if check_lexical:
                    issues.extend(verify_markdown_text(page_txt, where=where))

                # 4. Riconciliazione con FactsManifest se fornito
                if facts_manifest is not None:
                    models_dict = getattr(facts_manifest, "models", {})
                    if isinstance(models_dict, dict):
                        manifest_term_p: Dict[str, List[float]] = {}
                        for m_id, m_spec in models_dict.items():
                            coefs = getattr(m_spec, "coefficients", {})
                            if isinstance(coefs, dict):
                                for c_term, c_fact in coefs.items():
                                    pv = getattr(c_fact, "p_value", None)
                                    if isinstance(pv, (int, float)):
                                        manifest_term_p.setdefault(c_term.lower(), []).append(float(pv))
                                    beta = getattr(c_fact, "beta_raw", None)
                                    markup = getattr(c_fact, "implied_markup_pct", None)
                                    if beta is not None and markup is not None:
                                        # Verifica se nel testo compare 'X.XX%' dove X.XX è beta*100 invece del markup effettivo
                                        false_pct = f"{abs(beta) * 100:.2f}%"
                                        if false_pct in page_txt and markup not in page_txt:
                                            issues.append({
                                                "where": where,
                                                "rule": "beta_confused_with_markup",
                                                "detail": (
                                                    f"Nel modello '{m_id}' ({c_term}) è presente '{false_pct}' nel testo: "
                                                    f"coefficiente beta grezzo confuso con markup effettivo '{markup}'"
                                                ),
                                            })
                        if manifest_term_p:
                            issues.extend(
                                _check_p_inequalities(
                                    where,
                                    page_txt,
                                    term_p_values=manifest_term_p,
                                    rule_name="p_value_inequality_mismatch",
                                )
                            )
        except Exception as e:
            issues.append({"where": p.name, "rule": "pdf_read_error", "detail": str(e)})
    else:
        # Fallback senza PyMuPDF
        pages = len(re.findall(rb"/Type\s*/Page(?!s)\b", raw))

    if pages == 0:
        issues.append({"where": p.name, "rule": "pdf_pages", "detail": "nessuna pagina rilevata"})

    return {"passed": not issues, "issues": issues, "pages": pages, "issue_count": len(issues)}


_RMD_INLINE_RE = re.compile(r"`(?:r|python)\s+[^`]+`")
_RMD_PARAM_HARDCODED_RE = re.compile(
    r"(?:"
    r"(?:\\(?:beta|tau|phi)(?:_\{?[0-9a-zA-Z\\]+\}?)?|beta|SE|\\text\{SE\}|p-value|p_value|RMSE|RMSEs|MAE|AIC|BIC|LR|DW|tau_[0-9a-z]+|phi_[0-9a-z]+)"
    r"\s*(?:=|≈|~|around|approximately|concentrated around|of(?:\s+(?:approximately|around|about))?)\s*[-+]?\d+\.\d+"
    r"|\b(?:p|t|z|F|Q)\s*=\s*[-+]?\d+\.\d{2,}"
    r"|\b(?:p-value|p_value|p\s*-?\s*val|p)\s*(?:<=|>=|<|>|≤|≥)\s*(?:0\.\d{3,}|10\^\{?-?\d+\}?|\d+(?:\.\d+)?e[-+]?\d+)"
    r")",
    re.IGNORECASE,
)
_RMD_WINSOR_PCT_RE = re.compile(
    r"(?:1%\s*(?:-|to|–)\s*99%|1st\s+and\s+99th|95%\s*(?:confidence|CI|IC|confidenza))",
    re.IGNORECASE,
)
_RMD_NAIVE_SE_SUM_RE = re.compile(r"sqrt\s*\(\s*[a-zA-Z0-9_.]+\s*\^\s*2\s*\+\s*[a-zA-Z0-9_.]+\s*\^\s*2\s*\)")
_RMD_RAW_COUNT_VEC_RE = re.compile(
    r"\b(?:Observations|Dropped|Count|Auctions|Records|Sample_Size)\s*=\s*c\(",
    re.IGNORECASE,
)
_RMD_MATH_SUBSCRIPT_RE = re.compile(r"\b([A-Z])_\{?(\d+)\}?\b")
_RMD_PLOT_CALL_RE = re.compile(
    r"\b(?:plot|ggplot|hist|barplot|corrplot|heatmap|pairs|ggpairs|qplot|polygon|autoplot|plot_model)\s*\(",
    re.IGNORECASE,
)
_RMD_FIG_CAP_RE = re.compile(r'\bfig\.cap\s*=', re.IGNORECASE)
_FIGURE_REF_RE = re.compile(r"\b(?:Figure|Figura|Exhibit)\s+(\d+)\b", re.IGNORECASE)


def verify_rmd_provenance(rmd_path: Path, check_lexical: bool = True) -> Dict[str, Any]:
    """
    Audita file R Markdown (.Rmd / .qmd) per prevenire statistiche hardcoded in prosa,
    formule ingenue degli errori standard senza covarianza, formattazione disomogenea di tabelle e assi,
    collisioni notazionali LaTeX/codice e overclaim causali.
    """
    p = Path(rmd_path)
    if not p.exists():
        return {"passed": False, "issues": [{"where": str(p), "rule": "missing_rmd", "detail": "file assente"}], "issue_count": 1}

    text = p.read_text(encoding="utf-8")
    lines = text.splitlines()
    issues: List[Dict[str, str]] = []

    in_yaml = False
    in_chunk = False
    current_chunk_start = 0
    current_chunk_header = ""
    current_chunk_lines: List[str] = []
    prose_lines: List[tuple[int, str]] = []
    chunk_lines: List[tuple[int, str]] = []
    chunks: List[tuple[int, str, str]] = []

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if idx == 1 and stripped == "---":
            in_yaml = True
            continue
        if in_yaml:
            if stripped == "---":
                in_yaml = False
            continue
        if stripped.startswith("```{") or stripped.startswith("```r") or stripped.startswith("```python"):
            in_chunk = True
            current_chunk_start = idx
            current_chunk_header = line
            current_chunk_lines = []
            continue
        if in_chunk:
            if stripped == "```":
                in_chunk = False
                chunks.append((current_chunk_start, current_chunk_header, "\n".join(current_chunk_lines)))
            else:
                chunk_lines.append((idx, line))
                current_chunk_lines.append(line)
            continue
        prose_lines.append((idx, line))

    # Estrae simboli matriciali/vettoriali maiuscoli definiti in LaTeX (es. M_2) per verificare collisioni in prosa
    math_symbols: Dict[str, str] = {}
    total_fig_caps = sum(1 for _, c_hdr, _ in chunks if _RMD_FIG_CAP_RE.search(c_hdr))
    for _, raw_line in prose_lines:
        for math_block in re.findall(r"\$\$?(.*?)\$\$?", raw_line):
            for letter, digits in _RMD_MATH_SUBSCRIPT_RE.findall(math_block):
                math_symbols[f"{letter.lower()}{digits}"] = f"{letter}_{digits}"

    for ln, raw_line in prose_lines:
        where = f"line[{ln}]"
        # Rimuove le espressioni dinamiche inline (`r ...`) prima di cercare numeri statici
        stripped_inline = _RMD_INLINE_RE.sub(" ", raw_line)
        stripped_ci = _METHOD_CI_CONTEXT_RE.sub(" ", _RMD_WINSOR_PCT_RE.sub(" ", stripped_inline))

        for m_fig in _FIGURE_REF_RE.finditer(raw_line):
            fig_idx = int(m_fig.group(1))
            if fig_idx > total_fig_caps:
                issues.append({
                    "where": where,
                    "rule": "unmatched_figure_reference_in_rmd",
                    "detail": (
                        f"Riferimento a '{m_fig.group(0)}' in prosa ma il documento definisce solo "
                        f"{total_fig_caps} figure con didascalia numerata ('fig.cap')."
                    ),
                })

        for m in _PCT_CLAIM_RE.finditer(stripped_ci):
            issues.append({
                "where": where,
                "rule": "hardcoded_percentage_in_rmd_prose",
                "detail": f"Percentuale statica non legata a espressione inline R: '{m.group(0).strip()}'",
            })

        for m in _RMD_PARAM_HARDCODED_RE.finditer(stripped_inline):
            issues.append({
                "where": where,
                "rule": "hardcoded_parameter_in_rmd_prose",
                "detail": f"Parametro econometrico statico in prosa: '{m.group(0).strip()}'",
            })

        if math_symbols:
            prose_no_math = re.sub(r"\$\$?[^$]+\$\$?", " ", stripped_inline)
            for code_tok in re.findall(r"`([a-z]\d+)`", prose_no_math):
                if code_tok in math_symbols:
                    issues.append({
                        "where": where,
                        "rule": "math_notation_case_collision",
                        "detail": (
                            f"Identificatore R '{code_tok}' citato in prosa in collisione con il simbolo "
                            f"matematico '{math_symbols[code_tok]}'; usare 'Model ({code_tok[1:]})'"
                        ),
                    })

        if check_lexical:
            # Rimuove blocchi LaTeX inline e nomi di file/codice tra backtick prima del check lessicale
            clean_lex = re.sub(r"\$\$?[^$]+\$\$?", " ", stripped_inline)
            clean_lex = re.sub(r"`[^`]+`", " ", clean_lex)
            for lex_issue in verify_markdown_text(clean_lex, where=where, max_bold_pct=25.0):
                if lex_issue["rule"] in ("causal_overclaim", "negative_contrast", "parenthetical_dash", "buzzword"):
                    issues.append(lex_issue)

    for ln, code_line in chunk_lines:
        code_no_comment = code_line.split("#", 1)[0]
        if _RMD_NAIVE_SE_SUM_RE.search(code_no_comment) and "se_" in code_no_comment.lower():
            issues.append({
                "where": f"line[{ln}]",
                "rule": "omitted_covariance_in_se",
                "detail": f"Somma quadratica senza termine 2*Cov: '{code_no_comment.strip()}'",
            })

    global_blank_y_axis = any("axis.title.y" in cl and "element_blank" in cl for _, cl in chunk_lines)
    for c_start, c_header, c_code in chunks:
        c_where = f"chunk[line:{c_start}]"
        code_no_comment = "\n".join(line.split("#", 1)[0] for line in c_code.splitlines())
        is_suppressed_chunk = bool(re.search(r"\b(?:include|eval)\s*=\s*FALSE\b", c_header, re.IGNORECASE))
        if not is_suppressed_chunk and _RMD_PLOT_CALL_RE.search(code_no_comment) and not _RMD_FIG_CAP_RE.search(c_header):
            issues.append({
                "where": c_where,
                "rule": "missing_fig_cap_in_rmd_plot",
                "detail": (
                    f"Chunk grafico alla riga {c_start} privo di opzione 'fig.cap=...': senza didascalia "
                    f"knitr compila figure non numerate nel PDF, disallineando i riferimenti numerati nel testo (Figura 1, Figura 2...)."
                ),
            })
        if "kable(" in c_code and "data.frame(" in c_code:
            for m_cnt in _RMD_RAW_COUNT_VEC_RE.finditer(c_code):
                snippet = c_code[m_cnt.end():m_cnt.end() + 250]
                if not any(fmt in snippet for fmt in ("format(", "formatC(", "prettyNum(", "comma(", "sprintf(")):
                    issues.append({
                        "where": c_where,
                        "rule": "unformatted_table_counts_in_rmd",
                        "detail": "Conteggi grezzi non formattati in data.frame() per kable(); usare format(..., big.mark = ',', trim = TRUE)",
                    })
                    break
            if re.search(r'"(?:P-value|Observations|Fixed Effects)', c_code, re.IGNORECASE) and len(re.findall(r'"-"', c_code)) >= 4:
                issues.append({
                    "where": c_where,
                    "rule": "blank_trailing_table_cells_in_rmd",
                    "detail": "Righe metadati (Observations / P-value) con celle segnaposto '-' in coda; spostare in nota a piè di tabella",
                })
        if "ggplot(" in c_code and any(g in c_code for g in ("geom_density", "geom_histogram", "geom_line", "geom_area")):
            if re.search(r'\by\s*=\s*(?:""|NULL\b)', c_code) or (
                global_blank_y_axis and not re.search(r"axis\.title\.y\s*=\s*element_text", c_code)
            ):
                issues.append({
                    "where": c_where,
                    "rule": "missing_y_axis_title_in_rmd",
                    "detail": "Titolo asse Y soppresso o mancante nel grafico ggplot2 (ripristinare axis.title.y = element_text(angle = 90, ...))",
                })

    return {"passed": not issues, "issues": issues, "issue_count": len(issues)}
