"""
Sanificazione testuale e rimozione del gergo burocratico aziendale per Data Factory OS.
"""

import re


def sanitize_excessive_bold(text: str) -> str:
    """
    Sanitizza il grassetto ridondante (Anti-Bold-Slop Protocol):
    - Rimuove il grassetto da variabili tecniche con underscore (es. **var_name** -> var_name)
    - Rimuove il grassetto da numeri isolati o metriche numeriche nella prosa (es. **0.352%** -> 0.352%)
    - Rimuove il grassetto da frasi prolisse (> 5 parole) per preservare l'ergonomia visiva
    """
    text = re.sub(r"\*\*([a-zA-Z0-9]+_[a-zA-Z0-9_]+)\*\*", r"\1", text)
    # Rimuove il grassetto da numeri isolati, percentuali o statistiche brevi senza parole concettuali
    text = re.sub(r"\*\*([+\-−]?[€$£]?\s*\d[\d.,]*(?:\s*(?:%|pp|bp|e[+-]?\d+))?)\*\*", r"\1", text)

    def _strip_long_bold(match):
        content = match.group(1)
        if len(content.split()) > 5:
            return content
        return match.group(0)

    text = re.sub(r"\*\*([^*]+)\*\*", _strip_long_bold, text)
    return text


def italicize_in_text_citations(text: str) -> str:
    """Formatta in corsivo le citazioni accademiche in-text (es. Pesaran (2004), Furceri et al. (2022))."""
    pattern = r"(?<!\*)\b([A-Z][a-zA-Z'-]+(?:\s+(?:et\s+al\.|(?:and|&)\s+[A-Z][a-zA-Z'-]+|,\s*[A-Z][a-zA-Z'-]+)*)\s*\(\d{4}[a-z]?\))(?!\*)"
    return re.sub(pattern, r"*\1*", text)


def clean_corporate_slop(text: str) -> str:
    """Rimuove fake deadlines, finti ruoli e comitati burocratici inventati dall'LLM."""
    lines = []
    for line in text.splitlines():
        if re.match(r"^\s*[-*•]?\s*(?:deadline|scadenza|responsabile|referente|team dedicato)\s*:\s*.*$", line, flags=re.I):
            continue
        lines.append(line)
    return "\n".join(lines)


def strip_code_jargon(text: str) -> str:
    """
    Rimuove il gergo di codice e i nomi delle funzioni dalle sezioni narrative per preservare
    un registro di pura metodologia econometrica ed economica:
    - Rimuove backtick attorno a funzioni e script (es. `selectADL()` -> selezione ADL)
    - Rimuove chiamate a funzioni vuote (es. selectADL() -> selezione ADL, dynlm() -> ADL)
    - Converte riferimenti diretti a moduli Python (es. pd.read_csv -> lettura CSV)
    """
    # Mappature dirette di routine software comuni in equivalenti metodologici
    replacements = [
        (r"`?selectADL\s*\([^)]*\)`?", "selezione del modello ADL"),
        (r"`?dynlm\s*\([^)]*\)`?", "modello dinamico ADL"),
        (r"`?compute_irf_adl\s*\([^)]*\)`?", "funzione di risposta all'impulso"),
        (r"`?boot_irf_adl\s*\([^)]*\)`?", "bande bootstrap di risposta all'impulso"),
        (r"`?long_run_adl\s*\([^)]*\)`?", "moltiplicatori di lungo periodo"),
        (r"`?pd\.read_csv\s*\([^)]*\)`?", "importazione del dataset"),
        (r"`?df\.describe\s*\([^)]*\)`?", "statistica descrittiva"),
        (r"`?df\.head\s*\([^)]*\)`?", "anteprima delle osservazioni"),
        (r"`?df\.dropna\s*\([^)]*\)`?", "rimozione dei valori mancanti"),
    ]
    for pat, repl in replacements:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)

    # Rimuove backtick da qualsiasi invocazione generica di funzione residua
    text = re.sub(r"`([a-zA-Z_]\w*\s*\([^)]*\))`", r"\1", text)
    # Rimuove le parentesi vuote da chiamate di funzione esposte nel testo
    text = re.sub(r"\b([a-zA-Z_][a-zA-Z0-9_]{2,})\s*\(\s*\)", r"\1", text)
    return text


def strip_bureaucratic_headers(text: str) -> str:
    """
    Rimuove etichette burocratiche, prefissi e lead-in di commento a tabelle, grafici o sezioni
    (es. '**Interpretation of Lag Structure Refinement (Table 3):**', '**Evidenza Empirica:**')
    facendo iniziare la trattazione direttamente con la spiegazione in prosa organica.
    """
    standalone_re = re.compile(
        r"^\s*(?:#{1,6}\s+)?(?:"
        r"\*\*(?:interpretation\s+of|interpretazione\s+(?:della|del|di|dei)|synthesis\s+of|sintesi\s+(?:della|del|dei|delle|di)|caution\s+on|attenzione\s+su|evidenza\s+empirica|azione\s+raccomandata|implicazione\s+strategica|commento\s+ai\s+dati|empirical\s+evidence|recommended\s+action)\b[^*]*\*\*:?"
        r"|"
        r"(?:interpretation\s+of|interpretazione\s+(?:della|del|di|dei)|synthesis\s+of|sintesi\s+(?:della|del|dei|delle|di)|caution\s+on|attenzione\s+su|evidenza\s+empirica|azione\s+raccomandata|implicazione\s+strategica|commento\s+ai\s+dati|empirical\s+evidence|recommended\s+action)\b[^:\n]*:"
        r")\s*$",
        re.IGNORECASE,
    )

    prefix_re = re.compile(
        r"^\s*(?:#{1,6}\s+)?(?:"
        r"\*\*(?:interpretation\s+of|interpretazione\s+(?:della|del|di|dei)|synthesis\s+of|sintesi\s+(?:della|del|dei|delle|di)|caution\s+on|attenzione\s+su|evidenza\s+empirica|azione\s+raccomandata|implicazione\s+strategica|commento\s+ai\s+dati|empirical\s+evidence|recommended\s+action)\b[^*]*\*\*:?"
        r"|"
        r"(?:interpretation\s+of|interpretazione\s+(?:della|del|di|dei)|synthesis\s+of|sintesi\s+(?:della|del|dei|delle|di)|caution\s+on|attenzione\s+su|evidenza\s+empirica|azione\s+raccomandata|implicazione\s+strategica|commento\s+ai\s+dati|empirical\s+evidence|recommended\s+action)\b[^:\n]*:"
        r")\s*",
        re.IGNORECASE,
    )

    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if standalone_re.match(stripped):
            continue
        cleaned_line = prefix_re.sub("", line)
        lines.append(cleaned_line)

    result = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return result
