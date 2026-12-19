"""
Internationalization (I18N) & Prompt Management Engine — Data Factory OS
Disaccoppia rigidamente le stringhe di visualizzazione e i prompt di sistema dal codice sorgente.
Fornisce supporto bilingue deterministico (IT / EN), caricamento asincrono dei prompt
e formattazione numerica tipografica conforme agli standard europei e anglosassoni.
"""

import os
import re
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCALES_DIR = ROOT_DIR / "config" / "locales"
PROMPTS_DIR = ROOT_DIR / "config" / "prompts"

_LOCALES_CACHE: Dict[str, Dict[str, Any]] = {}
_PROMPTS_CACHE: Dict[str, str] = {}


def get_locale(lang: Optional[str] = "en") -> Dict[str, Any]:
    """
    # Caricamento e caching in-memory del catalogo di localizzazione.
    Garantisce fallback resiliente su inglese qualora la lingua richiesta non esista.
    """
    selected_lang = (lang or "en").lower().strip()
    if selected_lang not in ["it", "en"]:
        selected_lang = "en"

    if selected_lang in _LOCALES_CACHE:
        return _LOCALES_CACHE[selected_lang]

    locale_path = LOCALES_DIR / f"{selected_lang}.json"
    if not locale_path.exists():
        # Fallback di sicurezza su en.json
        locale_path = LOCALES_DIR / "en.json"

    try:
        data = json.loads(locale_path.read_text(encoding="utf-8"))
    except Exception:
        data = {"lang": selected_lang}

    _LOCALES_CACHE[selected_lang] = data
    return data


def detect_language(objective_or_text: Optional[str] = None, explicit_lang: Optional[str] = None) -> str:
    """
    # Rilevamento deterministico della lingua.
    Se explicit_lang è specificato, ha precedenza assoluta.
    Altrimenti analizza la frequenza di parole chiave indicative nell'obiettivo di business.
    Default di sistema: 'en'.
    """
    if explicit_lang and explicit_lang.lower().strip() in ["it", "en"]:
        return explicit_lang.lower().strip()

    if not objective_or_text or not isinstance(objective_or_text, str):
        return "en"

    text = objective_or_text.lower()

    # Vocabolario euristico differenziale
    en_markers = {
        "the", "and", "identify", "churn", "margin", "quantify", "driver", "drivers",
        "risk", "revenue", "explore", "patterns", "concentration", "breakdown",
        "find", "analyze", "evaluate", "forecast", "leakage", "discontinuity", "pricing",
        "customer", "retention", "attrition", "exposure", "capital", "sales"
    }
    it_markers = {
        "il", "la", "le", "gli", "dei", "delle", "identifica", "identificare", "quantifica", "margine",
        "ricavi", "abbandono", "concentrazioni", "modello", "strategia", "direzione",
        "priorità", "settore", "analisi", "distribuzione", "anomalie", "esposizione",
        "clienti", "fidelizzazione", "capitale", "vendite", "verifica", "verifiche", "verificare", "fattori"
    }

    words = set(re.findall(r"\b[a-z]{2,}\b", text))
    en_score = len(words.intersection(en_markers))
    it_score = len(words.intersection(it_markers))

    if it_score > en_score:
        return "it"
    return "en"


def load_prompt(prompt_name: str, lang: str = "en") -> str:
    """
    # Caricamento trasparente del prompt di sistema esternalizzato.
    I prompt risiedono in config/prompts/{prompt_name}.{lang}.txt.
    Default di sistema: 'en'.
    """
    selected_lang = (lang or "en").lower().strip()
    cache_key = f"{prompt_name}.{selected_lang}"

    if cache_key in _PROMPTS_CACHE:
        return _PROMPTS_CACHE[cache_key]

    prompt_path = PROMPTS_DIR / f"{prompt_name}.{selected_lang}.txt"
    if not prompt_path.exists():
        # Fallback su lingua alternativa
        alt_lang = "it" if selected_lang == "en" else "en"
        prompt_path = PROMPTS_DIR / f"{prompt_name}.{alt_lang}.txt"

    if not prompt_path.exists():
        raise FileNotFoundError(f"Asset di prompt non trovato: {prompt_name} ({selected_lang}) in {PROMPTS_DIR}")

    content = prompt_path.read_text(encoding="utf-8").strip()
    _PROMPTS_CACHE[cache_key] = content
    return content


def format_number(
    val: Union[int, float, str, None],
    decimals: int = 1,
    lang: str = "en",
    prefix: str = "",
    suffix: str = ""
) -> str:
    """
    # Formatta un numero secondo le convenzioni locali.
    IT: separatore migliaia '.', separatore decimali ',' (es. 1.820,5)
    EN: separatore migliaia ',', separatore decimali '.' (es. 1,820.5)
    Default di sistema: 'en'.
    """
    if val is None:
        return "N/D"

    try:
        num = float(val)
    except (ValueError, TypeError):
        return str(val)

    selected_lang = (lang or "en").lower().strip()

    if selected_lang == "it":
        # Formattazione italiana (inversione di virgola e punto)
        if decimals > 0:
            formatted = f"{num:,.{decimals}f}"
        else:
            formatted = f"{int(round(num)):,}"
        res = formatted.replace(",", "X").replace(".", ",").replace("X", ".")
    else:
        # Standard anglosassone (default)
        fmt = f"{num:,.{decimals}f}" if decimals > 0 else f"{int(round(num)):,}"
        res = fmt

    out = f"{prefix}{res}{suffix}".strip()
    return out


def format_currency(val: Union[int, float, None], decimals: int = 0, lang: str = "en") -> str:
    """Formatta un importo monetario rispettando lo standard tipografico e locale."""
    selected_lang = (lang or "en").lower().strip()
    if selected_lang == "it":
        return format_number(val, decimals=decimals, lang="it", prefix="€ ")
    return format_number(val, decimals=decimals, lang="en", prefix="$")


def format_percent(val: Union[int, float, None], decimals: int = 1, lang: str = "en") -> str:
    """Formatta una percentuale (es. 3,5% o 3.5%)."""
    return format_number(val, decimals=decimals, lang=lang, suffix="%")


# Aliases per retrocompatibilità e flessibilità d'uso
get_locale_dict = get_locale
format_localized_number = format_number


def get_default_author() -> str:
    """Restituisce la firma direzionale configurata via ambiente o il segnaposto neutro."""
    val = os.getenv("DATA_FACTORY_AUTHOR", "").strip()
    return val or "Quantitative Advisory"


def get_default_author_role() -> Optional[str]:
    """Restituisce il titolo o ruolo professionale configurato via ambiente (es. ML Engineer, Data Analyst)."""
    val = (os.getenv("DATA_FACTORY_AUTHOR_ROLE") or os.getenv("DATA_FACTORY_AUTHOR_TITLE", "")).strip()
    return val or None


def get_default_org_name() -> Optional[str]:
    """Restituisce il nome dell'organizzazione configurato via ambiente, se impostato."""
    val = os.getenv("DATA_FACTORY_ORG_NAME", "").strip()
    return val or None
