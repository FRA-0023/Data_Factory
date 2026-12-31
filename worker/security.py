"""
Controlli di sicurezza centralizzati per Data Factory OS:
confinamento percorsi dataset, protezione SSRF su URL in uscita e verifica API key.
"""

from __future__ import annotations

import hmac
import ipaddress
import os
import re
import socket
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
from urllib.parse import urlparse


_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-_\.]+", re.IGNORECASE),
    re.compile(r"(api[_-]?key\s*[:=]\s*['\"]?)[A-Za-z0-9\-_]{12,}", re.IGNORECASE),
    re.compile(r"(password\s*[:=]\s*['\"]?)\S+", re.IGNORECASE),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b"),
)


def redact_secrets(text: str) -> str:
    """Maschera chiavi API, token bearer e password eventualmente presenti in log o eccezioni."""
    sanitized = str(text or "")
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 1:
            sanitized = pattern.sub(r"\1[REDACTED]", sanitized)
        else:
            sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "169.254.169.254",
    "100.100.100.200",
}


_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


def _is_non_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_non_public_ip(ip_obj.ipv4_mapped)
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
        return True
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    )


def validate_outbound_url(
    url: str,
    *,
    allow_private: Optional[bool] = None,
    allow_private_env: str = "DATA_FACTORY_ALLOW_PRIVATE_WEBHOOKS",
    allowlist_env: str = "DATA_FACTORY_WEBHOOK_ALLOWLIST",
) -> Tuple[bool, Optional[str]]:
    """
    Valida un URL in uscita contro rischi SSRF: consente solo http/https e blocca
    rete privata, loopback e metadata cloud salvo allowlist esplicita dell'operatore.
    """
    try:
        parsed = urlparse((url or "").strip())
    except Exception:
        return False, "SSRF protection: invalid URL syntax"

    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"SSRF protection: unsupported scheme '{parsed.scheme}'"

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return False, "SSRF protection: missing hostname"

    allowlist_raw = os.getenv(allowlist_env, "")
    allowlist = {h.strip().lower() for h in allowlist_raw.split(",") if h.strip()}
    if hostname in allowlist:
        return True, None

    effective_allow_private = (
        allow_private
        if allow_private is not None
        else os.getenv(allow_private_env, "0").strip() == "1"
    )
    if effective_allow_private:
        return True, None

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(".localhost"):
        return False, f"SSRF protection: blocked local or metadata host '{hostname}'"

    try:
        ip_lit = ipaddress.ip_address(hostname)
        if _is_non_public_ip(ip_lit):
            return False, f"SSRF protection: blocked private or loopback IP '{hostname}'"
        return True, None
    except ValueError:
        pass

    try:
        addr_infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        for info in addr_infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            resolved_ip = str(sockaddr[0]).split("%", 1)[0]
            try:
                ip_obj = ipaddress.ip_address(resolved_ip)
            except ValueError:
                continue
            if _is_non_public_ip(ip_obj):
                return False, f"SSRF protection: host '{hostname}' resolved to non-public IP '{resolved_ip}'"
    except socket.gaierror:
        # Host non risolvibile in locale: lasciato fallire al client HTTP con errore di rete tracciato
        pass

    return True, None


def get_allowed_dataset_roots(root_dir: Path) -> List[Path]:
    """Restituisce le directory autorizzate per la lettura dei dataset via API."""
    roots = [
        (root_dir / "data").resolve(),
        (root_dir / "inbox").resolve(),
        (root_dir / "results").resolve(),
    ]
    extra_raw = os.getenv("DATA_FACTORY_ALLOWED_DATA_DIRS", "").strip()
    if extra_raw:
        tokens: List[str] = []
        for chunk in extra_raw.split(os.pathsep):
            tokens.extend(c.strip() for c in chunk.split(",") if c.strip())
        for raw_dir in tokens:
            p = Path(raw_dir)
            if not p.is_absolute():
                p = root_dir / p
            roots.append(p.resolve())
    return roots


def resolve_allowed_dataset_path(
    raw_path: str,
    root_dir: Path,
    allowed_extensions: Iterable[str],
) -> Path:
    """
    Normalizza un percorso dataset e ne impone il confinamento dentro le directory
    dati autorizzate e i soli formati tabellari ammessi (previene arbitrary file read).
    """
    candidate = Path((raw_path or "").strip())
    if not str(candidate):
        raise ValueError("Percorso dataset vuoto.")
    if not candidate.is_absolute():
        candidate = root_dir / candidate
    resolved = candidate.resolve()

    allowed_roots = get_allowed_dataset_roots(root_dir)
    if not any(resolved.is_relative_to(base) for base in allowed_roots):
        raise PermissionError(
            "Accesso negato: il percorso dataset risiede fuori dalle directory consentite (data/, inbox/, results/)."
        )

    ext_set = {e.lower() for e in allowed_extensions}
    if resolved.suffix.lower() not in ext_set:
        raise ValueError(
            f"Formato dataset non supportato ('{resolved.suffix}'). Formati ammessi: {', '.join(sorted(ext_set))}."
        )
    return resolved


def is_api_key_authorized(authorization: Optional[str], x_api_key: Optional[str]) -> bool:
    """
    Verifica l'autenticazione opzionale tramite DATA_FACTORY_API_KEY.
    Se la variabile d'ambiente è assente, consente l'uso locale diretto.
    """
    expected = os.getenv("DATA_FACTORY_API_KEY", "").strip()
    if not expected:
        return True

    provided = (x_api_key or "").strip()
    if not provided and authorization:
        auth_parts = authorization.strip().split(" ", 1)
        if len(auth_parts) == 2 and auth_parts[0].lower() == "bearer":
            provided = auth_parts[1].strip()

    if not provided:
        return False
    return hmac.compare_digest(provided, expected)
