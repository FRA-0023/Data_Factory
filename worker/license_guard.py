"""
Contratto opzionale di accesso al modulo di licenze commerciali.
Quando worker.licensing è presente, delega tutte le verifiche al provider configurato.
Quando è assente, espone un fallback trasparente per la valutazione locale (All Rights Reserved).
"""

from __future__ import annotations

import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

_RUNTIME_LICENSE_LOCK = threading.Lock()
_runtime_license_key: Optional[str] = None


def set_runtime_license_key(license_key: str) -> None:
    """Memorizza in memoria di processo la chiave attivata senza mutare os.environ."""
    global _runtime_license_key
    with _RUNTIME_LICENSE_LOCK:
        _runtime_license_key = license_key.strip()


def get_runtime_license_key() -> str:
    """Restituisce la chiave attiva in memoria o da variabile d'ambiente."""
    with _RUNTIME_LICENSE_LOCK:
        if _runtime_license_key:
            return _runtime_license_key
    return os.getenv("DATA_FACTORY_LICENSE_KEY", "").strip()


try:
    from worker.licensing import (  # type: ignore[import-not-found]
        LicenseError,
        activate_license,
        is_demo_dataset,
        is_demo_deliverable,
        require_valid_license,
        validate_license,
    )
except ImportError:

    class LicenseError(PermissionError):  # type: ignore[no-redef]
        """Eccezione di compatibilità quando il modulo di licenza commerciale è assente."""

    @dataclass
    class OpenCoreLicenseStatus:
        valid: bool = True
        enforced: bool = False
        mode: str = "open_core"
        status: str = "active"
        message: str = "Esecuzione locale attiva (All Rights Reserved — technical evaluation)."
        expires_at: Optional[str] = None
        customer_email: Optional[str] = None
        instance_id: Optional[str] = None

        def to_dict(self) -> Dict[str, Any]:
            return asdict(self)

    def validate_license(*args: Any, **kwargs: Any) -> OpenCoreLicenseStatus:
        return OpenCoreLicenseStatus()

    def activate_license(*args: Any, **kwargs: Any) -> OpenCoreLicenseStatus:
        return OpenCoreLicenseStatus()

    def require_valid_license(*args: Any, **kwargs: Any) -> OpenCoreLicenseStatus:
        return OpenCoreLicenseStatus()

    def is_demo_dataset(csv_path: Path) -> bool:
        return True

    def is_demo_deliverable(filename: str) -> bool:
        return True
