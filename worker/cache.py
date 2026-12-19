"""
Cache deterministica su disco per EconometricDossier indicizzata tramite digest crittografico SHA-256.
Evita il ricalcolo delle batterie econometriche e ML quando cambia il profilo audience o la formattazione.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from worker.contracts import EconometricDossier


DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "results" / ".cache"


def compute_dataset_sha256(file_path: Path) -> str:
    """Calcola il digest SHA-256 incrementale del file sorgente per evitare letture integrali in RAM."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_dossier_cache_key(dataset_path: Path, params: Dict[str, Any]) -> str:
    """Genera una chiave univoca e deterministica combinando l'impronta del file e i parametri di stima."""
    file_hash = compute_dataset_sha256(dataset_path)
    canonical_params = json.dumps(params, sort_keys=True, ensure_ascii=True, default=str)
    combined = f"{file_hash}:{canonical_params}".encode("utf-8")
    return hashlib.sha256(combined).hexdigest()


def load_cached_dossier(cache_key: str, cache_dir: Optional[Path] = None) -> Optional[EconometricDossier]:
    """Recupera un EconometricDossier validato dalla cache locale se presente e integro."""
    target_dir = cache_dir or DEFAULT_CACHE_DIR
    target = target_dir / f"dossier_{cache_key}.json"
    if not target.exists():
        return None
    try:
        return EconometricDossier.model_validate_json(target.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_cached_dossier(
    dossier: EconometricDossier,
    cache_key: str,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Serializza in modo atomico il dossier calcolato nella cache locale."""
    target_dir = cache_dir or DEFAULT_CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"dossier_{cache_key}.json"
    tmp_target = target_dir / f"dossier_{cache_key}.tmp"
    tmp_target.write_text(dossier.model_dump_json(indent=2), encoding="utf-8")
    tmp_target.replace(target)
    return target
