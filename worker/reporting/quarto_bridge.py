"""
Bridge operativo tra il motore deterministico Python e i deliverable R Markdown / Quarto.
Esporta il contesto contrattuale (dossier + DeliverableSpec + token grafici condivisi)
e localizza Rscript/Quarto senza introdurre dipendenze bloccanti sul worker API.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from worker.charts.theme import get_design_tokens
from worker.contracts import DeliverableSpec, EconometricDossier
from worker.i18n import get_default_org_name


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_BRAND_PATH = ROOT_DIR / "templates" / "_brand.yml"


def build_brand_yaml_content(tokens: Optional[Dict[str, Any]] = None, org_name: Optional[str] = None) -> str:
    """Genera il file _brand.yml di Quarto derivato direttamente da design_tokens.json."""
    tok = tokens or get_design_tokens()
    c = tok["colors"]
    t = tok["typography"]
    resolved_org = (org_name or "").strip() or get_default_org_name() or "Data Factory OS"
    return (
        "meta:\n"
        f"  name: {resolved_org}\n"
        "  description: Shared design tokens synchronized from worker/contracts/design_tokens.json\n\n"
        "color:\n"
        "  palette:\n"
        f'    navy: "{c["navy_primary"]}"\n'
        f'    navy-secondary: "{c["navy_secondary"]}"\n'
        f'    cobalt: "{c["cobalt_mid"]}"\n'
        f'    amber: "{c["amber_accent"]}"\n'
        f'    crimson: "{c["crimson_alert"]}"\n'
        f'    slate: "{c["slate_muted"]}"\n'
        f'    slate-light: "{c["slate_light"]}"\n'
        f'    ink: "{c["text_ink"]}"\n'
        f'    body: "{c["text_body"]}"\n'
        f'    grid: "{c["grid_subtle"]}"\n'
        f'    subtle-bg: "{c["bg_subtle"]}"\n'
        "  foreground: body\n"
        '  background: "#FFFFFF"\n'
        "  primary: navy\n"
        "  secondary: slate\n"
        "  danger: crimson\n"
        "  warning: amber\n\n"
        "typography:\n"
        "  headings:\n"
        f'    family: {t["heading_font"]}\n'
        "    weight: 700\n"
        "    color: navy\n"
        "  base:\n"
        f'    family: {t["body_font"]}\n'
        f'    size: {t["body_size_pt"]:g}pt\n'
        f'    line-height: {t["body_line_height"]}\n'
        "  monospace:\n"
        f'    size: {t["table_size_pt"]}pt\n'
    )


def sync_brand_tokens_yaml(brand_path: Optional[Path] = None) -> Path:
    """Sincronizza templates/_brand.yml con worker/contracts/design_tokens.json."""
    target = Path(brand_path or DEFAULT_BRAND_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_brand_yaml_content(), encoding="utf-8")
    return target


def export_r_deliverable_context(
    dossier: EconometricDossier | Dict[str, Any],
    out_dir: Path,
    spec: Optional[DeliverableSpec] = None,
    attrition_csv_path: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Serializza i contratti deterministici per i template R Markdown e Quarto
    evitando duplicazioni di calcolo negli script R di impaginazione.
    """
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    dossier_payload = dossier.model_dump(mode="json") if isinstance(dossier, EconometricDossier) else dossier
    dossier_path = target_dir / "dossier.json"
    dossier_path.write_text(json.dumps(dossier_payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    artifacts: Dict[str, Path] = {"dossier": dossier_path}

    if spec is not None:
        spec_path = target_dir / "deliverable_spec.json"
        spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        artifacts["spec"] = spec_path

    if attrition_csv_path is not None and Path(attrition_csv_path).exists():
        dest_attrition = target_dir / "table1_sample_attrition.csv"
        if Path(attrition_csv_path).resolve() != dest_attrition:
            shutil.copy2(attrition_csv_path, dest_attrition)
        artifacts["attrition"] = dest_attrition

    tokens_dest = target_dir / "design_tokens.json"
    tokens_dest.write_text(json.dumps(get_design_tokens(), indent=2), encoding="utf-8")
    artifacts["tokens"] = tokens_dest
    return artifacts


def find_rscript() -> Optional[Path]:
    """Individua Rscript nel PATH di sistema o nelle installazioni standard su Windows e Unix."""
    env_override = os.getenv("RSCRIPT_PATH")
    if env_override and Path(env_override).exists():
        return Path(env_override)

    which_r = shutil.which("Rscript")
    if which_r:
        return Path(which_r)

    win_root = Path(r"C:\Program Files\R")
    if win_root.exists():
        candidates = sorted(win_root.glob("R-*/bin/Rscript.exe"), reverse=True)
        for cand in candidates:
            if cand.exists():
                return cand

    for unix_path in (Path("/usr/bin/Rscript"), Path("/usr/local/bin/Rscript")):
        if unix_path.exists():
            return unix_path
    return None


def find_quarto() -> Optional[Path]:
    """Individua la CLI Quarto nel PATH o nei percorsi predefiniti di sistema."""
    env_override = os.getenv("QUARTO_PATH")
    if env_override and Path(env_override).exists():
        return Path(env_override)

    which_q = shutil.which("quarto")
    if which_q:
        return Path(which_q)

    candidates = [
        Path(os.path.expandvars(r"%LOCALAPPDATA%\Programs\Quarto\bin\quarto.exe")),
        Path(r"C:\Program Files\Quarto\bin\quarto.exe"),
        Path("/usr/local/bin/quarto"),
        Path("/usr/bin/quarto"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def compile_r_deliverable(
    template_path: Path,
    output_dir: Path,
    output_file: str = "report_extended.pdf",
    params: Optional[Dict[str, Any]] = None,
    engine: str = "auto",
    timeout_s: int = 180,
) -> Dict[str, Any]:
    """
    Compila un deliverable esteso tramite R Markdown o Quarto preservando
    la separazione tra calcolo deterministico Python e rendering tipografico.
    """
    tpl = Path(template_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not tpl.exists():
        return {"status": "missing_template", "output_path": None, "engine": engine}

    chosen = engine
    if chosen == "auto":
        chosen = "quarto" if tpl.suffix.lower() == ".qmd" else "rmarkdown"

    if chosen == "quarto":
        quarto_bin = find_quarto()
        if not quarto_bin:
            return {"status": "quarto_not_found", "output_path": None, "engine": "quarto"}
        cmd = [str(quarto_bin), "render", str(tpl), "--output-dir", str(out_dir), "--output", output_file]
        if params:
            for k, v in params.items():
                cmd.extend(["-P", f"{k}:{v}"])
            if params.get("report_title"):
                cmd.extend(["-M", f"title:{params['report_title']}"])
            if params.get("author"):
                auth_str = str(params["author"]).strip()
                role_str = str(params.get("author_role") or "").strip()
                full_auth = f"{auth_str} | {role_str}" if role_str else auth_str
                cmd.extend(["-M", f"author:{full_auth}"])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        out_path = out_dir / output_file
        return {
            "status": "ok" if proc.returncode == 0 and out_path.exists() else "compile_failed",
            "output_path": str(out_path) if out_path.exists() else None,
            "engine": "quarto",
            "returncode": proc.returncode,
            "stderr": proc.stderr[-1000:] if proc.stderr else "",
        }

    rscript_bin = find_rscript()
    if not rscript_bin:
        return {"status": "rscript_not_found", "output_path": None, "engine": "rmarkdown"}

    params_file = out_dir / "_render_params.json"
    params_file.write_text(json.dumps(params or {}, ensure_ascii=False), encoding="utf-8")
    try:
        r_expr = (
            f"rmarkdown::render({json.dumps(str(tpl))}, "
            f"output_dir = {json.dumps(str(out_dir))}, "
            f"intermediates_dir = {json.dumps(str(out_dir))}, "
            f"knit_root_dir = {json.dumps(str(ROOT_DIR))}, "
            f"output_file = {json.dumps(output_file)}, "
            f"params = jsonlite::fromJSON({json.dumps(str(params_file))}, simplifyVector = TRUE), "
            f"quiet = TRUE)"
        )
        proc = subprocess.run([str(rscript_bin), "-e", r_expr], capture_output=True, text=True, timeout=timeout_s)
    finally:
        if params_file.exists():
            try:
                params_file.unlink()
            except OSError:
                pass
    out_path = out_dir / output_file
    return {
        "status": "ok" if proc.returncode == 0 and out_path.exists() else "compile_failed",
        "output_path": str(out_path) if out_path.exists() else None,
        "engine": "rmarkdown",
        "returncode": proc.returncode,
        "stderr": proc.stderr[-1000:] if proc.stderr else "",
    }
