"""
Inbox Processor & On-Demand Launcher — Data Factory OS
Monitora la cartella dropzone (Desktop/inbox), elabora il CSV con l'Autonomous Analyst,
genera il PDF esecutivo McKinsey, archivia il file originale e apre il report a schermo.
Consumo a riposo: ZERO (esegue e termina liberando il 100% della memoria).
"""

import os
import sys
import time
import shutil
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

# Protezione encoding console Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Risoluzione della root directory del progetto per import dei moduli del worker.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


from worker.reader import (
    load_dataset_memory_safe,
    get_supported_extensions
)
from worker.i18n import detect_language, get_default_author, get_default_author_role
from worker.autonomous_analyst import AutonomousAnalyst
from worker.reporter import ExecutiveReporter
from worker.run_analyst import run_mock_simulation
from worker.profiler import DataProfiler
from worker.cleaner import DataCleaner

DEFAULT_INBOX_DIR = Path(os.getenv("DATA_FACTORY_INBOX", str(ROOT_DIR / "inbox")))


def _wait_for_file_stability(file_path: Path, timeout_seconds: float = 10.0, check_interval: float = 0.5) -> bool:
    """
    Verifica che il file CSV sia completamente scritto e non bloccato da altri processi (es. OneDrive sync).
    Assicura che dimensione e timestamp di modifica rimangano stabili per almeno due verifiche consecutive.
    """
    start_time = time.time()
    last_size: float = -1
    last_mtime: float = -1

    while time.time() - start_time < timeout_seconds:
        try:
            stat = file_path.stat()
            current_size = stat.st_size
            current_mtime = stat.st_mtime

            # Prova di apertura esclusiva in lettura binaria
            with open(file_path, "rb") as f:
                f.read(1024)

            if current_size == last_size and current_mtime == last_mtime and current_size > 0:
                return True

            last_size = current_size
            last_mtime = current_mtime
        except (OSError, PermissionError):
            pass

        time.sleep(check_interval)

    return file_path.exists() and file_path.stat().st_size > 0


def process_inbox(
    inbox_path: Path,
    objective: Optional[str] = None,
    dry_run: bool = False,
    auto_open: bool = True,
    eda1: bool = False,
    clean_first: bool = False,
    lang: Optional[str] = None
):
    """
    Rileva ed elabora il dataset più recente (.csv, .dta, .parquet, .xlsx) presente nella inbox dropzone.
    Archivia il file elaborato in 'processed/' e deposita il PDF in 'reports/'.
    """
    inbox_dir = inbox_path.resolve()
    processed_dir = inbox_dir / "processed"
    reports_dir = inbox_dir / "reports"

    # Creazione idempotente della struttura cartelle
    inbox_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("      DATA FACTORY OS — ON-DEMAND INBOX ANALYST")
    print("=" * 65)
    print(f"Directory monitorata : {inbox_dir}")
    print(f"Archivio elaborati   : {processed_dir}")
    print(f"Destinazione report  : {reports_dir}")
    print("-" * 65)

    # 1. Scansione file multi-formato presenti nella root di inbox
    supported_exts = set(get_supported_extensions())
    dataset_files = [f for f in inbox_dir.iterdir() if f.is_file() and f.suffix.lower() in supported_exts]

    if not dataset_files:
        print("\n[INBOX VUOTA]")
        print(f"Nessun dataset supportato ({', '.join(get_supported_extensions())}) trovato in: {inbox_dir}")
        print("\nCOME PROCEDERE:")
        print(" 1. Trascina un file (.csv, .dta, .parquet, .xlsx) dentro questa cartella:")
        print(f"    {inbox_dir}")
        print(" 2. Rilancia 'python worker/process_inbox.py'.")
        print("\nIl sistema resta a consumo ZERO finché non inserisci un file.")
        print("=" * 65 + "\n")
        return None

    # Ordiniamo per data di ultima modifica (il più recente per primo)
    dataset_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    target_dataset = dataset_files[0]

    # Verifica continuita del file e assenza di lock concorrenti prima dell'elaborazione per prevenire letture parziali
    if not _wait_for_file_stability(target_dataset):
        print(f"\n[ATTENZIONE]: Il file '{target_dataset.name}' risulta ancora in scrittura o bloccato da un altro processo.")
        print("Attendere il completamento della sincronizzazione/copia e rilanciare.")
        return None

    size_kb = target_dataset.stat().st_size / 1024
    print(f"\n[FILE RILEVATO] -> {target_dataset.name} ({size_kb:.1f} KB)")
    if len(dataset_files) > 1:
        print(f" Nota: Trovati altri {len(dataset_files) - 1} file in coda. Verrà elaborato il più recente.")

    if not objective:
        try:
            sample_df, _, _ = load_dataset_memory_safe(target_dataset, sample_rows=100)
            prof = DataProfiler.detect_dataset_profile(sample_df)
            if prof.get("domain") == "predictive_risk":
                objective = (
                    "Quantify churn economic exposure and capital at risk, "
                    "isolate critical segments by volume and departure propensity, "
                    "and identify operational friction drivers to define actionable retention priorities."
                )
            else:
                objective = "Identify dominant patterns, distributive skewness (mean vs. median), concentration benchmarks, and critical anomalies in the dataset to guide executive strategy."
        except Exception:
            objective = "Identify dominant patterns, distributive skewness (mean vs. median), concentration benchmarks, and critical anomalies in the dataset to guide executive strategy."

    active_lang = detect_language(objective, explicit_lang=lang)
    print(f"Direttiva analitica  : {objective}")
    print(f"Lingua deliverable   : {active_lang.upper()}")
    mode_str = "EDA 1 (Dossier Tecnico Pre-Pulizia)" if eda1 else ("DRY-RUN (Mock locale offline)" if dry_run else "LIVE (Decoupled Deterministic Engine + Strategic LLM)")
    print(f"Modalità operativa   : {mode_str}")
    print("-" * 65)

    # 2. Pipeline di bonifica preliminare (se richiesta o abilitata)
    active_dataset = target_dataset
    if clean_first:
        print("\n[PIPELINE BONIFICA DATI] Esecuzione deterministica DataCleaner su file grezzo...")
        cleaner = DataCleaner()
        clean_target_path = reports_dir / f"clean_{target_dataset.stem}.csv"
        _, audit = cleaner.clean(target_dataset, output_path=clean_target_path)
        audit_clean_path = reports_dir / f"audit_cleaning_{target_dataset.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        audit_clean_path.write_text(audit.model_dump_json(indent=2), encoding="utf-8")
        print(f" -> Dataset bonificato generato : {clean_target_path.name}")
        print(f" -> Audit bonifica JSON         : {audit_clean_path.name}")
        active_dataset = clean_target_path

    # 3. Esecuzione del calcolo (ReAct Loop + Sandbox Code Execution o Dossier Tecnico EDA)
    resolved_author = get_default_author()
    resolved_author_role = get_default_author_role()
    report_files = {}
    if eda1:
        reporter = ExecutiveReporter()
        report_files = reporter.generate_eda1_report(
            csv_path=active_dataset,
            author=resolved_author,
            lang=active_lang,
            author_role=resolved_author_role,
        )
    elif dry_run:
        report_files = run_mock_simulation(
            csv_path=active_dataset,
            objective=objective,
            author=resolved_author,
            lang=active_lang,
            author_role=resolved_author_role,
        )
    else:
        try:
            analyst = AutonomousAnalyst()
            result = analyst.analyze_dataset(active_dataset, objective, lang=active_lang)
            reporter = ExecutiveReporter()
            report_files = reporter.generate_report(
                csv_path=active_dataset,
                analyst_result=result,
                author=resolved_author,
                lang=active_lang,
                author_role=resolved_author_role,
            )
        except Exception as cfg_err:
            print(f"\n[AVVISO CHIAVE API / RUNTIME]: {cfg_err}")
            print("Eseguo in modalità deterministica simulata (--dry-run) per completare la compilazione:")
            report_files = run_mock_simulation(
                csv_path=target_dataset,
                objective=objective,
                author=resolved_author,
                lang=active_lang,
                author_role=resolved_author_role,
            )

    pdf_source = report_files.get("pdf")
    audit_source = report_files.get("audit")

    if not pdf_source or not Path(pdf_source).exists():
        print("\n[ERRORE] Generazione PDF fallita.")
        return None

    # 3. Distribuzione: Copia del PDF e dell'Audit direttamente nella cartella 'reports/' sul Desktop
    pdf_dest = reports_dir / Path(pdf_source).name
    audit_dest = reports_dir / Path(audit_source).name

    shutil.copy2(pdf_source, pdf_dest)
    shutil.copy2(audit_source, audit_dest)

    # 4. Archiviazione: Spostamento del file originale elaborato in 'processed/' con timestamp univoco
    timestamp_prefix = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_dest = processed_dir / f"{timestamp_prefix}_{target_dataset.name}"
    shutil.move(str(target_dataset), str(archive_dest))

    print("\n" + "=" * 65)
    print("               DELIVERABLE GENERATO CON SUCCESSO")
    print("=" * 65)
    print(f" - Documento Esecutivo (PDF) : {pdf_dest}")
    print(f" - Traccia di Audit (JSON)   : {audit_dest}")
    print(f" - File Sorgente Archiviato  : {archive_dest}")
    print("-" * 65)

    # 5. Apertura immediata a schermo del PDF nel visualizzatore predefinito di Windows
    if auto_open and sys.platform == "win32":
        try:
            print("[APERTURA DELIVERABLE] Apertura del PDF a schermo in corso...")
            os.startfile(str(pdf_dest))
        except Exception as e:
            print(f"Impossibile aprire automaticamente il PDF: {e}")

    print("\n[ESECUZIONE CONCLUSA] La memoria è stata completamente liberata.")
    print("=" * 65 + "\n")
    return pdf_dest


def main():
    parser = argparse.ArgumentParser(description="Inbox Processor — Data Factory OS")
    parser.add_argument(
        "--inbox",
        type=str,
        default=str(DEFAULT_INBOX_DIR),
        help=f"Percorso della cartella inbox dropzone (default: {DEFAULT_INBOX_DIR})"
    )
    parser.add_argument(
        "--objective",
        type=str,
        default=None,
        help="Obiettivo analitico (opzionale)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulazione offline deterministica senza consumare token API"
    )
    parser.add_argument(
        "--eda1",
        "--technical",
        action="store_true",
        help="Genera il Dossier Tecnico EDA 1 (Pre-Pulizia) completo su tutte le 15 colonne"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Esegue la bonifica deterministica con DataCleaner prima dell'analisi"
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Non aprire automaticamente il PDF a fine elaborazione"
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="en",
        choices=["it", "en"],
        help="Deliverable language (en, it). Default: en"
    )

    args = parser.parse_args()
    from worker.license_guard import LicenseError, require_valid_license

    try:
        require_valid_license()
    except LicenseError as exc:
        print(f"[LICENZA NON VALIDA] {exc}", file=sys.stderr)
        sys.exit(2)

    process_inbox(
        inbox_path=Path(args.inbox),
        objective=args.objective,
        dry_run=args.dry_run,
        auto_open=not args.no_open,
        eda1=args.eda1,
        clean_first=args.clean,
        lang=args.lang
    )


if __name__ == "__main__":
    main()
