"""
Deterministic Profiler & Dataset Inspector CLI — Data Factory OS
Elimina l'uso di comandi inline 'python -c' ad alta entropia fornendo un'interfaccia
a riga di comando deterministica, sicura e compatibile con le permission grants di Antigravity.
"""

import sys
import os
import json
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

# Protezione encoding console Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Risoluzione root directory per import interni
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from worker.profiler import DataProfiler
from worker.reader import (
    load_dataset_memory_safe,
    is_supported_dataset
)

DEFAULT_INBOX_DIR = Path(os.getenv("DATA_FACTORY_INBOX", str(ROOT_DIR / "inbox")))
LOCAL_DATA_DIR = ROOT_DIR / "data"


def resolve_dataset_path(path_str: Optional[str] = None, pick_latest: bool = False) -> Path:
    """
    Risolve il percorso del dataset in modo resiliente:
    1. Se pick_latest=True o path_str è None, cerca il CSV più recente in inbox o in data/
    2. Se path_str è fornito:
       a. Verifica se esiste come percorso assoluto/relativo
       b. Se non trovato, cerca in DEFAULT_INBOX_DIR
       c. Se non trovato, cerca in LOCAL_DATA_DIR
    """
    if pick_latest or not path_str:
        candidates = []
        if DEFAULT_INBOX_DIR.exists():
            candidates.extend([f for f in DEFAULT_INBOX_DIR.iterdir() if f.is_file() and is_supported_dataset(f)])
        if LOCAL_DATA_DIR.exists():
            candidates.extend([f for f in LOCAL_DATA_DIR.iterdir() if f.is_file() and is_supported_dataset(f)])

        if not candidates:
            raise FileNotFoundError(
                f"Nessun dataset supportato trovato automaticamente in {DEFAULT_INBOX_DIR} né in {LOCAL_DATA_DIR}."
            )
        candidates.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        return candidates[0]

    raw_path = Path(path_str)
    if raw_path.exists() and raw_path.is_file():
        return raw_path.resolve()

    # Cerca nel perimetro inbox di Desktop
    inbox_candidate = DEFAULT_INBOX_DIR / raw_path.name
    if inbox_candidate.exists() and inbox_candidate.is_file():
        return inbox_candidate.resolve()

    # Cerca nella cartella locale data/
    local_candidate = LOCAL_DATA_DIR / raw_path.name
    if local_candidate.exists() and local_candidate.is_file():
        return local_candidate.resolve()

    # Cerca nella sottocartella processed di inbox
    processed_candidate = DEFAULT_INBOX_DIR / "processed" / raw_path.name
    if processed_candidate.exists() and processed_candidate.is_file():
        return processed_candidate.resolve()

    raise FileNotFoundError(f"Impossibile trovare il dataset '{path_str}' in alcun percorso noto.")


def main():
    parser = argparse.ArgumentParser(
        description="Data Factory OS — Deterministic Dataset Profiler & KPI Builder"
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default=None,
        help="Percorso assoluto o nome del file CSV (es. churn_predictions_dataset1.csv)"
    )
    parser.add_argument(
        "-i", "--input",
        dest="input_path",
        default=None,
        help="Percorso alternativo del dataset"
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Seleziona automaticamente il CSV più recente presente nella inbox dropzone"
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Esegue solo l'ispezione diagnostica di igiene (EDA 1)"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Rileva ed estrae solo il profilo di dominio e ruoli feature"
    )
    parser.add_argument(
        "--kpis",
        action="store_true",
        help="Calcola ed estrae solo i 5 KPI dinamici econometrici"
    )
    parser.add_argument(
        "--eda1", "--dossier",
        dest="dossier",
        action="store_true",
        help="Genera l'intero Dossier Tecnico EDA 1 su tutte le colonne (inventario, statistiche, correlazioni, due popolazioni)"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Formatta l'output in JSON per consumo programmatico o da parte di agenti"
    )

    args = parser.parse_args()

    target_path_str = args.input_path or args.dataset
    try:
        csv_path = resolve_dataset_path(target_path_str, pick_latest=args.latest)
    except FileNotFoundError as e:
        print(f"[ERRORE] {e}", file=sys.stderr)
        sys.exit(1)

    try:
        df, _, _ = load_dataset_memory_safe(csv_path)
    except Exception as e:
        print(f"[ERRORE] Impossibile leggere il dataset '{csv_path}': {e}", file=sys.stderr)
        sys.exit(1)

    if args.dossier:
        dossier = DataProfiler.build_full_eda1_dossier(df)
        dossier["dataset_file"] = csv_path.name
        dossier["dataset_path"] = str(csv_path)
        if args.json:
            print(json.dumps(dossier, indent=2, default=str, ensure_ascii=False))
            return
        print("=" * 70)
        print(f" DATA FACTORY OS — DOSSIER TECNICO EDA 1: {csv_path.name}")
        print("=" * 70)
        print(f"Campioni : {dossier['total_rows']:,} righe x {dossier['total_cols']} feature censite\n")
        print("--- 1. INVENTARIO COMPLETO FEATURE ---")
        for c in dossier["column_inventory"]:
            print(f" - {c['name']:<22} | {c['role']:<24} | {c['dtype']:<8} | Null: {c['null_pct_str']:<6} | Uniq: {c['nunique']:<5} | {c['sample_values']}")
        print("\n--- 2. STATISTICHE DESCRITTIVE UNIVARIATE ---")
        for s in dossier["univariate_stats"]:
            print(f" - {s['column']:<22} | Media: {s['mean']:<9} | Mediana: {s['median']:<9} | IQR: {s['iqr']:<7} | Skew: {s['skewness']:<6} | Outlier: {s['outliers_pct']}%")
        if dossier["target_correlations"]:
            print(f"\n--- 3. RANKING CORRELAZIONI CON TARGET ({dossier.get('target_col')}) ---")
            for cr in dossier["target_correlations"]:
                sign = "+" if cr['pearson_r'] >= 0 else ""
                print(f" - {cr['feature']:<22} | Pearson r: {sign}{cr['pearson_r']:<6} | Spearman: {cr['spearman_rho']:<6} | {cr['relationship']}")
        if dossier["two_population_comparison"]:
            print("\n--- 4. CONFRONTO A DUE POPOLAZIONI (Stabili vs Churn) ---")
            for p in dossier["two_population_comparison"]:
                sign = "+" if p['delta_mean_pct'] >= 0 else ""
                print(f" - {p['feature']:<22} | Stabili: {p['class_0_mean']:<8} | Churn: {p['class_1_mean']:<8} | Delta%: {sign}{p['delta_mean_pct']}% [{p['divergence_flag']}]")
        print("\n--- 5. PRESCRIZIONI PRE-CLEANING ---")
        for item in dossier["prescriptions"]:
            print(f" * {item}")
        print("=" * 70)
        return

    result_payload: Dict[str, Any] = {
        "dataset_file": csv_path.name,
        "dataset_path": str(csv_path),
        "rows": len(df),
        "columns": len(df.columns)
    }

    run_all = not (args.inspect or args.profile or args.kpis)

    # 1. Ispezione igiene (EDA 1)
    if run_all or args.inspect:
        hygiene = DataProfiler.inspect_hygiene(df)
        result_payload["hygiene"] = hygiene

    # 2. Profilo di dominio
    profile = None
    if run_all or args.profile or args.kpis:
        profile = DataProfiler.detect_dataset_profile(df)
        result_payload["profile"] = profile

    # 3. KPI dinamici (EDA 2)
    if run_all or args.kpis:
        if profile is None:
            profile = DataProfiler.detect_dataset_profile(df)
        kpis = DataProfiler.build_dynamic_kpis(df, profile)
        result_payload["kpis"] = kpis

    # Formattazione Output
    if args.json:
        # Serializzazione sicura
        print(json.dumps(result_payload, indent=2, default=str, ensure_ascii=False))
        return

    # Output leggibile per operatore/agente
    print("=" * 65)
    print(f" DATA FACTORY OS — PROFILAZIONE DATASET: {csv_path.name}")
    print("=" * 65)
    print(f"Percorso : {csv_path}")
    print(f"Volume   : {len(df):,} righe x {len(df.columns)} colonne\n")

    if "profile" in result_payload:
        p = result_payload["profile"]
        print("--- PROFILO DI DOMINIO RILEVATO ---")
        print(f"Dominio principale   : {p.get('domain')}")
        print(f"Natura metrica       : {p.get('nature')}")
        print(f"Metrica target/chiave: {p.get('metric_col') or p.get('risk_metric') or 'N/A'}")
        print(f"Colonna gruppo/taglio: {p.get('group_col') or 'N/A'}")
        if p.get("roles"):
            print(f"Ruoli colonne        : {p['roles']}")
        print()

    if "kpis" in result_payload:
        print("--- 5 KPI DINAMICI ECONOMETRICI ---")
        for idx, kpi in enumerate(result_payload["kpis"], 1):
            name = kpi.get("name") or kpi.get("label", f"KPI {idx}")
            val = kpi.get("val") or kpi.get("value", "N/A")
            unit = kpi.get("unit", "")
            desc = kpi.get("description") or kpi.get("rationale", "")
            val_str = f"{val} {unit}".strip() if unit else str(val)
            print(f"  {idx}. {name}: {val_str}")
            if desc:
                print(f"     Razionale: {desc}")
        print()

    if "hygiene" in result_payload and not args.kpis and not args.profile:
        h = result_payload["hygiene"]
        print("--- IGIENE & QUALITÀ DATI (EDA 1) ---")
        print(f"Stato: {'PULITO (OK)' if h.get('is_pre_cleaned') else 'ANOMALIE RILEVATE'}")
        if h.get("column_issues"):
            print(f"Problemi colonne : {h['column_issues']}")
        if h.get("type_anomalies"):
            print(f"Anomalie di tipo : {h['type_anomalies']}")
        if h.get("sentinel_issues"):
            print(f"Valori sentinella: {h['sentinel_issues']}")
        print()

    print("=" * 65)


if __name__ == "__main__":
    main()
