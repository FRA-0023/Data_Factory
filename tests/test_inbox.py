"""
Unit Test Suite — Inbox Processor (worker/process_inbox.py)
Verifica il flusso dropzone locale: rilevamento CSV, archiviazione e generazione report.
"""

import sys
import shutil
from pathlib import Path

# Inserimento root directory nel sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from worker.process_inbox import process_inbox


@pytest.fixture
def temp_inbox(tmp_path):
    """Crea una cartella inbox temporanea isolata per il test."""
    inbox_dir = tmp_path / "test_inbox"
    inbox_dir.mkdir()
    return inbox_dir


def test_empty_inbox_returns_none(temp_inbox):
    """Verifica che un'inbox vuota non generi errori e ritorni None."""
    result = process_inbox(inbox_path=temp_inbox, dry_run=True, auto_open=False)
    assert result is None
    assert (temp_inbox / "processed").exists()
    assert (temp_inbox / "reports").exists()


def test_process_inbox_lifecycle(temp_inbox):
    """Verifica il ciclo completo: elaborazione, copia del PDF in reports/ e spostamento in processed/."""
    # Copia di sample_sales.csv nella inbox temporanea
    sample_src = ROOT_DIR / "data" / "sample_sales.csv"
    test_csv = temp_inbox / "test_sales_data.csv"
    shutil.copy2(sample_src, test_csv)

    assert test_csv.exists()

    # Esecuzione in modalità dry-run (senza consumare token API e senza aprire viewer)
    pdf_result = process_inbox(
        inbox_path=temp_inbox,
        objective="Verifica marginalità e rischio churn",
        dry_run=True,
        auto_open=False
    )

    assert pdf_result is not None
    assert Path(pdf_result).exists()
    assert pdf_result.suffix == ".pdf"

    # 1. Verifica che il CSV sia stato rimosso dalla root di inbox/
    assert not test_csv.exists()

    # 2. Verifica che il CSV sia stato archiviato in processed/
    processed_files = list((temp_inbox / "processed").glob("*test_sales_data.csv"))
    assert len(processed_files) == 1

    # 3. Verifica che il PDF e il file di audit JSON siano stati depositati in reports/
    reports_pdfs = list((temp_inbox / "reports").glob("*.pdf"))
    reports_audits = list((temp_inbox / "reports").glob("*.json"))
    assert len(reports_pdfs) >= 1
    assert len(reports_audits) >= 1


def test_process_inbox_non_numeric_dataset(temp_inbox):
    """Verifica la resilienza totale su dataset privi di colonne numeriche (mapping / metadata)."""
    # Creazione di un CSV puramente testuale/categorico simile al caso reale
    test_csv = temp_inbox / "metadata_mapping.csv"
    test_csv.write_text(
        "raw_variable,concept,direction\n"
        "public_debt,Debt capacity,lower_is_better\n"
        "unemployment,Employment,lower_is_better\n"
        "rd_gdp,Innovation,higher_is_better\n"
        "tertiary_edu,Human capital,higher_is_better\n"
        "energy_dep,Energy security,lower_is_better\n",
        encoding="utf-8"
    )

    pdf_result = process_inbox(
        inbox_path=temp_inbox,
        objective="Verifica coerenza metadati",
        dry_run=True,
        auto_open=False
    )

    assert pdf_result is not None
    assert Path(pdf_result).exists()
    assert not test_csv.exists()
    assert len(list((temp_inbox / "processed").glob("*metadata_mapping.csv"))) == 1
    assert len(list((temp_inbox / "reports").glob("*.pdf"))) >= 1


def test_process_inbox_macro_panel_dataset(temp_inbox):
    """Verifica l'igiene econometrica su dati panel: orizzonte temporale, entità e divieto di somma su tassi."""
    test_csv = temp_inbox / "macro_panel.csv"
    test_csv.write_text(
        "Country,Year,public_debt_gdp_canonical,gdp_growth\n"
        "Italy,2010,119.2,1.7\n"
        "Italy,2015,135.3,0.8\n"
        "Italy,2020,154.9,-9.0\n"
        "Germany,2010,82.4,4.2\n"
        "Germany,2015,72.1,1.5\n"
        "Germany,2020,68.7,-4.1\n"
        "France,2010,85.3,1.9\n"
        "France,2015,95.6,1.1\n"
        "France,2020,114.6,-7.5\n",
        encoding="utf-8"
    )

    pdf_result = process_inbox(
        inbox_path=temp_inbox,
        objective="Analisi panel debito e crescita",
        dry_run=True,
        auto_open=False
    )

    assert pdf_result is not None
    assert Path(pdf_result).exists()

    # Lettura dell'audit report per verificare i KPI generati
    reports_audits = list((temp_inbox / "reports").glob("*macro_panel*.json"))
    assert len(reports_audits) == 1
    import json
    audit_data = json.loads(reports_audits[0].read_text(encoding="utf-8"))
    kpis = audit_data.get("kpis", [])
    kpi_labels = [k["label"] for k in kpis]

    assert "Orizzonte storico" in kpi_labels
    assert "Entità censite" in kpi_labels
    assert "Somma aggregata" not in kpi_labels  # Divieto assoluto di somma su panel/tassi


def test_process_inbox_audit_problem_cases(temp_inbox):
    """Verifica il riconoscimento di dataset di audit/esclusione (problem cases) con target mancante e shock discreti."""
    test_csv = temp_inbox / "test_problem_cases.csv"
    test_csv.write_text(
        "Country,shock_id,baseline_year,problem_type,variable,value,severity,note\n"
        "AGO,2007,2007,incomplete_final5_baseline,debt_gdp,,exclude_from_poset,Missing data\n"
        "ALB,2007,2007,incomplete_final5_baseline,unemployment,,exclude_from_poset,Missing data\n"
        "ARG,2019,2019,incomplete_final5_baseline,debt_gdp,,exclude_from_poset,Missing data\n"
        "BRA,2019,2019,incomplete_final5_baseline,rd_gdp,,exclude_from_poset,Missing data\n",
        encoding="utf-8"
    )

    pdf_result = process_inbox(
        inbox_path=temp_inbox,
        objective="Audit casi di esclusione",
        dry_run=True,
        auto_open=False
    )

    assert pdf_result is not None
    assert Path(pdf_result).exists()

    reports_audits = list((temp_inbox / "reports").glob("*test_problem_cases*.json"))
    assert len(reports_audits) == 1
    import json
    audit_data = json.loads(reports_audits[0].read_text(encoding="utf-8"))
    kpis = audit_data.get("kpis", [])
    kpi_labels = [k["label"] for k in kpis]

    assert "Casi censiti" in kpi_labels
    assert "Entità impattate" in kpi_labels
    assert "Integrità target" in kpi_labels
    assert "Somma aggregata" not in kpi_labels
    assert "Valore mediano" not in kpi_labels  # Nessuna mediana su anni/shock binari!


def test_process_inbox_multiclass_dataset(temp_inbox):
    """Verifica il trattamento rigoroso di variabili a classi multiple (es. 4 tier di rischio) con HHI e zero somme."""
    test_csv = temp_inbox / "test_multiclass.csv"
    test_csv.write_text(
        "client_id,risk_tier,region\n"
        "C1,Low,North\n"
        "C2,Low,North\n"
        "C3,Medium,South\n"
        "C4,High,East\n"
        "C5,Critical,West\n"
        "C6,Low,North\n",
        encoding="utf-8"
    )

    pdf_result = process_inbox(
        inbox_path=temp_inbox,
        objective="Analisi classi di rischio",
        dry_run=True,
        auto_open=False
    )

    assert pdf_result is not None
    assert Path(pdf_result).exists()

    reports_audits = list((temp_inbox / "reports").glob("*test_multiclass*.json"))
    assert len(reports_audits) == 1
    import json
    audit_data = json.loads(reports_audits[0].read_text(encoding="utf-8"))
    kpis = audit_data.get("kpis", [])
    kpi_labels = [k["label"] for k in kpis]

    assert "Classi censite" in kpi_labels
    assert "Classe modale" in kpi_labels
    assert "Classe minoritaria" in kpi_labels
    assert "Indice concentrazione (HHI)" in kpi_labels
    assert "Somma aggregata" not in kpi_labels
    assert "Valore mediano" not in kpi_labels


def test_process_inbox_with_clean_first(temp_inbox):
    """Verifica che process_inbox con clean_first bonifichi il file, crei audit_cleaning e proceda al report."""
    test_csv = temp_inbox / "dirty_data.csv"
    test_csv.write_text(
        " Client ID ,Revenue (€),Age,Constant\n"
        "C01,€ 1.200,25,1\n"
        "C02,€ 450,40,1\n"
        "C03,-999,35,1\n"
        "C04,€ 3.100,-999,1\n",
        encoding="utf-8"
    )

    pdf_result = process_inbox(
        inbox_path=temp_inbox,
        objective="Analisi ricavi e profilazione",
        dry_run=True,
        auto_open=False,
        clean_first=True
    )

    assert pdf_result is not None
    assert Path(pdf_result).exists()

    # Verifica presenza file bonificato e audit di pulizia in reports/
    clean_csvs = list((temp_inbox / "reports").glob("clean_*.csv"))
    assert len(clean_csvs) == 1
    clean_audits = list((temp_inbox / "reports").glob("audit_cleaning_*.json"))
    assert len(clean_audits) == 1

    # Verifica che il file originale sia archiviato in processed/
    processed_files = list((temp_inbox / "processed").glob("*dirty_data.csv"))
    assert len(processed_files) == 1


def test_wait_for_file_stability(temp_inbox):
    """Verifica che _wait_for_file_stability validi correttamente un file stabile."""
    from worker.process_inbox import _wait_for_file_stability
    stable_file = temp_inbox / "stable.csv"
    stable_file.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")

    assert _wait_for_file_stability(stable_file, timeout_seconds=2.0, check_interval=0.1) is True





