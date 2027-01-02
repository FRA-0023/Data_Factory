"""Test deterministici per Data Quality Scorecard, Schema Drift e Audit Relazionale (SQLite e multi-tabella)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from worker.data_quality import (
    audit_relational_source,
    audit_table_quality,
    check_schema_drift,
)
from worker.factory_cli import main as cli_main


def test_audit_table_quality_detects_duplicates_pk_violation_constants_and_drift():
    df = pd.DataFrame(
        {
            "order_id": [1, 2, 2, 4, 5],
            "amount": [100.0, 200.0, 200.0, None, None],
            "currency": ["EUR", "EUR", "EUR", "EUR", "EUR"],
            "order_date": ["2025-01-01", "2025-01-02", "2025-01-02", "2025-01-10", "2025-01-11"],
        }
    )
    expected = {
        "order_id": "numeric",
        "amount": "numeric",
        "customer_id": "numeric",
        "currency": "numeric",
    }

    profile = audit_table_quality(
        df,
        table_name="orders",
        pk_cols=["order_id"],
        expected_schema=expected,
        temporal_col="order_date",
    )

    assert profile.row_count == 5
    assert profile.duplicate_row_count == 1
    assert profile.pk_valid is False
    assert profile.pk_duplicate_count == 1
    assert profile.quality_score < 60.0
    assert profile.temporal_gap_count == 1

    const_cols = [c.name for c in profile.columns if c.is_constant]
    assert const_cols == ["currency"]

    assert profile.schema_drift is not None
    assert profile.schema_drift.has_drift is True
    assert "customer_id" in profile.schema_drift.missing_columns
    assert "currency" in profile.schema_drift.dtype_mismatches


def test_audit_relational_sqlite_detects_orphans_and_generates_mermaid(tmp_path: Path):
    db_path = tmp_path / "sales.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute(
            "CREATE TABLE orders ("
            "order_id INTEGER PRIMARY KEY, "
            "customer_id INTEGER, "
            "amount REAL, "
            "FOREIGN KEY(customer_id) REFERENCES customers(customer_id))"
        )
        conn.executemany("INSERT INTO customers VALUES (?, ?)", [(1, "Acme"), (2, "Beta")])
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?)",
            [(10, 1, 50.0), (11, 1, 75.0), (12, 999, 120.0)],
        )
        conn.commit()

    report = audit_relational_source(db_path)

    assert report.source_type == "sqlite"
    assert report.table_count == 2
    assert report.referential_integrity_passed is False
    assert report.join_explosion_risk_detected is False
    assert len(report.foreign_keys) == 1

    fk = report.foreign_keys[0]
    assert fk.origin == "declared"
    assert fk.child_table == "orders"
    assert fk.parent_table == "customers"
    assert fk.orphan_row_count == 1
    assert fk.cardinality == "1:N"
    assert "erDiagram" in report.mermaid_er_diagram
    assert "ORPHANS_1" in report.mermaid_er_diagram


def test_audit_relational_dataframes_detects_many_to_many_join_explosion():
    parent_df = pd.DataFrame({"sku_id": ["A", "A", "B"], "region": ["IT", "DE", "IT"]})
    child_df = pd.DataFrame({"sale_id": [1, 2, 3], "sku_id": ["A", "A", "B"], "qty": [5, 3, 2]})

    report = audit_relational_source(
        {"skus": parent_df, "sales": child_df},
        fk_rules=[("sales", "sku_id", "skus", "sku_id")],
        infer_fks=False,
    )

    assert report.referential_integrity_passed is True
    assert report.join_explosion_risk_detected is True
    assert report.foreign_keys[0].cardinality == "M:N"
    assert any(i.check_type == "join_explosion_many_to_many" for i in report.issues)


def test_cli_schema_audit_clean_database(tmp_path: Path):
    db_path = tmp_path / "clean.db"
    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "er.md"
    out_doc = tmp_path / "schema_manifest.md"

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE accounts (account_id INTEGER PRIMARY KEY, tier TEXT)")
        conn.execute(
            "CREATE TABLE invoices (invoice_id INTEGER PRIMARY KEY, account_id INTEGER, total REAL, "
            "FOREIGN KEY(account_id) REFERENCES accounts(account_id))"
        )
        conn.executemany("INSERT INTO accounts VALUES (?, ?)", [(1, "Pro"), (2, "Ent")])
        conn.executemany("INSERT INTO invoices VALUES (?, ?, ?)", [(100, 1, 250.0), (101, 2, 900.0)])
        conn.commit()

    rc = cli_main([
        "schema-audit",
        str(db_path),
        "--out",
        str(out_json),
        "--mermaid",
        str(out_md),
        "--doc",
        str(out_doc),
    ])
    assert rc == 0
    assert out_json.exists()
    assert out_md.exists()
    assert out_doc.exists()
    assert "erDiagram" in out_md.read_text(encoding="utf-8")
    doc_text = out_doc.read_text(encoding="utf-8")
    assert "# Schema Manifest & Data Quality Audit" in doc_text
    assert "## Dizionario Tabelle e Colonne" in doc_text
    assert "## Relazioni e Cardinalita Verificate" in doc_text
    assert "`invoices.account_id`" in doc_text


def test_check_schema_drift_clean_match():
    drift = check_schema_drift(
        {"id": "int64", "revenue": "float64", "name": "object"},
        {"id": "numeric", "revenue": "numeric", "name": "string"},
    )
    assert drift.has_drift is False
