"""
Motore deterministico di Data Quality e Audit Relazionale per Data Factory OS.
Supporta database SQLite (introspezione DDL + verifiche SQL aggregate), cartelle di file tabellari
(CSV, Parquet, Excel) e mappe di DataFrame in memoria. Produce un manifest certificato anti-allucinazione
completo di profili colonna, schema drift, integrita referenziale, cardinalita dei join e diagramma ER Mermaid.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from worker.contracts.data_quality import (
    ColumnQualityProfile,
    DataQualityIssue,
    ForeignKeyAudit,
    RelationalSchemaAudit,
    SchemaDriftReport,
    TableSchemaProfile,
)
from worker.reader import load_dataset_memory_safe


def _quote_sql_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _sanitize_mermaid_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(name))
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def _dtype_family(dtype_str: str) -> str:
    s = dtype_str.lower()
    if any(tok in s for tok in ("int", "float", "double", "real", "num", "dec")):
        return "numeric"
    if any(tok in s for tok in ("date", "time")):
        return "datetime"
    if "bool" in s:
        return "bool"
    return "string"


def check_schema_drift(
    actual_dtypes: Mapping[str, str],
    expected_schema: Mapping[str, str],
) -> SchemaDriftReport:
    """Confronta colonne e famiglie di tipo osservate rispetto a uno schema contrattuale atteso."""
    expected_cols = list(expected_schema.keys())
    actual_cols = list(actual_dtypes.keys())
    missing = [c for c in expected_cols if c not in actual_dtypes]
    extra = [c for c in actual_cols if c not in expected_schema]
    mismatches: Dict[str, str] = {}
    for col in expected_cols:
        if col not in actual_dtypes:
            continue
        exp_t = str(expected_schema[col]).strip().lower()
        act_t = str(actual_dtypes[col]).strip().lower()
        if exp_t in {"numeric", "string", "datetime", "bool"}:
            if _dtype_family(act_t) != exp_t:
                mismatches[col] = f"expected={exp_t}, actual={act_t}"
        elif exp_t not in act_t and _dtype_family(exp_t) != _dtype_family(act_t):
            mismatches[col] = f"expected={exp_t}, actual={act_t}"

    has_drift = bool(missing or extra or mismatches)
    return SchemaDriftReport(
        expected_columns=expected_cols,
        actual_columns=actual_cols,
        missing_columns=missing,
        extra_columns=extra,
        dtype_mismatches=mismatches,
        has_drift=has_drift,
    )


def audit_table_quality(
    df: pd.DataFrame,
    table_name: str,
    pk_cols: Optional[Sequence[str]] = None,
    expected_schema: Optional[Mapping[str, str]] = None,
    temporal_col: Optional[str] = None,
) -> TableSchemaProfile:
    """Esegue un audit deterministico di qualita su una singola tabella DataFrame."""
    row_count, col_count = df.shape
    issues: List[DataQualityIssue] = []
    penalty = 0.0

    dup_rows = int(df.duplicated().sum()) if row_count > 0 else 0
    dup_pct = round(float(dup_rows / row_count * 100.0), 2) if row_count > 0 else 0.0
    if dup_rows > 0:
        sev: Literal["warning", "critical"] = "critical" if dup_pct >= 5.0 else "warning"
        issues.append(
            DataQualityIssue(
                severity=sev,
                table=table_name,
                check_type="duplicate_rows",
                message=f"Rilevate {dup_rows} righe duplicate ({dup_pct:.2f}%).",
                metric_value=dup_pct,
            )
        )
        penalty += min(15.0, dup_pct * 1.5)

    declared_pk = [c for c in (pk_cols or []) if c in df.columns]
    missing_pk_cols = [c for c in (pk_cols or []) if c not in df.columns]
    if missing_pk_cols:
        issues.append(
            DataQualityIssue(
                severity="critical",
                table=table_name,
                check_type="missing_primary_key_column",
                message=f"Colonne di chiave primaria dichiarate ma assenti: {missing_pk_cols}.",
            )
        )
        penalty += 25.0

    pk_dup = 0
    pk_null = 0
    pk_valid: Optional[bool] = None
    if declared_pk and row_count > 0:
        pk_frame = df[declared_pk]
        pk_null = int(pk_frame.isna().any(axis=1).sum())
        non_null_pk = pk_frame.dropna()
        pk_dup = int(non_null_pk.duplicated().sum()) if len(non_null_pk) > 0 else 0
        pk_valid = bool(pk_null == 0 and pk_dup == 0)
        if not pk_valid:
            issues.append(
                DataQualityIssue(
                    severity="critical",
                    table=table_name,
                    column=",".join(declared_pk),
                    check_type="primary_key_violation",
                    message=f"Violazione PK su {declared_pk}: {pk_dup} duplicati e {pk_null} valori nulli.",
                    metric_value=float(pk_dup + pk_null),
                )
            )
            penalty += 25.0

    columns_profile: List[ColumnQualityProfile] = []
    candidate_pks: List[str] = []
    actual_dtypes: Dict[str, str] = {}

    for col in df.columns:
        s = df[col]
        dtype_str = str(s.dtype)
        actual_dtypes[str(col)] = dtype_str
        null_cnt = int(s.isna().sum())
        null_pct = round(float(null_cnt / row_count * 100.0), 2) if row_count > 0 else 0.0
        distinct_cnt = int(s.nunique(dropna=True))
        uniq_ratio = round(float(distinct_cnt / row_count), 4) if row_count > 0 else 0.0
        is_const = bool(row_count > 1 and distinct_cnt <= 1)

        is_float = pd.api.types.is_float_dtype(s)
        is_cand_pk = bool(
            row_count > 0
            and null_cnt == 0
            and distinct_cnt == row_count
            and not is_float
        )
        if is_cand_pk:
            candidate_pks.append(str(col))

        non_null = s.dropna()
        min_v: Optional[str] = None
        max_v: Optional[str] = None
        if len(non_null) > 0:
            if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
                min_v = str(non_null.min())
                max_v = str(non_null.max())
            sample_vals = [str(v)[:60] for v in non_null.head(3).tolist()]
        else:
            sample_vals = []

        if null_pct >= 20.0:
            sev_null: Literal["warning", "critical"] = "critical" if null_pct >= 50.0 else "warning"
            issues.append(
                DataQualityIssue(
                    severity=sev_null,
                    table=table_name,
                    column=str(col),
                    check_type="high_null_rate",
                    message=f"Colonna '{col}' presenta {null_pct:.1f}% di valori mancanti.",
                    metric_value=null_pct,
                )
            )
            penalty += 8.0 if sev_null == "critical" else 3.0

        if is_const:
            issues.append(
                DataQualityIssue(
                    severity="warning",
                    table=table_name,
                    column=str(col),
                    check_type="constant_column",
                    message=f"Colonna '{col}' costante (<= 1 valore distinto su {row_count} righe).",
                    metric_value=float(distinct_cnt),
                )
            )
            penalty += 2.0

        columns_profile.append(
            ColumnQualityProfile(
                name=str(col),
                dtype=dtype_str,
                null_count=null_cnt,
                null_pct=null_pct,
                distinct_count=distinct_cnt,
                uniqueness_ratio=uniq_ratio,
                is_constant=is_const,
                is_candidate_pk=is_cand_pk,
                min_val=min_v,
                max_val=max_v,
                sample_values=sample_vals,
            )
        )

    drift_report: Optional[SchemaDriftReport] = None
    if expected_schema is not None:
        drift_report = check_schema_drift(actual_dtypes, expected_schema)
        if drift_report.missing_columns:
            issues.append(
                DataQualityIssue(
                    severity="critical",
                    table=table_name,
                    check_type="schema_drift_missing_columns",
                    message=f"Colonne attese mancanti: {drift_report.missing_columns}.",
                    metric_value=float(len(drift_report.missing_columns)),
                )
            )
            penalty += 20.0
        if drift_report.dtype_mismatches:
            issues.append(
                DataQualityIssue(
                    severity="warning",
                    table=table_name,
                    check_type="schema_drift_dtype_mismatch",
                    message=f"Tipi difformi dallo schema atteso: {drift_report.dtype_mismatches}.",
                    metric_value=float(len(drift_report.dtype_mismatches)),
                )
            )
            penalty += 8.0

    temp_mono: Optional[bool] = None
    temp_gaps: Optional[int] = None
    if temporal_col and temporal_col in df.columns and row_count > 1:
        parsed = pd.to_datetime(df[temporal_col], errors="coerce").dropna()
        if len(parsed) > 1:
            temp_mono = bool(parsed.is_monotonic_increasing)
            sorted_dates = parsed.sort_values().drop_duplicates()
            diffs = sorted_dates.diff().dropna()
            if len(diffs) > 0:
                step = diffs.mode().iloc[0]
                if step > pd.Timedelta(0):
                    temp_gaps = int((diffs > step * 1.5).sum())
                    if temp_gaps > 0:
                        issues.append(
                            DataQualityIssue(
                                severity="warning",
                                table=table_name,
                                column=temporal_col,
                                check_type="temporal_gaps",
                                message=f"Rilevati {temp_gaps} salti temporali superiori al passo prevalente ({step}).",
                                metric_value=float(temp_gaps),
                            )
                        )

    score = round(max(0.0, 100.0 - penalty), 2)
    return TableSchemaProfile(
        table_name=table_name,
        row_count=row_count,
        column_count=col_count,
        duplicate_row_count=dup_rows,
        duplicate_row_pct=dup_pct,
        declared_pk=declared_pk,
        pk_duplicate_count=pk_dup,
        pk_null_count=pk_null,
        pk_valid=pk_valid,
        candidate_pks=candidate_pks,
        temporal_column=temporal_col if (temporal_col and temporal_col in df.columns) else None,
        temporal_monotonic_increasing=temp_mono,
        temporal_gap_count=temp_gaps,
        quality_score=score,
        columns=columns_profile,
        schema_drift=drift_report,
        issues=issues,
    )


def _classify_cardinality(
    child_unique: bool,
    parent_unique: bool,
    child_non_null: int,
    parent_non_null: int,
) -> Tuple[Literal["1:1", "1:N", "N:1", "M:N", "empty"], bool, str]:
    """Classifica la cardinalita reale parent -> child e individua rischi di esplosione M:N."""
    if child_non_null == 0 or parent_non_null == 0:
        return "empty", False, "||--o{"
    if parent_unique and child_unique:
        return "1:1", False, "||--||"
    if parent_unique and not child_unique:
        return "1:N", False, "||--o{"
    if not parent_unique and child_unique:
        return "N:1", False, "}o--||"
    return "M:N", True, "}o--o{"


def _audit_fk_dataframes(
    child_df: pd.DataFrame,
    child_table: str,
    child_col: str,
    parent_df: pd.DataFrame,
    parent_table: str,
    parent_col: str,
    origin: Literal["declared", "explicit", "inferred"],
) -> ForeignKeyAudit:
    c_ser = child_df[child_col]
    p_ser = parent_df[parent_col]
    c_null = int(c_ser.isna().sum())
    c_valid = c_ser.dropna()
    p_valid = p_ser.dropna()
    c_non_null = int(len(c_valid))
    p_non_null = int(len(p_valid))

    p_set = set(p_valid.unique().tolist())
    orphan_mask = ~c_valid.isin(p_set) if c_non_null > 0 else pd.Series(dtype=bool)
    orphan_rows = int(orphan_mask.sum()) if c_non_null > 0 else 0
    orphan_distinct = int(c_valid[orphan_mask].nunique()) if orphan_rows > 0 else 0
    orphan_pct = round(float(orphan_rows / c_non_null * 100.0), 2) if c_non_null > 0 else 0.0

    c_unique = bool(c_non_null > 0 and c_valid.nunique() == c_non_null)
    p_unique = bool(p_non_null > 0 and p_valid.nunique() == p_non_null)
    card, explosion, rel_sym = _classify_cardinality(c_unique, p_unique, c_non_null, p_non_null)

    return ForeignKeyAudit(
        child_table=child_table,
        child_column=child_col,
        parent_table=parent_table,
        parent_column=parent_col,
        origin=origin,
        child_non_null_count=c_non_null,
        child_null_count=c_null,
        orphan_row_count=orphan_rows,
        orphan_distinct_count=orphan_distinct,
        orphan_pct=orphan_pct,
        referential_integrity_passed=bool(orphan_rows == 0),
        cardinality=card,
        join_explosion_risk=explosion,
        mermaid_relation=rel_sym,
    )


def _audit_fk_sqlite(
    conn: sqlite3.Connection,
    child_table: str,
    child_col: str,
    parent_table: str,
    parent_col: str,
    origin: Literal["declared", "explicit", "inferred"],
) -> ForeignKeyAudit:
    ct = _quote_sql_ident(child_table)
    cc = _quote_sql_ident(child_col)
    pt = _quote_sql_ident(parent_table)
    pc = _quote_sql_ident(parent_col)

    cur = conn.cursor()
    c_total, c_non_null, c_distinct = cur.execute(
        f"SELECT COUNT(*), COUNT({cc}), COUNT(DISTINCT {cc}) FROM {ct}"
    ).fetchone()
    c_null = int(c_total - c_non_null)

    p_non_null, p_distinct = cur.execute(
        f"SELECT COUNT({pc}), COUNT(DISTINCT {pc}) FROM {pt}"
    ).fetchone()

    orphan_rows, orphan_distinct = cur.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT c.{cc}) "
        f"FROM {ct} c "
        f"LEFT JOIN {pt} p ON c.{cc} = p.{pc} "
        f"WHERE c.{cc} IS NOT NULL AND p.{pc} IS NULL"
    ).fetchone()
    orphan_rows = int(orphan_rows or 0)
    orphan_distinct = int(orphan_distinct or 0)
    orphan_pct = round(float(orphan_rows / c_non_null * 100.0), 2) if c_non_null > 0 else 0.0

    c_unique = bool(c_non_null > 0 and c_distinct == c_non_null)
    p_unique = bool(p_non_null > 0 and p_distinct == p_non_null)
    card, explosion, rel_sym = _classify_cardinality(c_unique, p_unique, int(c_non_null), int(p_non_null))

    return ForeignKeyAudit(
        child_table=child_table,
        child_column=child_col,
        parent_table=parent_table,
        parent_column=parent_col,
        origin=origin,
        child_non_null_count=int(c_non_null),
        child_null_count=c_null,
        orphan_row_count=orphan_rows,
        orphan_distinct_count=orphan_distinct,
        orphan_pct=orphan_pct,
        referential_integrity_passed=bool(orphan_rows == 0),
        cardinality=card,
        join_explosion_risk=explosion,
        mermaid_relation=rel_sym,
    )


def _infer_fk_candidates(
    tables: Sequence[TableSchemaProfile],
    existing_pairs: set,
) -> List[Tuple[str, str, str, str]]:
    """Inferisce chiavi esterne sicure incrociando nomi colonna *_id con le PK delle altre tabelle."""
    pk_lookup: Dict[str, List[Tuple[str, str]]] = {}
    for t in tables:
        primary_cols = t.declared_pk if len(t.declared_pk) == 1 else t.candidate_pks
        t_stem = t.table_name.lower().rstrip("s")
        for pk in primary_cols:
            pk_l = pk.lower()
            pk_lookup.setdefault(pk_l, []).append((t.table_name, pk))
            if pk_l == "id":
                pk_lookup.setdefault(f"{t_stem}_id", []).append((t.table_name, pk))
                pk_lookup.setdefault(f"{t.table_name.lower()}_id", []).append((t.table_name, pk))

    inferred: List[Tuple[str, str, str, str]] = []
    for child in tables:
        for col in child.columns:
            col_l = col.name.lower()
            if not (col_l.endswith("_id") or col_l in pk_lookup):
                continue
            targets = [
                (pt, pc) for (pt, pc) in pk_lookup.get(col_l, [])
                if pt != child.table_name
            ]
            if len(targets) == 1:
                pt, pc = targets[0]
                key = (child.table_name, col.name, pt, pc)
                if key not in existing_pairs:
                    inferred.append(key)
                    existing_pairs.add(key)
    return inferred


def render_schema_markdown(
    source_label: str,
    source_type: str,
    tables: Sequence[TableSchemaProfile],
    foreign_keys: Sequence[ForeignKeyAudit],
    issues: Sequence[DataQualityIssue],
    overall_score: float,
    ref_ok: bool,
    explosion_any: bool,
    mermaid_er: str,
) -> str:
    """Genera un documento Markdown leggibile e certificato dello schema per azzerare allucinazioni a valle."""
    total_rows = sum(t.row_count for t in tables)
    lines: List[str] = [
        f"# Schema Manifest & Data Quality Audit: `{source_label}`",
        "",
        f"- **Sorgente:** `{source_type}`",
        f"- **Tabelle:** {len(tables)} ({total_rows:,} righe totali)",
        f"- **Punteggio qualita complessivo:** {overall_score:.1f}/100",
        f"- **Integrita referenziale:** {'VERIFICATA' if ref_ok else 'VIOLATA'}",
        f"- **Rischio esplosione join (M:N):** {'RILEVATO' if explosion_any else 'Assente'}",
        "",
        "## Diagramma ER (Mermaid)",
        "",
        "```mermaid",
        mermaid_er,
        "```",
        "",
        "## Dizionario Tabelle e Colonne",
        "",
    ]

    fk_lookup: Dict[Tuple[str, str], str] = {
        (fk.child_table, fk.child_column): f"FK -> `{fk.parent_table}.{fk.parent_column}` ({fk.cardinality})"
        for fk in foreign_keys
    }

    for t in tables:
        pk_txt = ", ".join(f"`{c}`" for c in t.declared_pk) if t.declared_pk else "Nessuna dichiarata"
        cand_txt = ", ".join(f"`{c}`" for c in t.candidate_pks) if t.candidate_pks else "Nessuna"
        lines.append(
            f"### Tabella `{t.table_name}` ({t.row_count:,} righe, {t.column_count} colonne, score {t.quality_score:.1f}/100)"
        )
        lines.append(f"- **PK dichiarata:** {pk_txt} | **PK candidate:** {cand_txt} | **Righe duplicate:** {t.duplicate_row_count} ({t.duplicate_row_pct:.2f}%)")
        lines.append("")
        lines.append("| Colonna | Tipo | Chiave / Relazione | Null % | Distinti | Min / Max | Esempi |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | :--- | :--- |")
        pk_set = set(t.declared_pk)
        for col in t.columns:
            roles: List[str] = []
            if col.name in pk_set:
                roles.append("PK")
            elif col.is_candidate_pk:
                roles.append("PK candidata")
            fk_desc = fk_lookup.get((t.table_name, col.name))
            if fk_desc:
                roles.append(fk_desc)
            if col.is_constant:
                roles.append("COSTANTE")
            role_str = "; ".join(roles) if roles else "Attributo"
            bounds = f"{col.min_val} .. {col.max_val}" if (col.min_val is not None and col.max_val is not None) else ""
            samples = ", ".join(col.sample_values[:3]).replace("|", "/")
            lines.append(
                f"| `{col.name}` | `{col.dtype}` | {role_str} | {col.null_pct:.1f}% | {col.distinct_count:,} | {bounds} | {samples} |"
            )
        lines.append("")

    if foreign_keys:
        lines.extend([
            "## Relazioni e Cardinalita Verificate",
            "",
            "| Child | Parent | Origine | Cardinalita | Orfani | Null FK | Rischio Join M:N |",
            "| :--- | :--- | :--- | :---: | ---: | ---: | :---: |",
        ])
        for fk in foreign_keys:
            lines.append(
                f"| `{fk.child_table}.{fk.child_column}` | `{fk.parent_table}.{fk.parent_column}` | "
                f"{fk.origin} | `{fk.cardinality}` | {fk.orphan_row_count} ({fk.orphan_pct:.1f}%) | "
                f"{fk.child_null_count} | {'SI' if fk.join_explosion_risk else 'NO'} |"
            )
        lines.append("")

    if issues:
        lines.extend(["## Anomalie Rilevate", ""])
        for iss in issues:
            col_ref = f".`{iss.column}`" if iss.column else ""
            lines.append(f"- **[{iss.severity.upper()}]** `{iss.table}`{col_ref} (`{iss.check_type}`): {iss.message}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def build_mermaid_er_diagram(
    tables: Sequence[TableSchemaProfile],
    foreign_keys: Sequence[ForeignKeyAudit],
) -> str:
    """Genera un diagramma Mermaid erDiagram deterministico a partire dallo schema reale verificato."""
    fk_cols_by_table: Dict[str, set] = {}
    for fk in foreign_keys:
        fk_cols_by_table.setdefault(fk.child_table, set()).add(fk.child_column)

    lines = ["erDiagram"]
    for t in tables:
        t_id = _sanitize_mermaid_ident(t.table_name)
        lines.append(f"    {t_id} {{")
        pk_set = set(t.declared_pk)
        fk_set = fk_cols_by_table.get(t.table_name, set())
        for col in t.columns:
            c_id = _sanitize_mermaid_ident(col.name)
            c_type = re.sub(r"[^A-Za-z0-9_]", "_", col.dtype) or "text"
            tags = []
            if col.name in pk_set:
                tags.append("PK")
            if col.name in fk_set:
                tags.append("FK")
            tag_str = f" {','.join(tags)}" if tags else ""
            lines.append(f"        {c_type} {c_id}{tag_str}")
        lines.append("    }")

    for fk in foreign_keys:
        p_id = _sanitize_mermaid_ident(fk.parent_table)
        c_id = _sanitize_mermaid_ident(fk.child_table)
        status = "OK" if fk.referential_integrity_passed else f"ORPHANS_{fk.orphan_row_count}"
        label = f"{fk.child_column} ({fk.cardinality}, {status})"
        lines.append(f'    {p_id} {fk.mermaid_relation} {c_id} : "{label}"')

    return "\n".join(lines)


def audit_relational_source(
    source: Union[Path, str, Mapping[str, pd.DataFrame]],
    fk_rules: Optional[Sequence[Tuple[str, str, str, str]]] = None,
    pk_map: Optional[Mapping[str, Sequence[str]]] = None,
    expected_schemas: Optional[Mapping[str, Mapping[str, str]]] = None,
    infer_fks: bool = True,
) -> RelationalSchemaAudit:
    """
    Esegue l'audit integrale di qualita dati e integrita relazionale su:
    - un database SQLite (.db, .sqlite, .sqlite3),
    - una cartella contenente file tabellari (.csv, .parquet, .xlsx),
    - un dizionario {nome_tabella: DataFrame}.
    """
    pk_map = pk_map or {}
    expected_schemas = expected_schemas or {}
    tables_profiles: List[TableSchemaProfile] = []
    fk_audits: List[ForeignKeyAudit] = []
    all_issues: List[DataQualityIssue] = []

    if isinstance(source, (str, Path)):
        src_path = Path(source).resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"Sorgente relazionale non trovata: {src_path}")

        if src_path.is_file() and src_path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
            source_type: Literal["sqlite", "tabular_collection", "dataframe_map"] = "sqlite"
            source_label = src_path.name
            with sqlite3.connect(str(src_path)) as conn:
                cur = conn.cursor()
                table_names = [
                    r[0]
                    for r in cur.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                    ).fetchall()
                ]
                declared_fks: List[Tuple[str, str, str, str]] = []
                for t_name in table_names:
                    pragma_cols = cur.execute(f"PRAGMA table_info({_quote_sql_ident(t_name)})").fetchall()
                    ddl_pk = [r[1] for r in sorted(pragma_cols, key=lambda x: x[5]) if r[5] > 0]
                    effective_pk = list(pk_map.get(t_name, ddl_pk))
                    df_t = pd.read_sql_query(f"SELECT * FROM {_quote_sql_ident(t_name)}", conn)
                    prof = audit_table_quality(
                        df_t,
                        table_name=t_name,
                        pk_cols=effective_pk,
                        expected_schema=expected_schemas.get(t_name),
                    )
                    tables_profiles.append(prof)
                    all_issues.extend(prof.issues)

                    for fk_row in cur.execute(f"PRAGMA foreign_key_list({_quote_sql_ident(t_name)})").fetchall():
                        parent_t, child_c, parent_c = fk_row[2], fk_row[3], fk_row[4]
                        if parent_t in table_names and child_c and parent_c:
                            declared_fks.append((t_name, child_c, parent_t, parent_c))

                seen_fks = set()
                for child_t, child_c, parent_t, parent_c in declared_fks:
                    key = (child_t, child_c, parent_t, parent_c)
                    if key in seen_fks:
                        continue
                    seen_fks.add(key)
                    fk_audits.append(_audit_fk_sqlite(conn, child_t, child_c, parent_t, parent_c, origin="declared"))

                for child_t, child_c, parent_t, parent_c in (fk_rules or []):
                    key = (child_t, child_c, parent_t, parent_c)
                    if key in seen_fks or child_t not in table_names or parent_t not in table_names:
                        continue
                    seen_fks.add(key)
                    fk_audits.append(_audit_fk_sqlite(conn, child_t, child_c, parent_t, parent_c, origin="explicit"))

                if infer_fks:
                    for child_t, child_c, parent_t, parent_c in _infer_fk_candidates(tables_profiles, seen_fks):
                        fk_audits.append(_audit_fk_sqlite(conn, child_t, child_c, parent_t, parent_c, origin="inferred"))

        elif src_path.is_dir():
            source_type = "tabular_collection"
            source_label = src_path.name
            dfs: Dict[str, pd.DataFrame] = {}
            for ext in ("*.csv", "*.parquet", "*.xlsx"):
                for fp in sorted(src_path.glob(ext)):
                    df_t, _, _ = load_dataset_memory_safe(fp)
                    dfs[fp.stem] = df_t
            return _audit_dataframe_map(
                dfs,
                source_type=source_type,
                source_label=source_label,
                fk_rules=fk_rules,
                pk_map=pk_map,
                expected_schemas=expected_schemas,
                infer_fks=infer_fks,
            )
        else:
            df_single, _, _ = load_dataset_memory_safe(src_path)
            return _audit_dataframe_map(
                {src_path.stem: df_single},
                source_type="tabular_collection",
                source_label=src_path.name,
                fk_rules=fk_rules,
                pk_map=pk_map,
                expected_schemas=expected_schemas,
                infer_fks=False,
            )
    else:
        return _audit_dataframe_map(
            source,
            source_type="dataframe_map",
            source_label="in_memory_schema",
            fk_rules=fk_rules,
            pk_map=pk_map,
            expected_schemas=expected_schemas,
            infer_fks=infer_fks,
        )

    return _finalize_relational_audit(source_type, source_label, tables_profiles, fk_audits, all_issues)


def _audit_dataframe_map(
    dfs: Mapping[str, pd.DataFrame],
    source_type: Literal["sqlite", "tabular_collection", "dataframe_map"],
    source_label: str,
    fk_rules: Optional[Sequence[Tuple[str, str, str, str]]] = None,
    pk_map: Optional[Mapping[str, Sequence[str]]] = None,
    expected_schemas: Optional[Mapping[str, Mapping[str, str]]] = None,
    infer_fks: bool = True,
) -> RelationalSchemaAudit:
    pk_map = pk_map or {}
    expected_schemas = expected_schemas or {}
    tables_profiles: List[TableSchemaProfile] = []
    all_issues: List[DataQualityIssue] = []

    for t_name, df_t in dfs.items():
        prof = audit_table_quality(
            df_t,
            table_name=t_name,
            pk_cols=pk_map.get(t_name),
            expected_schema=expected_schemas.get(t_name),
        )
        tables_profiles.append(prof)
        all_issues.extend(prof.issues)

    fk_audits: List[ForeignKeyAudit] = []
    seen_fks = set()
    for child_t, child_c, parent_t, parent_c in (fk_rules or []):
        if child_t not in dfs or parent_t not in dfs:
            continue
        if child_c not in dfs[child_t].columns or parent_c not in dfs[parent_t].columns:
            continue
        key = (child_t, child_c, parent_t, parent_c)
        if key in seen_fks:
            continue
        seen_fks.add(key)
        fk_audits.append(
            _audit_fk_dataframes(dfs[child_t], child_t, child_c, dfs[parent_t], parent_t, parent_c, origin="explicit")
        )

    if infer_fks and len(dfs) > 1:
        for child_t, child_c, parent_t, parent_c in _infer_fk_candidates(tables_profiles, seen_fks):
            fk_audits.append(
                _audit_fk_dataframes(dfs[child_t], child_t, child_c, dfs[parent_t], parent_t, parent_c, origin="inferred")
            )

    return _finalize_relational_audit(source_type, source_label, tables_profiles, fk_audits, all_issues)


def _finalize_relational_audit(
    source_type: Literal["sqlite", "tabular_collection", "dataframe_map"],
    source_label: str,
    tables_profiles: List[TableSchemaProfile],
    fk_audits: List[ForeignKeyAudit],
    all_issues: List[DataQualityIssue],
) -> RelationalSchemaAudit:
    ref_ok = True
    explosion_any = False

    for fk in fk_audits:
        if not fk.referential_integrity_passed:
            ref_ok = False
            all_issues.append(
                DataQualityIssue(
                    severity="critical",
                    table=fk.child_table,
                    column=fk.child_column,
                    check_type="orphan_foreign_key",
                    message=(
                        f"Chiavi orfane su {fk.child_table}.{fk.child_column} -> {fk.parent_table}.{fk.parent_column}: "
                        f"{fk.orphan_row_count} righe ({fk.orphan_pct:.2f}%)."
                    ),
                    metric_value=fk.orphan_pct,
                )
            )
        if fk.join_explosion_risk:
            explosion_any = True
            all_issues.append(
                DataQualityIssue(
                    severity="critical",
                    table=fk.child_table,
                    column=fk.child_column,
                    check_type="join_explosion_many_to_many",
                    message=(
                        f"Relazione M:N rilevata tra {fk.child_table}.{fk.child_column} e {fk.parent_table}.{fk.parent_column}: "
                        "un join diretto produce moltiplicazione cartesiana delle righe."
                    ),
                )
            )

    avg_table_score = float(np.mean([t.quality_score for t in tables_profiles])) if tables_profiles else 100.0
    rel_penalty = (15.0 if not ref_ok else 0.0) + (15.0 if explosion_any else 0.0)
    overall_score = round(max(0.0, avg_table_score - rel_penalty), 2)
    mermaid_er = build_mermaid_er_diagram(tables_profiles, fk_audits)
    schema_md = render_schema_markdown(
        source_label=source_label,
        source_type=source_type,
        tables=tables_profiles,
        foreign_keys=fk_audits,
        issues=all_issues,
        overall_score=overall_score,
        ref_ok=ref_ok,
        explosion_any=explosion_any,
        mermaid_er=mermaid_er,
    )

    total_rows = sum(t.row_count for t in tables_profiles)
    facts = [
        f"Schema verificato su {len(tables_profiles)} tabelle ({total_rows:,} righe totali), punteggio qualita complessivo {overall_score:.1f}/100.",
        f"Integrita referenziale: {'VERIFICATA' if ref_ok else 'VIOLATA'} su {len(fk_audits)} relazioni chiave esterna.",
    ]
    if explosion_any:
        facts.append("Rischio esplosione join rilevato: presente almeno una relazione M:N non aggregata.")
    for t in tables_profiles:
        pk_label = ", ".join(t.declared_pk) if t.declared_pk else (", ".join(t.candidate_pks[:2]) or "nessuna")
        facts.append(f"Tabella '{t.table_name}': {t.row_count:,} righe, {t.column_count} colonne, PK/candidata=[{pk_label}], score={t.quality_score:.1f}/100.")

    return RelationalSchemaAudit(
        source_type=source_type,
        source_label=source_label,
        table_count=len(tables_profiles),
        total_rows=total_rows,
        tables=tables_profiles,
        foreign_keys=fk_audits,
        overall_quality_score=overall_score,
        referential_integrity_passed=ref_ok,
        join_explosion_risk_detected=explosion_any,
        issues=all_issues,
        mermaid_er_diagram=mermaid_er,
        schema_markdown=schema_md,
        ground_truth_facts=facts,
    )
