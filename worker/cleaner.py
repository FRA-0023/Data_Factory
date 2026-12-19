"""
Data Cleaner Module per Data Factory OS.
Fornisce due regimi deterministici di preparazione dati:
1. Bonifica conservativa general-purpose (clean) con normalizzazione nomi, conversione tipi e flag di imputazione.
2. Esecuzione neurosimbolica a 4 gate guidata da contratto ODCS v3.2 (execute_odcs_contract) in Polars/Pandas,
   priva di imputazioni globali distorsive sui campioni di stima econometrica, con esportazione dell'Attrition Ledger
   e verifica automatica del Selection Drift sul target.
"""

import csv
import hashlib
import re
from pathlib import Path
from typing import Union, Optional, List, Tuple

import numpy as np
import pandas as pd
import polars as pl

from worker.reader import load_dataset_memory_safe
from worker.contracts import (
    CleaningDirectives,
    CleaningAudit,
    ODCSContract,
    FeasibilityRule,
    AttritionStage,
    AttritionLedger,
)
from worker.profiler import is_index_or_temporal_col


class SelectionDriftError(ValueError):
    """Sollevata quando il complete-case filter al Gate 3 altera la media del target oltre la soglia contrattuale."""


class DataCleaner:
    """Esecutore deterministico della bonifica tabulare e dei contratti ODCS v3.2."""

    def __init__(self, directives: Optional[CleaningDirectives] = None):
        self.directives = directives or CleaningDirectives()

    @staticmethod
    def _normalize_column_names(df: pd.DataFrame) -> Tuple[pd.DataFrame, bool]:
        new_cols = []
        for col in df.columns:
            clean_name = str(col).strip()
            clean_name = re.sub(r"[^\w\s-]", "", clean_name)
            clean_name = re.sub(r"[\s-]+", "_", clean_name).strip("_").lower()
            new_cols.append(clean_name)
        changed = list(df.columns) != new_cols
        if changed:
            df = df.copy()
            df.columns = new_cols
        return df, changed

    @staticmethod
    def _replace_sentinels_and_cast(
        df: pd.DataFrame,
        sentinel_values: List[str],
        cast_dates: bool = True,
        cast_numerics: bool = True,
    ) -> Tuple[pd.DataFrame, List[str], List[str]]:
        df = df.copy()
        modified_cols: List[str] = []
        transformations: List[str] = []

        sentinels_str = {s.lower() for s in sentinel_values}
        numeric_sentinels = set()
        for s in sentinel_values:
            try:
                numeric_sentinels.add(float(s))
            except ValueError:
                pass

        for col in df.columns:
            series = df[col]
            if series.dtype == "object":
                mask = series.astype(str).str.strip().str.lower().isin(sentinels_str)
                if mask.any():
                    df.loc[mask, col] = np.nan
                    if col not in modified_cols:
                        modified_cols.append(col)
                    transformations.append(f"Colonna '{col}': sostituiti {int(mask.sum())} valori sentinella con NaN.")
            elif pd.api.types.is_numeric_dtype(series):
                mask = series.isin(numeric_sentinels)
                if mask.any():
                    df.loc[mask, col] = np.nan
                    if col not in modified_cols:
                        modified_cols.append(col)
                    transformations.append(f"Colonna '{col}': sostituiti {int(mask.sum())} valori numerici sentinella con NaN.")

        for col in df.columns:
            series = df[col]
            if series.dtype == "object":
                valid_str = series.dropna().astype(str).str.strip()
                if len(valid_str) == 0:
                    continue
                sample_50 = valid_str.head(50)

                if cast_dates:
                    date_matches = sample_50.str.match(r"^\d{4}[-/]\d{2}[-/]\d{2}") | sample_50.str.match(r"^\d{2}[-/]\d{2}[-/]\d{4}")
                    if date_matches.mean() > 0.8:
                        df[col] = pd.to_datetime(df[col], errors="coerce")
                        if col not in modified_cols:
                            modified_cols.append(col)
                        transformations.append(f"Colonna '{col}': convertita da stringa a Datetime ISO.")
                        continue

                if cast_numerics:
                    num_matches = sample_50.str.match(r"^[€$£]?\s*[-+]?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?\s*[%€$£]?$")
                    if num_matches.mean() > 0.8:
                        cleaned_nums = (
                            series.astype(str)
                            .str.replace(r"[€$£%\s]", "", regex=True)
                            .str.replace(".", "", regex=False)
                            .str.replace(",", ".", regex=False)
                        )
                        df[col] = pd.to_numeric(cleaned_nums, errors="coerce")
                        if col not in modified_cols:
                            modified_cols.append(col)
                        transformations.append(f"Colonna '{col}': convertita da stringa monetaria o percentuale a float64.")

        return df, modified_cols, transformations

    def clean(
        self,
        source: Union[pd.DataFrame, Path, str],
        output_path: Optional[Union[Path, str]] = None,
    ) -> Tuple[pd.DataFrame, CleaningAudit]:
        """Esegue la pipeline di bonifica conservativa con tracciamento esplicito delle imputazioni."""
        if isinstance(source, (str, Path)):
            src_path = Path(source).resolve()
            if not src_path.exists():
                raise FileNotFoundError(f"Dataset non trovato al percorso: {src_path}")
            df, _, _ = load_dataset_memory_safe(src_path)
        else:
            df = source.copy()

        raw_rows, raw_cols = df.shape
        dropped_cols: List[str] = []
        imputed_cols: List[str] = []
        clipped_cols: List[str] = []
        transformations: List[str] = []

        if self.directives.strip_column_names:
            df, changed = self._normalize_column_names(df)
            if changed:
                transformations.append("Normalizzati i nomi delle colonne in formato snake_case pulito.")

        if self.directives.replace_sentinels:
            df, modified_cols, cast_transforms = self._replace_sentinels_and_cast(
                df,
                sentinel_values=self.directives.sentinel_values,
                cast_dates=self.directives.cast_datetime_strings,
                cast_numerics=self.directives.cast_numeric_strings,
            )
            transformations.extend(cast_transforms)
        else:
            df, modified_cols, cast_transforms = self._replace_sentinels_and_cast(
                df,
                sentinel_values=[],
                cast_dates=self.directives.cast_datetime_strings,
                cast_numerics=self.directives.cast_numeric_strings,
            )
            transformations.extend(cast_transforms)

        for col in list(df.columns):
            n_unq = df[col].nunique(dropna=True)
            if self.directives.drop_zero_variance and n_unq <= 1:
                df.drop(columns=[col], inplace=True)
                dropped_cols.append(col)
                transformations.append(f"Rimossa colonna costante a varianza nulla '{col}'.")
            elif self.directives.drop_surrogate_keys and n_unq == len(df) and col.lower().startswith(("unnamed", "index", "id_")):
                df.drop(columns=[col], inplace=True)
                dropped_cols.append(col)
                transformations.append(f"Rimossa chiave surrogata '{col}'.")

        if self.directives.track_imputations:
            for col in list(df.columns):
                if df[col].isna().any():
                    null_pct = df[col].isna().mean() * 100.0
                    if null_pct > 70.0:
                        continue

                    flag_col = f"{col}_is_imputed"
                    df[flag_col] = df[col].isna().astype(int)

                    if pd.api.types.is_numeric_dtype(df[col]):
                        fill_val = df[col].median()
                        df[col] = df[col].fillna(fill_val)
                    else:
                        fill_val = df[col].mode().iloc[0] if not df[col].mode().empty else "non_dichiarato"
                        df[col] = df[col].fillna(fill_val)

                    imputed_cols.append(col)
                    transformations.append(
                        f"Colonna '{col}': imputati {int(df[flag_col].sum())} valori mancanti con valore tipico ({fill_val}) e creata flag '{flag_col}'."
                    )

        if self.directives.clip_outliers:
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]) and not is_index_or_temporal_col(col) and not col.endswith("_is_imputed"):
                    p01 = df[col].quantile(0.01)
                    p99 = df[col].quantile(0.99)
                    if p99 > p01:
                        df[col] = df[col].clip(lower=p01, upper=p99)
                        clipped_cols.append(col)
                        transformations.append(
                            f"Colonna '{col}': eseguito capping degli estremi al 1 e 99 percentile [{p01:.2f} .. {p99:.2f}]."
                        )

        clean_rows, clean_cols = df.shape

        clean_file_str: Optional[str] = None
        if output_path:
            out_p = Path(output_path).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if out_p.suffix.lower() in {".parquet", ".pq"}:
                df.to_parquet(out_p, index=False)
            else:
                df.to_csv(out_p, index=False)
            clean_file_str = str(out_p)

        audit = CleaningAudit(
            raw_rows=raw_rows,
            raw_cols=raw_cols,
            clean_rows=clean_rows,
            clean_cols=clean_cols,
            dropped_columns=dropped_cols,
            modified_columns=modified_cols,
            imputed_columns=imputed_cols,
            outliers_clipped_columns=clipped_cols,
            transformations_applied=transformations,
            clean_file_path=clean_file_str,
        )
        return df, audit

    @staticmethod
    def _apply_feasibility_rule_polars(df_pl: pl.DataFrame, rule: FeasibilityRule) -> pl.DataFrame:
        if rule.column not in df_pl.columns:
            return df_pl
        col_expr = pl.col(rule.column)
        op = rule.operator
        if op == "not_null":
            return df_pl.filter(col_expr.is_not_null())
        if op == ">":
            return df_pl.filter(col_expr.is_null() | (col_expr > rule.value))
        if op == ">=":
            return df_pl.filter(col_expr.is_null() | (col_expr >= rule.value))
        if op == "<":
            return df_pl.filter(col_expr.is_null() | (col_expr < rule.value))
        if op == "<=":
            return df_pl.filter(col_expr.is_null() | (col_expr <= rule.value))
        if op == "==":
            return df_pl.filter(col_expr.is_null() | (col_expr == rule.value))
        if op == "!=":
            return df_pl.filter(col_expr.is_null() | (col_expr != rule.value))
        if op == "between" and rule.value is not None and rule.upper_value is not None:
            return df_pl.filter(col_expr.is_null() | col_expr.is_between(rule.value, rule.upper_value))
        if op == "in" and isinstance(rule.value, list):
            return df_pl.filter(col_expr.is_null() | col_expr.is_in(rule.value))
        return df_pl

    def execute_odcs_contract(
        self,
        source: Union[pd.DataFrame, Path, str],
        contract: ODCSContract,
        output_clean_path: Optional[Union[Path, str]] = None,
        attrition_csv_path: Optional[Union[Path, str]] = None,
        strict_drift: bool = False,
    ) -> Tuple[pd.DataFrame, AttritionLedger]:
        """
        Esegue la pipeline neurosimbolica a 4 gate conforme allo standard reproducible-economics-report:
        Gate 1: Deduplicazione su chiave primaria.
        Gate 2: Filtro di supporto teorico (Domain Feasibility).
        Gate 3: Complete-Case Listwise Deletion sulle sole colonne di stima con controllo Selection Drift.
        Gate 4: Gestione non parametrica delle code estreme secondo contratto (preserve, winsorize o IQR trim).
        Esporta automaticamente table1_sample_attrition.csv e calcola l'hash SHA-256 del campione comune.
        """
        if isinstance(source, (str, Path)):
            src_path = Path(source).resolve()
            if not src_path.exists():
                raise FileNotFoundError(f"Dataset non trovato al percorso: {src_path}")
            df_raw, _, _ = load_dataset_memory_safe(src_path)
        else:
            df_raw = source.copy()

        raw_rows = len(df_raw)
        df_work = df_raw.copy()

        if contract.normalize_column_names:
            df_work, _ = self._normalize_column_names(df_work)

        if contract.replace_sentinels:
            df_work, _, _ = self._replace_sentinels_and_cast(
                df_work,
                sentinel_values=contract.sentinel_values,
                cast_dates=True,
                cast_numerics=True,
            )

        df_pl = pl.from_pandas(df_work)
        stages: List[AttritionStage] = []

        # Gate 1: Deduplicazione deterministica su chiavi primarie per azzerare doppie registrazioni transazionali o contabili.
        n_before_g1 = df_pl.height
        valid_pks = [k for k in contract.primary_keys if k in df_pl.columns]
        if valid_pks:
            df_pl = df_pl.unique(subset=valid_pks, keep="first", maintain_order=True)
            g1_rationale = f"Deduplicazione deterministica su chiave primaria ({', '.join(valid_pks)})"
        else:
            df_pl = df_pl.unique(maintain_order=True)
            g1_rationale = "Rimozione record duplicati esatti sull'intero vettore riga"
        n_after_g1 = df_pl.height
        stages.append(AttritionStage(
            stage_order=1,
            gate_name="Gate 1: Primary Key Deduplication",
            rows_before=n_before_g1,
            rows_after=n_after_g1,
            rows_dropped=n_before_g1 - n_after_g1,
            retained_pct=round((n_after_g1 / max(1, raw_rows)) * 100.0, 2),
            rationale=g1_rationale,
        ))

        # Gate 2: Filtro di supporto teorico per escludere record economicamente impossibili (es. ricavi negativi o tassi non convessi).
        n_before_g2 = df_pl.height
        for rule in contract.feasibility_rules:
            df_pl = self._apply_feasibility_rule_polars(df_pl, rule)
        n_after_g2 = df_pl.height
        g2_rationale = (
            f"Applicazione di {len(contract.feasibility_rules)} regole di supporto economico ammissibile"
            if contract.feasibility_rules
            else "Nessun vincolo di dominio violato"
        )
        stages.append(AttritionStage(
            stage_order=2,
            gate_name="Gate 2: Domain Feasibility Filter",
            rows_before=n_before_g2,
            rows_after=n_after_g2,
            rows_dropped=n_before_g2 - n_after_g2,
            retained_pct=round((n_after_g2 / max(1, raw_rows)) * 100.0, 2),
            rationale=g2_rationale,
        ))

        # Calcolo del baseline pre-trattamento per quantificare il selection drift sul target ed evitare stime distorte downstream.
        target_col = contract.target_col if contract.target_col and contract.target_col in df_pl.columns else None
        mean_before_g3: Optional[float] = None
        if target_col and df_pl.schema[target_col].is_numeric():
            s_pre = df_pl[target_col].drop_nulls()
            if len(s_pre) > 0:
                mean_before_g3 = float(s_pre.mean())

        # Gate 3: Complete-case listwise deletion sulle variabili di stima; vietata l'imputazione con media/mediana che attenuerebbe artificialmente la varianza.
        n_before_g3 = df_pl.height
        est_cols = [c for c in contract.estimation_columns if c in df_pl.columns]
        if target_col and target_col not in est_cols:
            est_cols.append(target_col)
        if est_cols:
            df_pl = df_pl.drop_nulls(subset=est_cols)
            g3_rationale = f"Allineamento Common Sample (complete-case) su {len(est_cols)} variabili di stima senza imputazioni sintetiche"
        else:
            g3_rationale = "Nessuna colonna di stima soggetta a listwise deletion"
        n_after_g3 = df_pl.height

        mean_after_g3: Optional[float] = None
        drift_pct = 0.0
        if target_col and mean_before_g3 is not None and df_pl.height > 0:
            s_post = df_pl[target_col].drop_nulls()
            if len(s_post) > 0:
                mean_after_g3 = float(s_post.mean())
                if abs(mean_before_g3) > 1e-9:
                    drift_pct = round(abs(mean_after_g3 - mean_before_g3) / abs(mean_before_g3) * 100.0, 2)

        drift_ok = drift_pct <= contract.max_target_drift_pct
        stages.append(AttritionStage(
            stage_order=3,
            gate_name="Gate 3: Common Sample Complete-Case",
            rows_before=n_before_g3,
            rows_after=n_after_g3,
            rows_dropped=n_before_g3 - n_after_g3,
            retained_pct=round((n_after_g3 / max(1, raw_rows)) * 100.0, 2),
            rationale=f"{g3_rationale} (Target drift: {drift_pct:.2f}%)",
        ))

        if strict_drift and not drift_ok:
            raise SelectionDriftError(
                f"Selection Drift su '{target_col}' pari a {drift_pct:.2f}%, superiore alla soglia contrattuale ({contract.max_target_drift_pct:.2f}%)."
            )

        # Gate 4: Trattamento non parametrico delle code estreme (trimming 3x IQR o winsorization) per preservare la robustezza delle varianze asintotiche.
        n_before_g4 = df_pl.height
        outlier_cols = [
            c for c in (contract.outlier_columns or [col for col, dt in df_pl.schema.items() if dt.is_numeric() and not is_index_or_temporal_col(col) and col != target_col])
            if c in df_pl.columns and df_pl.schema[c].is_numeric()
        ]
        if contract.outlier_policy == "iqr_trim_3x" and outlier_cols and df_pl.height > 10:
            mask_expr = pl.lit(True)
            for c in outlier_cols:
                q25 = float(df_pl[c].quantile(0.25))
                q75 = float(df_pl[c].quantile(0.75))
                iqr = q75 - q25
                if iqr > 0:
                    low_b = q25 - 3.0 * iqr
                    high_b = q75 + 3.0 * iqr
                    mask_expr = mask_expr & (pl.col(c).is_null() | pl.col(c).is_between(low_b, high_b))
            df_pl = df_pl.filter(mask_expr)
            g4_rationale = f"Trimming non parametrico estremo (3x IQR) su {len(outlier_cols)} grandezze continue"
        elif contract.outlier_policy == "winsorize_1_99" and outlier_cols and df_pl.height > 10:
            clip_exprs = []
            for c in outlier_cols:
                p01 = float(df_pl[c].quantile(0.01))
                p99 = float(df_pl[c].quantile(0.99))
                if p99 > p01:
                    clip_exprs.append(pl.col(c).clip(p01, p99).alias(c))
            if clip_exprs:
                df_pl = df_pl.with_columns(clip_exprs)
            g4_rationale = f"Winsorization conservativa (1 e 99 percentile) su {len(outlier_cols)} grandezze continue"
        else:
            g4_rationale = "Preservazione integrale delle code empiriche (nessun taglio arbitrario)"

        n_after_g4 = df_pl.height
        stages.append(AttritionStage(
            stage_order=4,
            gate_name="Gate 4: Non-Parametric Tail Policy",
            rows_before=n_before_g4,
            rows_after=n_after_g4,
            rows_dropped=n_before_g4 - n_after_g4,
            retained_pct=round((n_after_g4 / max(1, raw_rows)) * 100.0, 2),
            rationale=g4_rationale,
        ))

        df_final = df_pl.to_pandas()
        csv_bytes = df_final.to_csv(index=False).encode("utf-8")
        sample_sha256 = hashlib.sha256(csv_bytes).hexdigest()

        clean_path_str: Optional[str] = None
        if output_clean_path:
            out_clean = Path(output_clean_path).resolve()
            out_clean.parent.mkdir(parents=True, exist_ok=True)
            if out_clean.suffix.lower() in {".parquet", ".pq"}:
                df_pl.write_parquet(out_clean)
            else:
                df_pl.write_csv(out_clean)
            clean_path_str = str(out_clean)

        attrition_path_str: Optional[str] = None
        if attrition_csv_path:
            out_attr = Path(attrition_csv_path).resolve()
            out_attr.parent.mkdir(parents=True, exist_ok=True)
            with open(out_attr, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["stage_order", "gate_name", "rows_before", "rows_after", "rows_dropped", "retained_pct", "rationale"])
                for st in stages:
                    writer.writerow([st.stage_order, st.gate_name, st.rows_before, st.rows_after, st.rows_dropped, st.retained_pct, st.rationale])
            attrition_path_str = str(out_attr)

        ledger = AttritionLedger(
            contract_id=contract.contract_id,
            raw_rows=raw_rows,
            final_rows=n_after_g4,
            overall_retained_pct=round((n_after_g4 / max(1, raw_rows)) * 100.0, 2),
            target_col=target_col,
            target_mean_before_gate3=round(mean_before_g3, 4) if mean_before_g3 is not None else None,
            target_mean_after_gate3=round(mean_after_g3, 4) if mean_after_g3 is not None else None,
            target_drift_pct=drift_pct,
            drift_within_bounds=drift_ok,
            max_allowed_drift_pct=contract.max_target_drift_pct,
            sample_sha256=sample_sha256,
            attrition_csv_path=attrition_path_str,
            clean_file_path=clean_path_str,
            stages=stages,
        )
        return df_final, ledger
