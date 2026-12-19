"""
Universal Dataset Reader per Data Factory OS.
Fornisce caricamento memory-safe e ispezione lazy Polars per formati tabulari eterogenei:
CSV, TSV, Parquet, Stata (.dta), Excel (.xlsx, .xls) e Feather/Arrow.
"""

from pathlib import Path
from typing import Tuple, Dict, Any, Union, Optional, List

import numpy as np
import pandas as pd
import polars as pl

_SUPPORTED_EXTENSIONS = {
    ".csv", ".tsv", ".parquet", ".pq", ".dta", ".xlsx", ".xls", ".feather", ".arrow"
}

MAX_DATASET_FULL_LOAD_BYTES = 100 * 1024 * 1024
MAX_SAMPLE_ROWS_LARGE_DATASET = 100_000


def get_supported_extensions() -> List[str]:
    """Restituisce l'elenco ordinato delle estensioni tabulari supportate."""
    return sorted(list(_SUPPORTED_EXTENSIONS))


def is_supported_dataset(file_path: Union[Path, str]) -> bool:
    """Verifica se il percorso punta a un formato dataset tabulare supportato."""
    p = Path(file_path)
    return p.suffix.lower() in _SUPPORTED_EXTENSIONS


def scan_dataset_lazy(file_path: Union[Path, str]) -> Optional[pl.LazyFrame]:
    """
    Apre un Polars LazyFrame a costo RAM prossimo allo zero per formati nativi Polars
    (Parquet, CSV, TSV, Feather/IPC). Restituisce None per formati che richiedono driver esterni (.dta, .xlsx).
    """
    p = Path(file_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"File non trovato: {p}")

    ext = p.suffix.lower()
    if ext in {".parquet", ".pq"}:
        return pl.scan_parquet(p)
    if ext in {".feather", ".arrow"}:
        return pl.scan_ipc(p)
    if ext in {".csv", ".tsv"}:
        sep = "\t" if ext == ".tsv" else ","
        try:
            return pl.scan_csv(p, separator=sep, infer_schema_length=2000, ignore_errors=True)
        except Exception:
            return None
    return None


def inspect_dataset_polars(file_path: Union[Path, str]) -> Dict[str, Any]:
    """
    Esegue una profilazione vettorizzata sull'intero file tramite Polars LazyFrame quando disponibile,
    calcolando conteggio esatto delle righe, valori nulli, cardinalità e quantili senza troncamenti arbitrari.
    """
    p = Path(file_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"File non trovato: {p}")

    schema_meta = inspect_schema_fast(p)
    lf = scan_dataset_lazy(p)

    if lf is not None:
        try:
            schema = lf.collect_schema()
            col_names = list(schema.names())
            total_rows = int(lf.select(pl.len()).collect().item())
            null_counts_row = lf.null_count().collect().row(0, named=True) if col_names else {}
            nunique_exprs = [pl.col(c).n_unique().alias(c) for c in col_names]
            nunique_row = lf.select(nunique_exprs).collect().row(0, named=True) if nunique_exprs else {}
            head_df = lf.head(5).collect()

            columns_summary = []
            for c in col_names:
                dtype_str = str(schema[c])
                n_null = int(null_counts_row.get(c, 0))
                null_pct = round((n_null / total_rows * 100.0), 2) if total_rows > 0 else 0.0
                sample_vals = [str(v) for v in head_df[c].drop_nulls().head(3).to_list()]
                columns_summary.append({
                    "name": c,
                    "dtype": dtype_str,
                    "null_count": n_null,
                    "null_pct": null_pct,
                    "nunique": int(nunique_row.get(c, 0)),
                    "sample_values": sample_vals,
                })

            return {
                "file_name": p.name,
                "file_path": str(p),
                "format": schema_meta["format"],
                "file_size_bytes": schema_meta["file_size_bytes"],
                "engine": "polars_lazy_exact",
                "total_rows": total_rows,
                "total_cols": len(col_names),
                "columns": columns_summary,
            }
        except Exception:
            pass

    df, is_sampled, total_rows = load_dataset_memory_safe(p)
    columns_summary = []
    denom = max(1, len(df))
    for c in df.columns:
        n_null = int(df[c].isna().sum())
        columns_summary.append({
            "name": str(c),
            "dtype": str(df[c].dtype),
            "null_count": n_null,
            "null_pct": round(n_null / denom * 100.0, 2),
            "nunique": int(df[c].nunique(dropna=True)),
            "sample_values": [str(v) for v in df[c].dropna().head(3).tolist()],
        })

    return {
        "file_name": p.name,
        "file_path": str(p),
        "format": schema_meta["format"],
        "file_size_bytes": schema_meta["file_size_bytes"],
        "engine": "sampled_fallback" if is_sampled else "eager_exact",
        "total_rows": int(total_rows),
        "total_cols": len(df.columns),
        "columns": columns_summary,
    }


def inspect_schema_fast(file_path: Union[Path, str]) -> Dict[str, Any]:
    """Legge intestazione, formato e tipi nativi senza materializzare l'intero dataset in RAM."""
    p = Path(file_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"File non trovato: {p}")

    ext = p.suffix.lower()
    file_size_bytes = p.stat().st_size

    if ext in [".parquet", ".pq"]:
        try:
            import pyarrow.parquet as pq
            schema = pq.read_schema(p)
            col_names = schema.names
            dtypes = {name: str(schema.field(name).type) for name in col_names}
            return {
                "format": "parquet",
                "columns": col_names,
                "dtypes": dtypes,
                "file_size_bytes": file_size_bytes,
            }
        except ImportError:
            schema = pl.scan_parquet(p).collect_schema()
            return {
                "format": "parquet",
                "columns": list(schema.names()),
                "dtypes": {k: str(v) for k, v in schema.items()},
                "file_size_bytes": file_size_bytes,
            }

    if ext == ".dta":
        try:
            import pyreadstat
            _, meta = pyreadstat.read_dta(p, metadataonly=True)
            col_names = meta.column_names
            dtypes = {col: str(t) for col, t in zip(col_names, meta.readstat_variable_types.values())}
            return {
                "format": "stata_dta",
                "columns": col_names,
                "dtypes": dtypes,
                "labels": meta.column_labels,
                "file_size_bytes": file_size_bytes,
                "estimated_rows": meta.number_rows,
            }
        except ImportError:
            df_head = pd.read_stata(p, iterator=True)
            col_names = list(df_head.variable_labels().keys())
            return {
                "format": "stata_dta",
                "columns": col_names,
                "dtypes": {},
                "file_size_bytes": file_size_bytes,
            }

    if ext in [".xlsx", ".xls"]:
        df_head = pd.read_excel(p, nrows=5)
        return {
            "format": "excel",
            "columns": list(df_head.columns),
            "dtypes": {str(k): str(v) for k, v in df_head.dtypes.items()},
            "file_size_bytes": file_size_bytes,
        }

    if ext in [".feather", ".arrow"]:
        import pyarrow.feather as feather
        schema = feather.read_table(p, memory_map=True).schema
        return {
            "format": "arrow_feather",
            "columns": schema.names,
            "dtypes": {name: str(schema.field(name).type) for name in schema.names},
            "file_size_bytes": file_size_bytes,
        }

    sep = "\t" if ext == ".tsv" else ","
    try:
        df_head = pd.read_csv(p, nrows=5, sep=sep)
    except Exception:
        df_head = pd.read_csv(p, nrows=5, sep=None, engine="python")
    return {
        "format": "csv",
        "columns": list(df_head.columns),
        "dtypes": {str(k): str(v) for k, v in df_head.dtypes.items()},
        "file_size_bytes": file_size_bytes,
    }


def _systematic_downsample_pandas(df: pd.DataFrame, sample_rows: int) -> pd.DataFrame:
    """
    Campionamento sistematico equidistante lungo l'intero indice del DataFrame.
    Preserva la rappresentatività temporale e geografica nei file ordinati evitando il troncamento in testa.
    """
    # La spaziatura lineare equidistante lungo l'intero asse delle osservazioni preserva l'eterogeneita delle code e i trend stagionali, evitando le distorsioni tipiche del campionamento uniforme casuale o dei tagli arbitrari in testa/coda.
    total = len(df)
    if total <= sample_rows:
        return df
    indices = np.linspace(0, total - 1, num=sample_rows, dtype=int)
    return df.iloc[indices].reset_index(drop=True)


def cluster_downsample_pandas(
    df: pd.DataFrame,
    entity_col: str,
    sample_rows: int,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Campionamento a grappolo per dati panel: seleziona intere entità fino al raggiungimento
    del budget di righe per preservare le traiettorie longitudinali complete intra-entità.
    """
    total = len(df)
    if total <= sample_rows or entity_col not in df.columns:
        return df if total <= sample_rows else _systematic_downsample_pandas(df, sample_rows)

    unique_entities = df[entity_col].dropna().unique()
    n_entities = len(unique_entities)
    if n_entities <= 1:
        return _systematic_downsample_pandas(df, sample_rows)

    rng = np.random.default_rng(seed)
    shuffled = np.array(unique_entities, copy=True)
    rng.shuffle(shuffled)

    avg_rows_per_entity = max(1.0, total / n_entities)
    target_entities = max(1, min(n_entities, int(round(sample_rows / avg_rows_per_entity))))
    selected = set(shuffled[:target_entities].tolist())
    sampled = df[df[entity_col].isin(selected)]

    # Se poche entità ad altissima frequenza superano il tetto di oltre il 50%, applica un trim solo sui cluster eccedenti mantenendo intatte le serie selezionate.
    if len(sampled) > int(sample_rows * 1.5) and target_entities > 1:
        counts = df.loc[df[entity_col].isin(selected), entity_col].value_counts()
        kept_entities: List[Any] = []
        acc = 0
        for ent in shuffled[:target_entities]:
            c = int(counts.get(ent, 0))
            if acc == 0 or acc + c <= sample_rows:
                kept_entities.append(ent)
                acc += c
            if acc >= sample_rows:
                break
        sampled = df[df[entity_col].isin(kept_entities)]

    return sampled.reset_index(drop=True)


def _cluster_downsample_polars_lazy(
    lf: pl.LazyFrame,
    entity_col: str,
    total_rows: int,
    sample_rows: int,
    seed: int = 42,
) -> Optional[pd.DataFrame]:
    """Campionamento a grappolo out-of-core su Polars LazyFrame per preservare i panel longitudinali."""
    try:
        schema_names = lf.collect_schema().names()
        if entity_col not in schema_names:
            return None
        entities = lf.select(pl.col(entity_col).drop_nulls().unique()).collect()[entity_col].to_list()
        if len(entities) <= 1:
            return None
        rng = np.random.default_rng(seed)
        indices = np.arange(len(entities))
        rng.shuffle(indices)
        avg_rows = max(1.0, total_rows / len(entities))
        target_k = max(1, min(len(entities), int(round(sample_rows / avg_rows))))
        selected = [entities[i] for i in indices[:target_k]]
        df_sub = lf.filter(pl.col(entity_col).is_in(selected)).collect().to_pandas()
        if len(df_sub) > int(sample_rows * 1.5) and len(selected) > 1:
            return cluster_downsample_pandas(df_sub, entity_col, sample_rows, seed=seed)
        return df_sub
    except Exception:
        return None


def load_dataset_memory_safe(
    file_path: Union[Path, str],
    max_bytes: int = MAX_DATASET_FULL_LOAD_BYTES,
    sample_rows: int = MAX_SAMPLE_ROWS_LARGE_DATASET,
    entity_col: Optional[str] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, bool, int]:
    """
    Carica un dataset tabulare con protezione di memoria.
    Quando `entity_col` è specificato su dataset eccedenti `sample_rows`, esegue un campionamento a grappolo
    su intere entità per evitare la frammentazione dei panel longitudinali; altrimenti applica il campionamento
    sistematico equidistante. Restituisce (df, is_sampled, total_rows).
    """
    p = Path(file_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"File non trovato: {p}")

    ext = p.suffix.lower()
    file_size = p.stat().st_size

    def _downsample_df(frame: pd.DataFrame) -> pd.DataFrame:
        if entity_col and entity_col in frame.columns:
            return cluster_downsample_pandas(frame, entity_col, sample_rows, seed=seed)
        return _systematic_downsample_pandas(frame, sample_rows)

    if ext in [".parquet", ".pq"]:
        try:
            lf = pl.scan_parquet(p)
            total_rows = int(lf.select(pl.len()).collect().item())
            if total_rows <= sample_rows:
                return pd.read_parquet(p), False, total_rows
            if entity_col:
                clustered = _cluster_downsample_polars_lazy(lf, entity_col, total_rows, sample_rows, seed=seed)
                if clustered is not None:
                    return clustered, True, total_rows
            stride = max(1, total_rows // sample_rows)
            df_pl = lf.gather_every(stride).head(sample_rows).collect()
            return df_pl.to_pandas(), True, total_rows
        except Exception:
            df = pd.read_parquet(p)
            total_rows = len(df)
            if total_rows > sample_rows:
                return _downsample_df(df), True, total_rows
            return df, False, total_rows

    if ext == ".dta":
        try:
            import pyreadstat
            _, meta = pyreadstat.read_dta(p, metadataonly=True)
            total_rows = meta.number_rows or 0
            if total_rows > sample_rows and file_size > max_bytes:
                df, _ = pyreadstat.read_dta(p, row_limit=sample_rows)
                return df, True, total_rows
            df, _ = pyreadstat.read_dta(p)
            if len(df) > sample_rows:
                return _downsample_df(df), True, len(df)
            return df, False, len(df)
        except Exception:
            df = pd.read_stata(p)
            if len(df) > sample_rows:
                return _downsample_df(df), True, len(df)
            return df, False, len(df)

    if ext in [".xlsx", ".xls"]:
        df = pd.read_excel(p)
        total_rows = len(df)
        if total_rows > sample_rows:
            return _downsample_df(df), True, total_rows
        return df, False, total_rows

    if ext in [".feather", ".arrow"]:
        df = pd.read_feather(p)
        total_rows = len(df)
        if total_rows > sample_rows:
            return _downsample_df(df), True, total_rows
        return df, False, total_rows

    sep = "\t" if ext == ".tsv" else ","
    if file_size <= max_bytes:
        try:
            df = pd.read_csv(p, sep=sep)
        except Exception:
            df = pd.read_csv(p, sep=None, engine="python")
        total_rows = len(df)
        if total_rows > sample_rows:
            return _downsample_df(df), True, total_rows
        return df, False, total_rows

    try:
        lf = pl.scan_csv(p, separator=sep, infer_schema_length=2000, ignore_errors=True)
        total_rows = int(lf.select(pl.len()).collect().item())
        if entity_col:
            clustered = _cluster_downsample_polars_lazy(lf, entity_col, total_rows, sample_rows, seed=seed)
            if clustered is not None:
                return clustered, True, total_rows
        stride = max(1, total_rows // sample_rows)
        df_pl = lf.gather_every(stride).head(sample_rows).collect()
        return df_pl.to_pandas(), True, total_rows
    except Exception:
        try:
            sample_probe = pd.read_csv(p, nrows=1000, sep=sep)
        except Exception:
            sample_probe = pd.read_csv(p, nrows=1000, sep=None, engine="python")
        avg_bytes_per_row = max(1, p.stat().st_size / max(1, (file_size // (sample_probe.memory_usage(deep=True).sum() / 1000 + 1))))
        estimated_total_rows = max(len(sample_probe), int(file_size / max(20, avg_bytes_per_row)))
        try:
            df_sample = pd.read_csv(p, nrows=sample_rows, sep=sep)
        except Exception:
            df_sample = pd.read_csv(p, nrows=sample_rows, sep=None, engine="python")
        return df_sample, True, estimated_total_rows


def get_dataset_loader_snippet(file_path: Union[Path, str], var_name: str = "df") -> str:
    """Genera l'istruzione Python deterministica di lettura per la CodeSandbox in base all'estensione."""
    p = Path(file_path)
    ext = p.suffix.lower()
    path_str = p.as_posix()

    if ext in [".parquet", ".pq"]:
        return f"{var_name} = pd.read_parquet(r'{path_str}')"
    if ext == ".dta":
        return f"{var_name} = pd.read_stata(r'{path_str}')"
    if ext in [".xlsx", ".xls"]:
        return f"{var_name} = pd.read_excel(r'{path_str}')"
    if ext in [".feather", ".arrow"]:
        return f"{var_name} = pd.read_feather(r'{path_str}')"
    if ext == ".tsv":
        return f"{var_name} = pd.read_csv(r'{path_str}', sep='\\t')"
    return f"{var_name} = pd.read_csv(r'{path_str}')"
