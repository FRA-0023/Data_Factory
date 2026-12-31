"""
Modulo di Allineamento e Fabbisogno Serie Storiche per Data Factory OS.
Ispeziona l'impronta temporale del dataset interno, determina analiticamente le serie esogene
e l'orizzonte temporale necessario per i modelli econometrici (es. finestre di stima [-125, -6]),
verifica la copertura dei file locali, rileva eventuali gap temporali ed esegue l'acquisizione mirata.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger("data_factory.data_alignment")

from worker.contracts import (
    AlignmentAuditReport,
    ExogenousRequirement,
    TemporalSpan,
)
from worker.reader import load_dataset_memory_safe

ROOT = Path(__file__).resolve().parent.parent

CONTEXT_REQUIREMENTS: Dict[str, List[Dict[str, str]]] = {
    "mining": [
        {
            "ticker": "GC=F",
            "role": "commodity_factor_gold",
            "rationale": "Fattore di controllo primario spot gold (XAU/USD) per neutralizzare la sensibilita alla materia prima nei rendimenti anomali.",
            "target_file": "gold_futures.parquet",
        },
        {
            "ticker": "^GSPTSE",
            "role": "market_factor_canada",
            "rationale": "Indice S&P/TSX Composite per le quotazioni su piazze canadesi (TSX e TSX Venture).",
            "target_file": "tsx_composite.parquet",
        },
        {
            "ticker": "^GSPC",
            "role": "market_factor_us",
            "rationale": "Indice S&P 500 per le quotazioni su piazze statunitensi.",
            "target_file": "sp500.parquet",
        },
        {
            "ticker": "SI=F",
            "role": "commodity_factor_silver",
            "rationale": "Fattore di robustezza COMEX Silver per societa con prevalenza di estrazione argentifera.",
            "target_file": "silver_futures.parquet",
        },
    ],
    "equity_us": [
        {
            "ticker": "^GSPC",
            "role": "market_factor_us",
            "rationale": "Indice S&P 500 come benchmark azionario generale.",
            "target_file": "sp500.parquet",
        },
        {
            "ticker": "^IXIC",
            "role": "market_factor_tech",
            "rationale": "Indice Nasdaq Composite per societa a vocazione tecnologica o crescita.",
            "target_file": "nasdaq_composite.parquet",
        },
        {
            "ticker": "^VIX",
            "role": "volatility_index",
            "rationale": "Indice di volatilita implicita CBOE per catturare shock macroeconomici e risk sentiment.",
            "target_file": "vix_volatility.parquet",
        },
    ],
    "macro_europe": [
        {
            "ticker": "^STOXX50E",
            "role": "market_factor_europe",
            "rationale": "Indice Euro Stoxx 50 come benchmark azionario paneuropeo.",
            "target_file": "stoxx50_europe.parquet",
        },
        {
            "ticker": "EURUSD=X",
            "role": "fx_rate",
            "rationale": "Tasso di cambio EUR/USD per neutralizzare l'esposizione valutaria.",
            "target_file": "eurusd_fx.parquet",
        },
    ],
}


class DataAlignmentEngine:
    """
    Motore analitico per la diagnosi del fabbisogno di serie storiche e la riconciliazione automatica.
    """

    def __init__(self, storage_dir: Optional[Path] = None):
        self.storage_dir = Path(storage_dir or (ROOT / "data")).resolve()

    def extract_temporal_span(self, df: pd.DataFrame, time_col: Optional[str] = None) -> TemporalSpan:
        """Estrae la finestra temporale reale presente nel dataset interno."""
        candidate_cols = [time_col] if time_col else [c for c in df.columns if any(k in c.lower() for k in ["date", "time", "giorno", "data", "anno", "year"])]
        if not candidate_cols:
            raise ValueError("Nessuna colonna temporale identificata nel dataset per l'allineamento.")

        target_col = candidate_cols[0]
        parsed_dates = pd.to_datetime(df[target_col], errors="coerce").dropna().sort_values()

        if parsed_dates.empty:
            raise ValueError(f"La colonna {target_col} non contiene date valide.")

        min_d = parsed_dates.min()
        max_d = parsed_dates.max()
        calendar_days = (max_d - min_d).days + 1
        observed_n = int(parsed_dates.nunique())

        return TemporalSpan(
            start_date=min_d.strftime("%Y-%m-%d"),
            end_date=max_d.strftime("%Y-%m-%d"),
            total_calendar_days=calendar_days,
            observed_periods=observed_n,
        )

    def audit_alignment(
        self,
        dataset_path_or_df: Any,
        context: str = "mining",
        estimation_buffer_days: int = 180,
        post_event_buffer_days: int = 15,
        time_col: Optional[str] = None,
    ) -> AlignmentAuditReport:
        """
        Confronta i dati interni con le serie esogene necessarie, calcolando i requisiti temporali precisi.
        """
        if isinstance(dataset_path_or_df, (str, Path)):
            dataset_path = Path(dataset_path_or_df)
            dataset_name = dataset_path.stem
            df, _, _ = load_dataset_memory_safe(dataset_path)
        else:
            df = dataset_path_or_df
            dataset_name = "in_memory_dataset"

        internal_span = self.extract_temporal_span(df, time_col=time_col)

        # Calcolo dei limiti temporali richiesti dall'architettura econometrica
        req_start_dt = pd.to_datetime(internal_span.start_date) - pd.Timedelta(days=estimation_buffer_days)
        req_end_dt = pd.to_datetime(internal_span.end_date) + pd.Timedelta(days=post_event_buffer_days)

        effective_span = TemporalSpan(
            start_date=req_start_dt.strftime("%Y-%m-%d"),
            end_date=req_end_dt.strftime("%Y-%m-%d"),
            total_calendar_days=(req_end_dt - req_start_dt).days + 1,
            observed_periods=int((req_end_dt - req_start_dt).days * (5 / 7)),
        )

        template_reqs = CONTEXT_REQUIREMENTS.get(context, CONTEXT_REQUIREMENTS["mining"])
        audited_reqs: List[ExogenousRequirement] = []
        all_covered = True

        for item in template_reqs:
            ticker = item["ticker"]
            role = item["role"]
            rationale = item["rationale"]
            target_file = item["target_file"]
            local_file_path = self.storage_dir / target_file

            has_file = local_file_path.exists()
            cov_start = None
            cov_end = None
            is_covered = False
            gap_desc = None

            if has_file:
                try:
                    ext_df, _, _ = load_dataset_memory_safe(local_file_path)
                    date_col = next((c for c in ext_df.columns if "date" in c.lower()), None)
                    if date_col:
                        ext_dates = pd.to_datetime(ext_df[date_col], errors="coerce").dropna().sort_values()
                        if not ext_dates.empty:
                            cov_start_dt = ext_dates.min()
                            cov_end_dt = ext_dates.max()
                            cov_start = cov_start_dt.strftime("%Y-%m-%d")
                            cov_end = cov_end_dt.strftime("%Y-%m-%d")

                            # Verifica copertura completa: la serie locale deve iniziare prima o uguale e finire dopo o uguale
                            starts_early_enough = cov_start_dt <= req_start_dt
                            ends_late_enough = cov_end_dt >= req_end_dt

                            if starts_early_enough and ends_late_enough:
                                is_covered = True
                            else:
                                gaps = []
                                if not starts_early_enough:
                                    gaps.append(f"manca storico anteriore dal {effective_span.start_date} al {cov_start}")
                                if not ends_late_enough:
                                    gaps.append(f"manca storico recente dal {cov_end} al {effective_span.end_date}")
                                gap_desc = "; ".join(gaps)
                except Exception as exc:
                    gap_desc = f"errore lettura file locale: {exc}"
            else:
                gap_desc = f"file assente in {self.storage_dir}"

            if not is_covered:
                all_covered = False

            audited_reqs.append(ExogenousRequirement(
                ticker=ticker,
                role=role,
                rationale=rationale,
                required_start=effective_span.start_date,
                required_end=effective_span.end_date,
                local_path=str(local_file_path) if has_file else None,
                has_local_file=has_file,
                covered_start=cov_start,
                covered_end=cov_end,
                is_fully_covered=is_covered,
                gap_description=gap_desc,
            ))

        summary = (
            f"Dataset {dataset_name} con orizzonte interno {internal_span.start_date} -> {internal_span.end_date}. "
            f"Per rispettare la finestra di stima di {estimation_buffer_days} giorni e la finestra post-evento di {post_event_buffer_days} giorni, "
            f"il fabbisogno esogeno effettivo richiede la copertura dal {effective_span.start_date} al {effective_span.end_date}. "
            f"Stato allineamento: {'pienamente allineato e coperto' if all_covered else 'gap temporali rilevati da riconciliare'}."
        )

        return AlignmentAuditReport(
            dataset_name=dataset_name,
            internal_span=internal_span,
            estimation_buffer_days=estimation_buffer_days,
            post_event_buffer_days=post_event_buffer_days,
            effective_required_span=effective_span,
            requirements=audited_reqs,
            fully_aligned=all_covered,
            summary_text=summary,
        )

    def reconcile_and_acquire(
        self,
        report: AlignmentAuditReport,
        auto_fetch: bool = True,
    ) -> AlignmentAuditReport:
        """
        Se auto_fetch e True, scarica in modo mirato e chirurgico le serie mancanti o parziali.
        Riesegue l'audit restituendo il report aggiornato.
        """
        if not auto_fetch or report.fully_aligned:
            return report

        from worker.data_acquisition import WebDataAcquisition
        ticker_to_file = {
            item["ticker"]: item["target_file"]
            for items in CONTEXT_REQUIREMENTS.values()
            for item in items
        }
        acq = WebDataAcquisition(headless=True)
        try:
            for req in report.requirements:
                if not req.is_fully_covered:
                    target_filename = ticker_to_file.get(req.ticker) or (req.role.replace(" ", "_").lower() + ".parquet")
                    target_path = self.storage_dir / target_filename

                    try:
                        # Recupero dell'intervallo temporale mancante tramite acquisizione esterna per colmare il gap nei regressori esogeni
                        df = acq.fetch_yahoo_historical(
                            ticker=req.ticker,
                            start_date=req.required_start,
                            end_date=req.required_end,
                        )
                        acq.save_acquired_data(df, target_path, source_label=f"auto_aligned:{req.ticker}")
                    except Exception as exc:
                        logger.warning("Acquisizione serie esogena %s fallita: %s", req.ticker, exc)
        finally:
            acq.close()

        # Rivalidazione dello stato di allineamento temporale per certificare la copertura completa prima della stima
        rechecked_reqs: List[ExogenousRequirement] = []
        all_covered = True

        for req in report.requirements:
            target_filename = ticker_to_file.get(req.ticker) or (req.role.replace(" ", "_").lower() + ".parquet")

            local_file_path = self.storage_dir / target_filename
            has_file = local_file_path.exists()
            is_covered = False
            cov_start, cov_end, gap_desc = None, None, None

            if has_file:
                try:
                    ext_df, _, _ = load_dataset_memory_safe(local_file_path)
                    date_col = next((c for c in ext_df.columns if "date" in c.lower()), None)
                    if date_col:
                        ext_dates = pd.to_datetime(ext_df[date_col], errors="coerce").dropna().sort_values()
                        cov_start_dt = ext_dates.min()
                        cov_end_dt = ext_dates.max()
                        cov_start = cov_start_dt.strftime("%Y-%m-%d")
                        cov_end = cov_end_dt.strftime("%Y-%m-%d")

                        req_s = pd.to_datetime(req.required_start)
                        req_e = pd.to_datetime(req.required_end)
                        if cov_start_dt <= req_s and cov_end_dt >= req_e:
                            is_covered = True
                        else:
                            gap_desc = f"copertura {cov_start} -> {cov_end} parziale rispetto a {req.required_start} -> {req.required_end}"
                except Exception as exc:
                    gap_desc = str(exc)

            if not is_covered:
                all_covered = False

            rechecked_reqs.append(ExogenousRequirement(
                ticker=req.ticker,
                role=req.role,
                rationale=req.rationale,
                required_start=req.required_start,
                required_end=req.required_end,
                local_path=str(local_file_path) if has_file else None,
                has_local_file=has_file,
                covered_start=cov_start,
                covered_end=cov_end,
                is_fully_covered=is_covered,
                gap_description=gap_desc,
            ))

        report.requirements = rechecked_reqs
        report.fully_aligned = all_covered
        report.summary_text = (
            f"Riconciliazione completata per {report.dataset_name}. "
            f"Fabbisogno dal {report.effective_required_span.start_date} al {report.effective_required_span.end_date}. "
            f"Stato finale: {'completamente allineato' if all_covered else 'parziale'}."
        )
        return report
