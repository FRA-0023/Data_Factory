"""
Modulo di Acquisizione Dati Web e Connettori Finanziari per Data Factory OS.
Esegue l'estrazione deterministica e resiliente di dati tabellari tramite Playwright headless
e connettori finanziari per serie storiche (Yahoo Finance), serializzando i risultati
in formati binari ad alte prestazioni (Parquet/CSV) con impronta crittografica SHA-256.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worker.security import get_allowed_dataset_roots, validate_outbound_url

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


def _compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class WebDataAcquisition:
    """
    Motore di estrazione web basato su Playwright per pagine dinamiche e dataset aperti.
    Opera in modalita headless con gestione di timeout espliciti ed estrazione tabellare automatica.
    """

    def __init__(self, headless: bool = True, timeout_ms: int = 30000):
        self.headless = headless
        self.timeout_ms = timeout_ms
        self.browser_path = os.environ.get("PDF_BROWSER_PATH")
        self._http_client: Any = None

    def _get_http_client(self) -> Any:
        import httpx

        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.Client(
                headers={"User-Agent": DEFAULT_USER_AGENT},
                timeout=15.0,
                follow_redirects=True,
            )
        return self._http_client

    def close(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            self._http_client.close()
            self._http_client = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def scrape_tables(
        self,
        url: str,
        selector: Optional[str] = None,
        table_index: int = 0,
        wait_selector: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Naviga verso l'URL specificato, attende il completamento del traffico di rete e
        estrae le tabelle HTML presenti nel documento o nel selettore indicato.
        """
        from urllib.parse import unquote, urlparse
        from urllib.request import url2pathname

        parsed_u = urlparse((url or "").strip())
        if parsed_u.scheme.lower() == "file":
            local_path = Path(url2pathname(unquote(parsed_u.path))).resolve()
            allowed_roots = get_allowed_dataset_roots(ROOT)
            if local_path.suffix.lower() not in {".html", ".htm"} or not any(
                local_path.is_relative_to(base) for base in allowed_roots
            ):
                raise ValueError("SSRF protection: local file scraping restricted to allowed HTML paths")
        else:
            ok, reason = validate_outbound_url(url, allow_private=False)
            if not ok:
                raise ValueError(reason or "URL esterno non consentito dalla policy SSRF.")

        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            launch_kwargs: Dict[str, Any] = {"headless": self.headless}
            if self.browser_path and Path(self.browser_path).exists():
                launch_kwargs["executable_path"] = self.browser_path

            if os.getenv("DATA_FACTORY_CONTAINER") == "1" or os.getenv("CI") == "true" or Path("/.dockerenv").exists():
                launch_kwargs["args"] = ["--no-sandbox", "--disable-dev-shm-usage"]

            browser = p.chromium.launch(**launch_kwargs)
            context = browser.new_context(
                user_agent=DEFAULT_USER_AGENT,
                viewport={"width": 1920, "height": 1080},
                accept_downloads=True,
            )
            page = context.new_page()

            try:
                page.goto(url, wait_until="networkidle", timeout=self.timeout_ms)
                if wait_selector:
                    page.wait_for_selector(wait_selector, timeout=self.timeout_ms)

                if selector:
                    target_el = page.query_selector(selector)
                    if target_el is None:
                        raise ValueError(f"Selettore '{selector}' non trovato alla pagina {url}")
                    html_content = target_el.evaluate("el => el.outerHTML")
                else:
                    html_content = page.content()
            finally:
                browser.close()

        # Estrazione tabelle tramite parser HTML
        tables = pd.read_html(io.StringIO(html_content))
        if not tables:
            raise ValueError(f"Nessuna tabella HTML rilevata all'indirizzo {url}")

        if table_index >= len(tables):
            table_index = 0

        df = tables[table_index]

        # Appiattimento di MultiIndex sulle colonne per normalizzare tabelle HTML a intestazioni annidate in una convenzione piatta snake_case
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ["_".join(str(c) for c in col if str(c).strip() and not str(c).startswith("Unnamed")) for col in df.columns]

        # Normalizzazione dei nomi colonna in snake_case privi di spazi o caratteri di formattazione HTML
        df.columns = [re.sub(r"\s+", "_", str(c).strip().lower()) for c in df.columns]
        return df

    def fetch_yahoo_historical(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """
        Scarica le quotazioni storiche di mercato da Yahoo Finance per il ticker specificato.
        Restituisce un DataFrame standardizzato con colonne temporali, monetarie e di volume.
        """
        import time
        from urllib.parse import quote

        clean_ticker = ticker.strip().upper()
        encoded_ticker = quote(clean_ticker, safe="")
        encoded_interval = quote(interval.strip(), safe="")

        now = int(time.time())
        period2 = int(pd.to_datetime(end_date).timestamp()) if end_date else now
        # Default start al 2020-01-01 per garantire la copertura completa di tutte le finestre di stima
        period1 = int(pd.to_datetime(start_date).timestamp()) if start_date else int(pd.to_datetime("2020-01-01").timestamp())

        chart_url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded_ticker}"
            f"?period1={period1}&period2={period2}&interval={encoded_interval}"
        )

        df: Optional[pd.DataFrame] = None
        client = self._get_http_client()
        try:
            resp = client.get(chart_url)
            resp.raise_for_status()
            data = resp.json()
            result = data["chart"]["result"][0]
            timestamps = result.get("timestamp", [])
            indicators = result.get("indicators", {})
            quote_data = indicators.get("quote", [{}])[0]
            adjclose_data = indicators.get("adjclose", [{}])[0].get("adjclose") if "adjclose" in indicators else quote_data.get("close")

            df = pd.DataFrame({
                "date": pd.to_datetime(timestamps, unit="s"),
                "open": quote_data.get("open", []),
                "high": quote_data.get("high", []),
                "low": quote_data.get("low", []),
                "close": quote_data.get("close", []),
                "adj_close": adjclose_data if adjclose_data is not None else quote_data.get("close", []),
                "volume": quote_data.get("volume", []),
            }).dropna(subset=["close"])
        except Exception:
            # Primo fallback: download diretto del CSV v7 qualora l'endpoint JSON v8 introduca rate-limiting o blocchi
            download_url = (
                f"https://query1.finance.yahoo.com/v7/finance/download/{encoded_ticker}"
                f"?period1={period1}&period2={period2}&interval={encoded_interval}&events=history&includeAdjustedClose=true"
            )
            try:
                resp_dl = client.get(download_url)
                resp_dl.raise_for_status()
                df = pd.read_csv(io.BytesIO(resp_dl.content))
            except Exception:
                # Secondo fallback: navigazione browser Playwright con rendering JavaScript per superare protezioni perimetrali
                hist_url = f"https://finance.yahoo.com/quote/{encoded_ticker}/history"
                df = self.scrape_tables(hist_url, wait_selector="table")

        # Pulizia e mappatura canonica delle colonne di mercato
        clean_cols = []
        for c in df.columns:
            low = c.strip().lower()
            if low.startswith("date"):
                clean_cols.append("date")
            elif low.startswith("open"):
                clean_cols.append("open")
            elif low.startswith("high"):
                clean_cols.append("high")
            elif low.startswith("low"):
                clean_cols.append("low")
            elif "adj" in low and "close" in low:
                clean_cols.append("adj_close")
            elif low.startswith("close"):
                clean_cols.append("close")
            elif low.startswith("vol"):
                clean_cols.append("volume")
            else:
                clean_cols.append(low.replace(" ", "_"))
        df.columns = clean_cols
        # Eliminazione delle colonne duplicate originate da multi-tabelle HTML con intestazioni coincidenti
        df = df.loc[:, ~df.columns.duplicated()].copy()

        for num_col in ["open", "high", "low", "close", "adj_close", "volume"]:
            if num_col in df.columns:
                col_series = df[num_col]
                if isinstance(col_series, pd.DataFrame):
                    col_series = col_series.iloc[:, 0]
                if col_series.dtype == object:
                    col_series = col_series.astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False).str.strip()
                df[num_col] = pd.to_numeric(col_series, errors="coerce")

        if "date" in df.columns:
            date_col = df["date"]
            if isinstance(date_col, pd.DataFrame):
                date_col = date_col.iloc[:, 0]
            df["date"] = pd.to_datetime(date_col, errors="coerce")
            df = df.dropna(subset=["date"]).sort_values("date")

        return df

    def save_acquired_data(
        self,
        df: pd.DataFrame,
        output_path: Path,
        source_label: str = "web_acquisition",
    ) -> Dict[str, Any]:
        """Salva il dataset acquisito in Parquet o CSV e calcola l'impronta crittografica SHA-256."""
        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

        if out_p.suffix.lower() in [".parquet", ".pq"]:
            df.to_parquet(out_p, index=False)
        else:
            df.to_csv(out_p, index=False)

        sha256 = _compute_sha256(out_p)

        return {
            "status": "ok",
            "source": source_label,
            "file_path": str(out_p),
            "rows": len(df),
            "cols": len(df.columns),
            "columns": list(df.columns),
            "sha256": sha256,
        }
