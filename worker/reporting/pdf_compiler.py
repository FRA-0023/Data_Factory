"""
Compilatore PDF vettoriale headless basato su Chromium/Playwright per Data Factory OS.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

def find_headless_browser() -> Optional[Path]:
    """
    Risoluzione dinamica e resiliente del binario browser headless (Edge / Chrome / Chromium).
    Supporta Windows e Linux con ispezione prioritaria di env var, percorsi noti e PATH di sistema.
    """
    env_override = os.getenv("PDF_BROWSER_PATH")
    if env_override and Path(env_override).exists():
        return Path(env_override)

    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe")),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe")),
        # Linux & Mac candidates
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/google-chrome-stable"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
        Path("/usr/bin/microsoft-edge"),
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
    ]

    for p in candidates:
        if p.exists() and p.is_file():
            return p

    # Fallback su lookup globale nel PATH di sistema
    for bin_name in ["msedge", "chrome", "chromium", "google-chrome"]:
        sys_path = shutil.which(bin_name)
        if sys_path:
            return Path(sys_path)

    return None

def _container_chromium_flags() -> list[str]:
    """
    Flag richiesti da Chromium dentro container Linux non-root privi di user namespace
    o con /dev/shm limitato.
    """
    in_container = (
        os.getenv("DATA_FACTORY_CONTAINER") == "1"
        or os.getenv("CI") == "true"
        or Path("/.dockerenv").exists()
    )
    if not in_container:
        return []
    return ["--no-sandbox", "--disable-dev-shm-usage"]


def _compile_pdf_playwright(html_path: Path, pdf_path: Path) -> bool:
    """Fallback vettoriale tramite Playwright Chromium quando nessun browser di sistema è disponibile."""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=_container_chromium_flags())
            try:
                page = browser.new_page()
                page.goto(html_path.resolve().as_uri(), wait_until="networkidle", timeout=30000)
                page.pdf(
                    path=str(pdf_path.resolve()),
                    format="A4",
                    print_background=True,
                    display_header_footer=False,
                    prefer_css_page_size=True,
                )
            finally:
                browser.close()
        return pdf_path.exists() and pdf_path.stat().st_size > 0
    except Exception as exc:
        print(f"\n[PDF COMPILER PLAYWRIGHT FALLBACK ERROR] {exc}", file=sys.stderr)
        return False


def compile_pdf(html_path: Path, pdf_path: Path) -> bool:
    """
    Compilazione vettoriale headless priva di header browser con doppio percorso resiliente:
    1. Binario nativo Chromium/Edge/Chrome su host o container.
    2. Fallback automatico su Playwright Chromium gestito.
    """
    browser_bin = find_headless_browser()
    if browser_bin:
        cmd = [
            str(browser_bin),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--run-all-compositor-stages-before-draw",
            *_container_chromium_flags(),
            f"--print-to-pdf={pdf_path.resolve().as_posix()}",
            html_path.resolve().as_posix()
        ]
        try:
            if pdf_path.exists():
                pdf_path.unlink()
            result = subprocess.run(cmd, capture_output=True, timeout=35, text=True)
            if result.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 0:
                return True
            if result.returncode != 0:
                print(
                    f"\n[PDF COMPILER WARNING] Browser exited with code {result.returncode}: {result.stderr.strip()}",
                    file=sys.stderr
                )
        except subprocess.TimeoutExpired:
            print("\n[PDF COMPILER TIMEOUT] Compilazione PDF interrotta dopo 35s.", file=sys.stderr)
        except Exception as e:
            print(f"\n[PDF COMPILER EXCEPTION] Fallimento durante l'esecuzione del browser: {e}", file=sys.stderr)

    if _compile_pdf_playwright(html_path, pdf_path):
        return True

    print(
        "\n[PDF COMPILER ERROR] Nessun browser headless di sistema o runtime Playwright disponibile. "
        "Configura PDF_BROWSER_PATH oppure esegui 'playwright install chromium'.",
        file=sys.stderr
    )
    return False
