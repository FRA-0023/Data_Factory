# Data Factory OS: Deterministic Econometrics & Calibrated AI Synthesis

[![Language](https://img.shields.io/badge/Language-Python%203.11+-3776AB?style=flat&logo=python)](https://www.python.org/)
[![Architecture](https://img.shields.io/badge/Architecture-Decoupled%20Econometrics%20%7C%20FastAPI-blue)](#)
[![Formats](https://img.shields.io/badge/Formats-Parquet%20%7C%20Stata%20%7C%20Excel%20%7C%20Feather%20%7C%20CSV-teal)](#)
[![Contracts](https://img.shields.io/badge/Contracts-Pydantic%20v2-e92063?logo=pydantic)](#)
[![Audience](https://img.shields.io/badge/Audience-Academic%20%7C%20Executive%20%7C%20Technical%20%7C%20Custom-purple)](#)
[![i18n](https://img.shields.io/badge/i18n-Italian%20%7C%20English%20(Native)-indigo)](#)
[![Container](https://img.shields.io/badge/Docker-1%3A1%20Non--Root%20%7C%20Chromium-2496ED?logo=docker)](#)
[![Tests](https://img.shields.io/badge/Tests-235%2F235%20Passing%20(100%25)-success)](#)
[![License: Proprietary](https://img.shields.io/badge/License-Proprietary%20%7C%20All%20Rights%20Reserved-red.svg)](LICENSE)

> Complete mathematical isolation between deterministic Python econometric compute and downstream probabilistic LLM synthesis via typed Pydantic v2 contracts. Multi-format tabular ingestion, sample selection drift monitoring, causal inference estimators, and automated multi-profile audience calibration.

---

## 1. System Overview

Large Language Models generate arithmetic inconsistencies and erratic parameter estimates when tasked with numerical analysis or statistical inference.

Data Factory OS addresses this limitation through strict architectural decoupling:
1. **Deterministic Core:** 100% of mathematical, statistical, econometric, and machine learning computations execute in native Python (`Polars`, `SciPy`, `Statsmodels`, `Scikit-Learn`, `PyArrow`, `PyReadStat`).
2. **Contractual Decoupling:** Compute results populate immutable Pydantic v2 schemas (`EconometricDossier`, `ODCSContract`, `DeliverableSpec`).
3. **Calibrated Downstream Synthesis:** The LLM operates purely as a strategic reasoning agent, translating structured econometric facts into executive decision memoranda, academic research notes, or technical audits in Italian or English.

---

## 2. System Architecture

```
                          DATA FACTORY OS PIPELINE
                                     │
                   Trigger (Desktop Dropzone / API / CLI)
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Universal Reader     │  Zero-RAM metadata inspection
                         │ (Memory-Safe Guard)  │  Agnostic I/O: Parquet, DTA, XLSX, Feather, CSV
                         └──────────┬───────────┘  Equidistant downsampling ceiling
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Deterministic Cleaner│  ODCS 4-gate verification
                         │ & Selection Monitor  │  Selection Drift Gate (Δμ <= 15%)
                         └──────────┬───────────┘  Cryptographic SHA-256 sample digest
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Econometric Engine & │  Distributional metrics (Gini, HHI, VIF, Tukey)
                         │ Time Series / ML     │  Causal inference (OLS HC3/CR1, DiD 2x2, RDD)
                         └──────────┬───────────┘  Time series (ARMA, ADF/KPSS, Engle-Granger, ARDL Bounds)
                                     │             Deterministic ML (K-Means, HistGB, Supervised Trees)
                             EconometricDossier (Pydantic v2 Contract)
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Audience Router &    │  Calibration matrix (Academic, Executive, Technical)
                         │ Epistemic Scoper     │  Epistemic gates (blocks causal overclaims)
                         └──────────┬───────────┘  Language localization (IT/EN catalogs)
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Strategic Economist  │  Frame control, trade-off mapping
                         │ (Downstream LLM)     │  Provenance bindings: {{dossier.<path>}}
                         └──────────┬───────────┘  Externalized prompt templates
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Executive Reporter   │  Vector PDF engine via Headless Chromium
                         │ & Table Transposer   │  Author typography (EB Garamond, Inter)
                         └──────────────────────┘  Zero RAM usage at rest (ephemeral runtime)
```

The runtime operates with zero memory footprint at rest (0 MB RAM), terminating immediately after PDF generation.

---

## 3. Core Engine Capabilities

### 3.1 Multi-Format Tabular Ingestion (`worker/reader.py`)
- **Format Agnostic:** Natively ingests `.parquet`, `.pq`, `.dta` (Stata), `.xlsx`, `.xls` (Excel), `.feather`, `.arrow`, `.csv`, and `.tsv`.
- **Zero-RAM Header Introspection:** `inspect_schema_fast()` reads metadata headers (PyArrow schemas, Stata binary headers via PyReadStat) in milliseconds without loading data arrays.
- **Deterministic Memory Ceiling:** `load_dataset_memory_safe()` samples large datasets exceeding 100 MB to 100,000 rows via equidistant indexing (or cluster-preserving entity sampling via `cluster_downsample_pandas()` when `entity_col` is declared for panel integrity), maintaining representative coverage under 450 MB RAM.

### 3.2 Neurosymbolic Cleaning & Selection Drift Invariant (`worker/cleaner.py`)
- **ODCS Contract Enforcement:** Validates schema integrity, data types, primary key uniqueness, and feasibility boundaries across four sequential gates.
- **Selection Drift Monitoring:** Tracks percentage shift in target mean before and after cleaning:
  $$\Delta \mu = \frac{|\mu_{\text{post}} - \mu_{\text{pre}}|}{\mu_{\text{pre}}} \times 100$$
  If $\Delta \mu > 15\%$, execution halts via `SelectionDriftError`, preventing parameter distortion from sample truncation.
- **Cryptographic Provenance:** Generates an immutable SHA-256 hash over the cleaned data matrix, recorded alongside sample attrition counts in `table1_sample_attrition.csv`.

### 3.2b Data Quality & Relational Schema Manifest (`worker/data_quality.py`, `worker/contracts/data_quality.py`)
- **Explicit Ground-Truth Schema Documentation:** Inspects SQLite databases (`PRAGMA table_info`, `PRAGMA foreign_key_list`), multi-file tabular directories (CSV, Parquet, Excel), or in-memory DataFrame maps to write out an exact, verified schema manifest in Markdown (`--doc`), JSON (`--out`), and Mermaid `erDiagram` (`--mermaid`), eliminating downstream schema hallucinations across joins, SQL queries, and econometric models.
- **Relational Integrity & Quality Checks:** Measures null rates, row and primary-key duplicates, constant columns, temporal gaps, schema drift against expected contracts, foreign-key orphan counts, and true join cardinality (`1:1`, `1:N`, `N:1`, `M:N` with explicit `join_explosion_risk` flagging).

### 3.3 Advanced Econometrics & Causal Inference (`worker/econometric_engine.py`, `worker/econometric_advanced.py`)
- **Distributional Metrics:** Vectorized Gini inequality index ($O(n \log n)$), Herfindahl-Hirschman market concentration ($HHI \in [0, 10,000]$), Tukey interquartile extreme fences.
- **Diagnostics:** Correlation matrix inversion for Variance Inflation Factors ($\text{VIF} > 5.0$), full pre-estimation OLS diagnostic battery (`OLSDiagnosticSuite`: Ramsey RESET linearity, Breusch-Pagan and White/Wooldridge homoskedasticity, Jarque-Bera and Shapiro-Wilk residual normality, Durbin-Watson autocorrelation, Cook's Distance and leverage), Mann-Whitney U test, and Cliff's delta non-parametric effect sizes.
- **Robust Regression & Remedies:** OLS with MacKinnon-White HC3 leverage correction, Cameron-Miller cluster-robust standard errors (CR1), automatic **Huber M-estimator (RLM via IRLS)** comparison when influential observations or heavy tails are detected, explicit rank-deficiency / condition-number warnings, and propagation of diagnostic gates into `dossier.identification_diagnostics`.
- **Causal Estimators:** Staggered Callaway-Sant'Anna cohort-time Difference-in-Differences ($ATT(g, t)$ against never-treated controls with unit-level influence-function standard errors, dynamic event-study aggregation, and pre-trend testing), local linear Regression Discontinuity Design (RDD) with triangular kernel and Imbens-Kalyanaraman bandwidth, and Simpson's Paradox slope concordance tests.

### 3.4 Time Series Econometrics & Cointegration (`worker/econometric_timeseries.py`)
- **Integration & Stationarity Profiling:** Joint Augmented Dickey-Fuller (`c`, `ct`, `n`) and KPSS (`c`, `ct`) unit root diagnostics across levels, first differences, and second differences (`I(0)`, `I(1)`, `I(2)`) with gap verification.
- **Univariate ARMA/ARIMA & Walk-Forward Evaluation:** Box-Jenkins grid search over `(p, d, q)` via AIC/BIC/HQIC, AR/MA root checks, burn-in-adjusted Ljung-Box (`model_df = p + q`), ARCH-LM, and Jarque-Bera residual tests, plus expanding-window OOS forecasting benchmarked against Random Walk via Theil's $U_2$.
- **Multivariate Cointegration, ECM & ARDL Bounds Testing:** Granger-Newbold spurious regression screening ($R^2 > DW$), reduced-form innovation correlation checks for predeterminedness (`check_predeterminedness`), Engle-Granger two-step residual cointegration with Ericsson-MacKinnon finite-sample ECM critical values and normal benchmark adjustment tests ($H_0: \lambda = -0.10$), full three-step Pesaran-Shin-Smith (2001) ARDL/UECM Bounds Tests (Cases 1 to 5, joint $F$-test, Case 3 $t$-test, and Delta-method Wald test with `I(2)` and $0/0$ multiplier validity gating), transitory vs. permanent `+1 SD` IRF simulation (`compute_ardl_irf_comparison` with $2 \times 2$ comparison exhibits), Breusch-Godfrey/Breusch-Pagan/Jarque-Bera/CUSUM stability checks, and Johansen trace and max-eigenvalue VAR rank tests.

### 3.5 Structural Sensitivity Engine (`worker/sensitivity.py`)
- **Oster (2019) Delta Parameter ($\delta$):** Quantifies selection on unobservables relative to observables required to nullify treatment effects ($|\delta| \ge 1.0$ indicates robustness).
- **Specification Curve Analysis:** Combinatorial estimation over valid subsets of non-colliding controls.

### 3.6 Deterministic Machine Learning & Segmentation (`worker/ml_engine.py`)
- **Unsupervised Clustering:** Automated K-Means with optimal cluster count selection via Silhouette analysis ($k \in [2, 6]$) on RobustScaler features.
- **Supervised Classification:** HistGradientBoosting with stratified 5-fold cross-validation, Out-Of-Fold (OOF) ROC-AUC, Brier score calibration, and Permutation Importance.
- **Target-Guided Supervised Tree Clustering:** Shallow decision trees partitioning feature space into interpretable segments with lift ratios and explained variance.

### 3.7 Audience & Objective Calibration Layer (`worker/contracts/reporting.py`, `worker/quality_gate.py`)
- **Four Client Profiles (Including Custom Domains):** Dedicated formatting, masthead styling, metrics, and vocabulary standards for Academic, Executive, Technical-Operative, and user-defined Custom vertical domains (`AudienceProfile.CUSTOM`).
- **Epistemic Scoping & Anti-Ghost Gate (`worker/provenance.py`, `worker/quality_gate.py`):** Strictly restricts conclusions to declared analytical objectives (`DESCRIPTIVE`, `DIAGNOSTIC_ASSOCIATIVE`, `CAUSAL_INFERENCE`, `PREDICTIVE_SEGMENTATION`), blocks causal overclaims while respecting explicit negations, resolves `{{dossier.<path>}}` provenance pointers (including adaptive `|pval` formatting), and enforces numeric and p-value inequality grounding across `DeliverableSpec`, compiled PDFs (`verify_pdf_output`), and `.Rmd` manuscripts (`verify_rmd_provenance`).

### 3.8 Acquisition, Temporal Alignment & SHA-256 Dossier Caching (`worker/data_acquisition.py`, `worker/data_alignment.py`, `worker/cache.py`)
- **External Connectors:** Headless Playwright table scraping and Yahoo Finance historical series ingestion with SHA-256 verification.
- **Temporal Reconciliation:** Audits and fills missing exogenous market or macroeconomic spans prior to econometric modeling.
- **Deterministic Caching:** `build_dossier_cache_key()` hashes source bytes and compute parameters (`--use-cache`) to reuse verified `EconometricDossier` payloads across audience or language re-renders without recomputing estimations.

### 3.9 Native Web Dashboard & Multi-Provider LLM Switcher (`worker/ui.py`, `worker/api.py`)
- **Zero-CDN Browser Workspace:** Lightweight HTML/JS interface served directly by FastAPI on `GET /` for drag-and-drop dataset uploads, job monitoring, and PDF/audit downloads.
- **Provider-Agnostic AI Switching:** Runtime selection across Google Gemini, OpenAI, DeepSeek, Mistral AI, Ollama local endpoints, or custom OpenAI-compatible servers with session-only API key handling.

---

## 4. Computational Limits & Invariants

| Dataset Scale | Memory Profile | Processing Mode | Execution Guarantees |
| :--- | :--- | :--- | :--- |
| **$< 100 \text{ MB}$ ($< 100\text{k}$ rows)** | $< 250 \text{ MB}$ RAM | Eager in-memory Polars / Pandas | Exact asymptotic estimation across all econometric batteries. |
| **$100 \text{ MB} - 2 \text{ GB}$ ($100\text{k} - 5\text{M}$ rows)** | $< 450 \text{ MB}$ RAM | Deterministic Equidistant Sampling | Downsampled to 100,000 observations; temporal and cross-sectional representations preserved. |
| **$> 2 \text{ GB}$ ($> 5\text{M}$ rows / Multi-file archives)** | Out-of-Core Disk Spilling | Streaming Polars LazyFrame / Parquet Partitioning | High-throughput aggregation; requires columnar partitioning prior to econometric estimation. |

---

## 5. Quickstart & CLI Reference

### 5.1 Environment Setup & Dropzone Processing
Works on Linux, macOS, and Windows (Python 3.11+):
```bash
# Copy environment template and configure provider credentials
cp .env.template .env
pip install -r requirements.txt

# Drop any tabular file into ./inbox (or set DATA_FACTORY_INBOX) and execute
python worker/process_inbox.py
```
On Windows PowerShell, copy the template with `Copy-Item .env.template .env`.
The script profiles the schema, runs the econometric engine, compiles the vector PDF report into `results/`, archives the original dataset, and terminates with zero memory at rest.

### 5.2 Deterministic Harness CLI (`worker/factory_cli.py`)
```bash
# 1. Inspect schema and calculate exact null rates without loading data into RAM
python worker/factory_cli.py inspect data/sample_sales.csv --out results/schema.json

# 1b. Audit relational database or multi-table folder and write explicit Markdown schema manifest + ER diagram
python worker/factory_cli.py schema-audit data/warehouse.db \
  --doc results/schema_manifest.md \
  --mermaid results/er_diagram.md \
  --out results/schema_audit.json

# 2. Clean dataset against ODCS contract and export sample attrition table
python worker/factory_cli.py clean data/sample_sales.csv \
  --contract domain_contracts/default_economic_contract.json \
  --out results/clean.parquet \
  --attrition results/table1_attrition.csv

# 3. Compute econometric dossier with deterministic ML modules and SHA-256 cache
python worker/factory_cli.py compute results/clean.parquet \
  --lang en \
  --module ml \
  --ml-cluster \
  --use-cache \
  --out results/dossier.json

# 3b. Run univariate ARMA and multivariate cointegration / ARDL bounds testing
python worker/factory_cli.py timeseries results/clean_macro.parquet \
  --date timestamp \
  --target y \
  --regressors x1,x2 \
  --mode both \
  --ic bic \
  --bounds-case 3 \
  --out results/ts_dossier.json

# 4. Run Oster sensitivity and specification curve
python worker/factory_cli.py sensitivity results/clean.parquet \
  --dependent churn_risk \
  --treatment discount_rate \
  --controls revenue \
  --dossier results/dossier.json \
  --out results/sensitivity.json

# 5. Verify deliverable compliance against audience and objective gates
python worker/factory_cli.py verify results/spec.json \
  --dossier results/dossier.json \
  --audience academic \
  --objective descriptive

# 6. Render vector PDF report
python worker/factory_cli.py render results/clean.parquet \
  --spec results/spec.json \
  --dossier results/dossier.json \
  --audience executive \
  --out-dir results
```

### 5.3 Headless REST API (`worker/api.py`)
```bash
# Start FastAPI service
uvicorn worker.api:app --host 127.0.0.1 --port 8000

# Health check
curl http://127.0.0.1:8000/health

# Synchronous execution (author defaults to DATA_FACTORY_AUTHOR in .env if omitted)
curl -X POST http://127.0.0.1:8000/api/v1/analyze-sync \
  -H "Content-Type: application/json" \
  -d '{"csv_path": "data/sample_sales.csv", "objective": "Identify discount leakage and margin churn drivers", "author": "Your Name", "lang": "en"}'
```

### 5.4 Docker Containerized Deployment
```bash
# Build and run containerized service
docker compose up -d

# Verify container health
docker compose ps
curl http://localhost:8000/health
```

---

## 6. Selected Deliverable Showcase

Below is an example of a two-page vector PDF executive memorandum compiled automatically by Data Factory OS on `data/sample_sales.csv`, combining deterministic distributional KPIs with coordinated vector SVG exhibits.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/sample_executive_memo_p1.png" alt="Executive Memorandum Page 1 — Portfolio Diagnostics and KPIs" width="100%" />
      <br /><sub><b>Page 1:</b> Calibrated Masthead, Dynamic KPIs, and Empirical Diagnosis</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/sample_executive_memo_p2.png" alt="Executive Memorandum Page 2 — Vector SVG Exhibits and Sign-Off" width="100%" />
      <br /><sub><b>Page 2:</b> Coordinated Vector SVG Exhibits and Strategic Implications</sub>
    </td>
  </tr>
</table>

---

## 7. Technical Documentation Index

Detailed specifications and mathematical proofs are maintained in dedicated reference documents:
- [System Architecture & Invariants (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [Econometric Specifications & Mathematical Reference (`docs/ECONOMETRIC_SPECIFICATIONS.md`)](docs/ECONOMETRIC_SPECIFICATIONS.md)
- [Audience Calibration & Objective Scoping (`docs/AUDIENCE_AND_OBJECTIVES.md`)](docs/AUDIENCE_AND_OBJECTIVES.md)
- [Guida Calcoli Econometrici in Italiano (`docs/it/CALCOLI_ECONOMETRICI_E_BACKEND_GUIDE.md`)](docs/it/CALCOLI_ECONOMETRICI_E_BACKEND_GUIDE.md)

---

## 8. Release Scope & Disclaimer

This repository is published **as-is** for technical review, engineering inspection, and portfolio evaluation, with **no warranty** and **no SLA or ongoing support commitment**. All econometric outputs should be validated on the target dataset before operational use.

## 9. License & Intellectual Property

Copyright © 2026 Francesco Colombini. All rights reserved.  
Source code and architectural specifications are released under a **Proprietary Source-Available License** solely for technical portfolio inspection and engineering review. Any commercial usage, redistribution, mirroring, or extraction is strictly prohibited. Detailed terms are defined in [LICENSE](LICENSE).

**Author:** Francesco Colombini  
[GitHub Profile](https://github.com/FRA-0023) · [LinkedIn](https://www.linkedin.com/in/francescocolombini/)
