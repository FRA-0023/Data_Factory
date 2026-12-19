# Data Factory OS — System Architecture & Design Invariants

This document formalizes the technical architecture, execution model, and mathematical invariants of Data Factory OS.

---

## 1. Architectural Philosophy

Data Factory OS resolves the core vulnerability of generative AI in quantitative analytics: **numerical hallucination and erratic statistical inference**.

Large Language Models (LLMs) operate as probabilistic token predictors; they lack arithmetic grounding and cannot compute robust variance-covariance matrices, invert multi-collinear systems, or conduct valid asymptotic hypothesis tests.

Data Factory OS enforces an immutable architectural boundary:
1. **Deterministic Core:** 100% of mathematical, statistical, econometric, and machine learning computations execute in native, deterministic Python libraries (`Polars`, `SciPy`, `Statsmodels`, `Scikit-Learn`, `PyArrow`, `PyReadStat`).
2. **Contractual Decoupling:** Compute outputs are strictly validated into typed Pydantic v2 schemas (`EconometricDossier`, `ODCSContract`, `DeliverableSpec`).
3. **Strategic Synthesis:** The LLM acts exclusively as a downstream qualitative reasoning engine, translating structured econometric facts into executive decision memoranda, academic papers, or technical engineering reviews without computing a single number.

```
                          DATA FACTORY OS PIPELINE
                                     │
                   Trigger (Desktop Dropzone / API / CLI)
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Data Acquisition &   │  External API/source ingestion & temporal alignment
                         │ Universal Reader     │  Zero-RAM metadata inspection (.parquet, .dta, .xlsx, .csv)
                         └──────────┬───────────┘  Equidistant or entity-clustered panel downsampling
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Deterministic Cleaner│  ODCS 4-gate verification
                         │ & Selection Monitor  │  Selection Drift Gate (Δμ <= 15%)
                         └──────────┬───────────┘  Cryptographic SHA-256 sample & dossier cache digest
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Econometric Engine & │  Distributional metrics (Gini, HHI, VIF, Tukey)
                         │ Time Series / ML     │  Causal inference (OLS rank-checked HC3/CR1, Staggered DiD, RDD)
                         └──────────┬───────────┘  Time series (ARMA, ADF/KPSS, Engle-Granger, ARDL Bounds)
                                     │             Deterministic ML (RobustScaler K-Means, HistGB, Trees)
                             EconometricDossier (Pydantic v2 Contract)
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Audience Router &    │  Calibration matrix (Academic, Executive, Technical)
                         │ Objective Scoper     │  Negation-aware epistemic gates & technical backticks
                         └──────────┬───────────┘  Language localization (IT/EN catalogs)
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Strategic Economist  │  Intrigue hooks, structured trade-offs
                         │ (Downstream LLM)     │  Strict provenance bindings: {{dossier.<path>}}
                         └──────────┬───────────┘  Externalized prompt templates
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │ Executive Reporter   │  Vector PDF engine via OS Chromium or Playwright fallback
                         │ & Table Transposer   │  Author typography (EB Garamond, Inter)
                         └──────────────────────┘  Zero RAM usage at rest (ephemeral runtime)
```

---

## 2. Decoupled Ingestion & Memory Architecture

### 2.1 Multi-Format Agnostic Ingestion (`worker/reader.py`)
The universal reader supports columnar, legacy relational, and spreadsheet formats:
- Apache Parquet (`.parquet`, `.pq`) and Arrow/Feather (`.feather`, `.arrow`).
- Stata binary tables (`.dta`) via `pyreadstat`.
- Microsoft Excel (`.xlsx`, `.xls`) via `calamine` or `openpyxl`.
- Delimited text files (`.csv`, `.tsv`).

### 2.2 Zero-RAM Schema Introspection (`inspect_schema_fast`)
Metadata extraction occurs directly from file headers (PyArrow schema blocks or Stata binary headers) without materializing tabular arrays into host RAM.

### 2.3 Memory-Safe Downsampling Ceiling (`load_dataset_memory_safe`)
For single-node in-memory processing:
- Files under 100 MB load fully into memory.
- Files exceeding 100 MB or 100,000 rows undergo deterministic downsampling:
  - **Equidistant Cross-Sectional Sampling (`entity_col=None`):**
    $$i_k = \left\lfloor k \cdot \frac{N - 1}{n_{\text{sample}} - 1} \right\rfloor, \quad k \in [0, n_{\text{sample}} - 1]$$
    Preserves temporal trends and cross-sectional representation without head-truncation bias.
  - **Clustered Panel Downsampling (`entity_col` specified, `cluster_downsample_pandas`):**
    Samples complete entity histories deterministically (seeded shuffle over unique entity IDs up to the row cap) to prevent fractured panel trajectories when evaluating DiD, panel OLS, or event studies.

---

## 3. Neurosymbolic Cleaning & Selection Drift Invariant

The data cleaning pipeline (`worker/cleaner.py`) validates datasets against Open Data Contract Standard (ODCS) rules across four sequential gates:

1. **Structural Deduplication:** Tracks raw observations $N_{\text{raw}}$ against unique observations $N_{\text{dedup}}$ based on declared primary keys.
2. **Domain Feasibility:** Filters out impossible economic values (e.g., negative revenue, discount rates outside $[0, 1]$), recording discarded counts in `table1_sample_attrition.csv`.
3. **Sentinel Remediation:** Replaces sentinel codes (`-999`, `N/A`, `null`, `9999`) with `np.nan` and generates imputation tracking flags (`{col}_is_imputed`).
4. **Selection Drift Gate (Inviolable Mathematical Invariant):**
   Monitors target variable distribution shift before and after cleaning:
   $$\Delta \mu = \frac{|\mu_{\text{post}} - \mu_{\text{pre}}|}{\mu_{\text{pre}}} \times 100$$
   If $\Delta \mu$ exceeds the contract tolerance (default: 15%), the cleaner raises `SelectionDriftError`, aborting execution to prevent biased parameter estimation.
5. **Cryptographic Provenance:** Computes an immutable SHA-256 hash over the cleaned data matrix to guarantee exact downstream reproducibility.

---

## 4. Computational Engine

### 4.1 Distributional & Econometric Core (`worker/econometric_engine.py`, `worker/econometric_advanced.py`)
- **Herfindahl-Hirschman Index (HHI):** Measures economic market and portfolio concentration on $[0, 10,000]$.
- **Gini Coefficient:** Evaluates inequality with a vectorized $O(n \log n)$ implementation.
- **Multicollinearity Diagnostics:** Inverts the feature correlation matrix to evaluate Variance Inflation Factors ($\text{VIF}_j > 5.0$ alerts).
- **Heteroskedasticity-Robust OLS (HC3 & CR1) with Rank Diagnostics:** Calculates White-Huber standard errors with MacKinnon-White HC3 leverage correction and Cameron-Miller cluster-robust standard errors (CR1). Explicitly evaluates matrix rank and condition number (`cond(X) > 1e6`) prior to pseudoinversion, flagging collinearity and small-sample HC3 high-leverage distortions (`n < 30` or `max_h > 0.8`).
- **Causal Inference Estimators:**
  - Staggered Callaway-Sant'Anna (2021) Difference-in-Differences computing cohort-time $ATT(g, t)$ against never-treated controls, unit-level influence-function standard errors accounting for intra-unit serial correlation, Bonferroni-adjusted multi-cohort pre-trend checks, and dynamic `event_study` aggregation by relative event time.
  - Local linear Regression Discontinuity Design (RDD) with triangular kernel and Imbens-Kalyanaraman optimal bandwidth, paired with McCrary density discontinuity tests.
  - Simpson's Paradox diagnostic via within-group versus aggregate slope concordance tests.
- **Deterministic Dossier Caching (`worker/cache.py`):** Caches serialized `EconometricDossier` payloads keyed by SHA-256 of dataset bytes plus econometric parameters under `results/.cache/` (`--use-cache` on CLI `compute`).

### 4.2 Time Series Econometrics & Cointegration Engine (`worker/econometric_timeseries.py`)
- **Integration & Stationarity Profiling:**
  Jointly evaluates Augmented Dickey-Fuller (`c`, `ct`, `n`) and KPSS (`c`, `ct`) unit root tests on levels, first differences, and second differences (`I(0)`, `I(1)`, `I(2)`) with irregular gap detection.
- **Univariate Box-Jenkins ARMA/ARIMA & Walk-Forward Evaluation:**
  Grid-searches `(p, d, q)` specifications via AIC, BIC, and HQIC, verifies AR/MA root stationarity and invertibility, applies burn-in-adjusted Ljung-Box (`model_df = p + q`), ARCH-LM, and Jarque-Bera residual diagnostics, and benchmarks expanding-window out-of-sample forecasts against Random Walk via RMSE, MAE, MAPE, and Theil's $U_2$.
- **Multivariate Cointegration, ECM & ARDL Bounds Testing:**
  Detects Granger-Newbold spurious regression ($R^2 > DW$), estimates Engle-Granger two-step residual cointegration with Error Correction Models (ECM), executes Pesaran-Shin-Smith (2001) ARDL/UECM Bounds Tests (Cases 1 to 5, $F$-test and Case 3 $t$-test) with automatic `I(2)` gating, delta-method long-run multipliers, Breusch-Godfrey/Breusch-Pagan/Jarque-Bera/CUSUM stability checks, and optional Johansen trace and max-eigenvalue VAR rank tests.

### 4.3 Structural Sensitivity Engine (`worker/sensitivity.py`)
- **Oster (2019) Delta Parameter ($\delta$):**
  Quantifies selection on unobservables relative to observables required to nullify the estimated treatment effect. $|\delta| \ge 1.0$ indicates robustness against omitted variable bias.
- **Specification Curve Analysis:**
  Evaluates treatment effect stability across all valid combinations of non-colliding controls.

### 4.4 Deterministic Machine Learning Engine (`worker/ml_engine.py`)
- **Unsupervised K-Means Clustering:**
  Automates optimal cluster count selection via Silhouette analysis ($k \in [2, 6]$), standardizing features with `RobustScaler` and reporting cluster centers, sizes, and top distinguishing features.
- **Supervised Binary Classification:**
  Trains gradient boosting (`HistGradientBoostingClassifier`) or regularized logistic regression with stratified 5-fold cross-validation. Computes Out-Of-Fold (OOF) ROC-AUC, Brier score, and Permutation Feature Importance.
- **Target-Guided Supervised Tree Clustering:**
  Employs shallow decision trees (depth $\le 3$) to partition feature space into interpretable target-homogeneous segments, reporting segment sample shares, target mean, lift ratio over baseline, and total explained variance ($R^2$).

---

## 5. Audience Routing & Epistemic Scoping

The calibration engine (`worker/contracts/reporting.py`, `worker/quality_gate.py`) adapts deliverable style, metrics, and tone to three client profiles:

| Profile | Target Audience | Primary Focus | Prohibited Elements |
| :--- | :--- | :--- | :--- |
| **`ACADEMIC`** | Professors, thesis committees, journal reviewers | Identification assumptions, standard error properties, $p$-values, model diagnostics | Commercial slogans, consulting terminology, implementation roadmaps |
| **`EXECUTIVE`** | Founders, CEOs, Board members, investors | Unit economics, capital allocation, downside risk, strategic trade-offs | Technical code artifacts, raw math derivations, dense metric dumps |
| **`TECHNICAL_OPERATIVE`** | Data engineers, quantitative analysts, peers | Schema integrity, pipeline telemetry, execution times, data drift | Rhetorical flourishes, oversimplified summaries, omitted parameters |

### Epistemic Scoping Gate
The system enforces strict alignment between the stated analytical objective (`DESCRIPTIVE`, `DIAGNOSTIC_ASSOCIATIVE`, `CAUSAL_INFERENCE`, `PREDICTIVE_SEGMENTATION`) and allowable conclusions. Deliverables with descriptive objectives are deterministically rejected if they assert causal impacts.

---

## 6. Execution Runtime & Service Interfaces

Data Factory OS supports three headless backend execution modalities, defaulting to deterministic decoupled execution (`mode="decoupled"`):
1. **Automated Dropzone (`worker/process_inbox.py`):** File-watcher running the decoupled deterministic engine plus downstream `StrategicEconomist` narrative layer with zero memory at rest. The legacy sandboxed `AutonomousAnalyst(mode="react")` path remains isolated for experimental interactive use only.
2. **Unified Antigravity CLI (`worker/factory_cli.py`):** Deterministic execution harness for inspection, cleaning, econometric compute (`--entity-col`, `--use-cache`), sensitivity, protocol evaluation, and report rendering.
3. **Containerized REST API (`worker/api.py`, `Dockerfile`):** FastAPI application backed by thread-safe SQLite (`PRAGMA journal_mode=WAL`) exposing `POST /api/v1/analyze` (`async_mode`, `mode`), `POST /api/v1/analyze-sync`, and `GET /api/v1/jobs/{job_id}`, running as a non-root user (`appuser`, UID 1001) with headless Chromium and Playwright PDF fallback under strict resource limits (4 GB RAM, 2.0 CPUs).
