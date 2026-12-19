# Econometric Specifications & Backend Compute Reference

This document formalizes the mathematical specifications, econometric estimators, robustness tests, and backend operational commands implemented in Data Factory OS.

---

## 1. Mathematical Specifications & Econometric Formulations

All numerical computation executes within deterministic Python modules (`worker/econometric_engine.py`, `worker/econometric_advanced.py`, `worker/econometric_timeseries.py`, `worker/econometric_panel.py`, `worker/sensitivity.py`, `worker/cleaner.py`, `worker/ml_engine.py`).

### 1.1 Neurosymbolic Data Cleaning & Sample Attrition (`worker/cleaner.py`)

The cleaning pipeline enforces Open Data Contract Standard (ODCS) rules across four sequential gates:

1. **Structural Deduplication:**
   Tracks initial gross observations $N_{\text{raw}}$ against unique observations $N_{\text{dedup}}$ based on declared primary keys.

2. **Economic Domain Feasibility:**
   Enforces domain boundary constraints (e.g., non-negative revenue, discount rates in $[0, 1]$). Non-conforming rows are removed with counts recorded in `table1_sample_attrition.csv`.

3. **Sentinel Value Remediation:**
   Deterministic conversion of sentinel values (`-999`, `N/A`, `null`, `9999`) to missing values (`np.nan`). Generates boolean indicators `{col}_is_imputed` for downstream attrition control in regressions.

4. **Selection Drift Invariant:**
   Monitors the percentage shift in target variable mean between raw and cleaned samples:
   $$\Delta \mu = \frac{|\mu_{\text{post}} - \mu_{\text{pre}}|}{\mu_{\text{pre}}} \times 100$$
   If $\Delta \mu$ exceeds the contract threshold (default: 15%), the cleaner raises `SelectionDriftError`, halting execution to prevent sample selection bias.

5. **Cryptographic Sample Digest:**
   Generates a deterministic SHA-256 hash across the cleaned data matrix, ensuring cryptographic reproducibility of all downstream estimates.

---

### 1.2 Core Econometric & Distributional Metrics (`worker/econometric_engine.py`)

* **Herfindahl-Hirschman Index (HHI):**
  Measures market or exposure concentration across $K$ entities:
  $$\text{HHI} = \sum_{k=1}^K s_k^2, \quad \text{where } s_k = \frac{Y_k}{\sum_{j=1}^K Y_j} \times 100$$
  Theoretical range: $[0, 10,000]$. Values exceeding 2,500 designate highly concentrated distributions.

* **Gini Inequality Coefficient:**
  Measures distributional dispersion of economic variables:
  $$G = \frac{\sum_{i=1}^n \sum_{j=1}^n |y_i - y_j|}{2 n^2 \bar{y}}$$
  Computed via a vectorized $O(n \log n)$ algorithm.

* **Mann-Whitney U Non-Parametric Test:**
  Assesses stochastic dominance between two independent distributions without assuming normality:
  $$U = n_1 n_2 + \frac{n_1 (n_1 + 1)}{2} - R_1$$
  where $R_1$ is the sum of ranks assigned to group 1.

* **Variance Inflation Factor (VIF):**
  Detects multicollinearity via correlation matrix inversion:
  $$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
  Alert threshold configured at $\text{VIF} > 5.0$.

* **Tukey Interquartile Outlier Bounds:**
  Identifies heavy distributional tails:
  $$\text{Tukey Lower} = Q_1 - 1.5 \times \text{IQR}, \quad \text{Tukey Upper} = Q_3 + 1.5 \times \text{IQR}$$

---

### 1.3 Advanced Econometric Estimators (`worker/econometric_advanced.py`)

* **Heteroskedasticity-Robust OLS (MacKinnon-White HC3 & Cameron-Miller CR1) & Rank Guard:**
  Ordinary Least Squares estimation with HC3 leverage-corrected variance-covariance matrix:
  $$\widehat{\text{Var}}(\hat{\beta}) = (X'X)^{-1} X' \text{diag}\left(\frac{e_i^2}{(1 - h_{ii})^2}\right) X (X'X)^{-1}$$
  where $h_{ii} = x_i' (X'X)^{-1} x_i$ denotes the leverage of observation $i$. Prior to Moore-Penrose pseudoinversion, the engine evaluates matrix rank (`rank < k`) and condition number (`cond(X) > 1e6`), populating `rank_deficient`, `condition_number`, and `collinearity_warning`. Small-sample leverage risks (`n < 30` or `max_h > 0.8`) trigger `small_sample_leverage_warning`. In models specifying cluster entities, cluster-robust standard errors (CR1) are computed over independent clusters $G$:
  $$\widehat{\text{Var}}_{\text{cluster}}(\hat{\beta}) = \frac{G}{G - 1} \frac{N - 1}{N - K} (X'X)^{-1} \left( \sum_{g=1}^G X_g' e_g e_g' X_g \right) (X'X)^{-1}$$

* **Variance Decomposition & Simpson's Paradox Detection:**
  Decomposes total sum of squares into between-group and within-group components:
  $$\text{SST} = \text{SSB} + \text{SSW} = \sum_{g} N_g (\bar{y}_g - \bar{y})^2 + \sum_{g} \sum_{i} (y_{gi} - \bar{y}_g)^2$$
  The engine checks sign concordance between the aggregate OLS coefficient and the weighted average of within-group slopes, explicitly flagging reversals indicative of Simpson's Paradox.

* **Non-Parametric Effect Size (Cliff's Delta):**
  $$\delta_{\text{Cliff}} = \frac{\sum_{i=1}^{n_1} \sum_{j=1}^{n_2} \mathbf{1}(x_{1i} > x_{2j}) - \sum_{i=1}^{n_1} \sum_{j=1}^{n_2} \mathbf{1}(x_{1i} < x_{2j})}{n_1 n_2}$$
  Paired with Cohen's $d$ using pooled standard deviation for parametric comparisons.

* **Benjamini-Hochberg False Discovery Rate (FDR) Correction:**
  Controls FDR across multiple hypothesis tests:
  $$P_{(k)} \le \frac{k}{m} Q$$
  Computes adjusted $q$-values across sorted test vectors.

* **Staggered Callaway-Sant'Anna (2021) Difference-in-Differences:**
  Estimates cohort-time Average Treatment Effects on the Treated $ATT(g, t)$ across staggered adoption cohorts $g$ against clean never-treated controls, computing unit-level influence-function standard errors to account for intra-unit serial correlation across post-treatment periods. Pre-trend validity uses Bonferroni-adjusted multi-cohort tests, accompanied by dynamic `event_study` estimates aggregated by relative event time $e = t - g$.

* **ML Preprocessing Robustness:**
  Unsupervised K-Means clustering (`compute_unsupervised_clustering`) scales features using `RobustScaler` (median and interquartile range) to protect cluster centroids from heavy economic right-tail skew and extreme outliers.

* **Local Linear Regression Discontinuity Design (RDD):**
  Estimates local treatment jump at cutoff $c$ using triangular kernel weighting within the Imbens-Kalyanaraman optimal bandwidth, verified by McCrary running variable density continuity tests.

---

### 1.4 Structural Sensitivity & Omitted Variable Bias (`worker/sensitivity.py`)

* **Oster (2019) Delta Parameter ($\delta$):**
  Computes the degree of selection on unobservables relative to observables required to explain away the treatment effect:
  $$\delta = \frac{(\beta_R - \beta) (R_{\max} - \tilde{R})}{(\beta - \tilde{\beta}) (\tilde{R} - R_R)}$$
  where $\tilde{\beta}, \tilde{R}$ derive from the controlled regression, and $\beta_R, R_R$ derive from the restricted baseline. Values of $|\delta| \ge 1.0$ indicate empirical robustness to omitted confounding.

* **Specification Curve Analysis:**
  Evaluates treatment effect consistency across all combinations of valid controls while enforcing prohibitions on collider variables declared in contracts.

---

### 1.5 Deterministic Machine Learning & Segmentation (`worker/ml_engine.py`)

* **Unsupervised Clustering:**
  Standardizes features with `RobustScaler`. Selects optimal cluster count $k \in [2, 6]$ via mean Silhouette Score:
  $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$
  Outputs cluster centroids, cluster share, and top distinguishing feature per segment.

* **Supervised Classification:**
  Evaluates class separability using `HistGradientBoostingClassifier` with stratified 5-fold cross-validation. Computes Out-Of-Fold (OOF) ROC-AUC, Brier score calibration, and Permutation Feature Importance.

* **Target-Guided Supervised Tree Clustering:**
  Constructs shallow decision trees (depth $\le 3$) on continuous or binary targets, extracting mutually exclusive segments with sample share, segment target mean, lift ratio over population mean, and total variance explained ($R^2$).

### 1.6 Time Series Econometrics & Cointegration (`worker/econometric_timeseries.py`)

* **Unit Root & Integration Order Profiling (`diagnose_stationarity`):**
  Evaluates Augmented Dickey-Fuller (Dickey & Fuller, 1979) regressions with constant (`c`), constant plus trend (`ct`), and zero deterministic terms (`n`), paired with Kwiatkowski-Phillips-Schmidt-Shin (KPSS, 1992) stationarity tests across levels, first differences, and second differences:
  $$\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{k} \delta_i \Delta y_{t-i} + \varepsilon_t, \quad H_0: \gamma = 0 \text{ (unit root)}$$
  Series are classified into `I(0)`, `I(1)`, or `I(2)` prior to downstream cointegration modeling.

* **Univariate ARMA/ARIMA Identification, Diagnostics & Evaluation (`run_univariate_arma`):**
  Performs Box-Jenkins grid search over $(p, q)$ minimizing AIC, BIC, or HQIC, enforcing stationarity ($|\text{AR roots}| > 1$) and invertibility ($|\text{MA roots}| > 1$). Residual adequacy tests include burn-in-adjusted Ljung-Box autocorrelation ($Q^*$ with `model_df` $= p + q$), Engle's ARCH-LM heteroskedasticity test, and Jarque-Bera normality. Out-of-sample accuracy is measured via expanding-window walk-forward validation and Theil's $U_2$ ratio relative to a naive Random Walk benchmark:
  $$U_2 = \frac{\text{RMSE}_{\text{ARMA}}}{\text{RMSE}_{\text{RW}}}$$

* **Spurious Regression & Engle-Granger Two-Step ECM (`diagnose_spurious_regression`, `estimate_engle_granger`):**
  Flags Granger-Newbold spurious risk when $R^2 > DW$ alongside non-stationary residuals. Tests cointegration via MacKinnon (1991, 2010) critical values on static cointegrating residuals $\hat{u}_t = y_t - \hat{\alpha} - \hat{\beta}^\top x_t$ and estimates the short-run Error Correction Model (Engle & Granger, 1987):
  $$\Delta y_t = \mu + \phi \hat{u}_{t-1} + \sum_{i=1}^{p} \theta_i \Delta y_{t-i} + \sum_{j=0}^{q} \psi_j^\top \Delta x_{t-j} + \varepsilon_t$$
  where $\phi \in (-1, 0)$ with significant negative $t$-ratio confirms error-correcting convergence toward equilibrium.

* **ARDL Bounds Test & Johansen Rank (`estimate_ardl_bounds_test`, `run_johansen_test`):**
  Blocks series classified as `I(2)` before fitting the Unrestricted Error Correction Model (UECM) and Pesaran, Shin & Smith (2001) Bounds Test across deterministic Cases 1 to 5 (including Case 3 Table CII(iii) $t$-bounds on $\pi_{yy}$):
  $$\Delta y_t = c_0 + c_1 t + \pi_{yy} y_{t-1} + \pi_{yx} x_{t-1} + \sum_{i=1}^{p-1} \gamma_i \Delta y_{t-i} + \sum_{j=0}^{q-1} \omega_j^\top \Delta x_{t-j} + u_t, \quad H_0: \pi_{yy} = 0,\; \pi_{yx} = 0$$
  Computes delta-method long-run multipliers ($-\pi_{yx} / \pi_{yy}$), Breusch-Godfrey serial correlation, Breusch-Pagan heteroskedasticity, Jarque-Bera normality, and CUSUM parameter stability checks on UECM residuals, complemented by Johansen (1991) trace and max-eigenvalue cointegration rank tests.

---

### 1.7 Longitudinal Panel Data Econometrics (`worker/econometric_panel.py`)

* **Static Panel Estimators & Unbalanced Transformations:**
  Estimates **Pooled OLS** (classical and Arellano 1987 entity-clustered CR1 standard errors), **Between Estimator** on entity averages $(\bar{y}_i, \bar{\mathbf{x}}_i)$, **Within Fixed Effects** (One-Way entity demeaning $y_{it} - \bar{y}_i$ and exact Two-Way Frisch-Waugh-Lovell projection of entity-demeaned time dummies for both balanced and unbalanced panels), and **Random Effects EGLS** via Swamy-Arora (1972) quasi-demeaning $\hat{\vartheta}_i = 1 - \sqrt{\hat{\sigma}_\varepsilon^2 / (\hat{\sigma}_\varepsilon^2 + T_i \hat{\sigma}_\alpha^2)}$ and Fuller-Battese (1974) two-way transformation.
  $$\hat{\beta}_{RE} = \delta \hat{\beta}_{\text{Between}} + (I_K - \delta) \hat{\beta}_{\text{Within}}$$

* **Specification Selection Gates (F-tests, Hausman 1978, Mundlak 1978):**
  Tests joint significance of individual fixed effects (FE vs Pooled OLS, adjusting $df_1 = N - 1 - K_{\text{time-invariant}}$) and time effects (Two-Way FE vs One-Way FE). Evaluates random-effect orthogonality $H_0: \text{Cov}(\alpha_i, \mathbf{x}_{it}) = 0$ via both **Hausman (1978)** $\chi^2$ with spectral positive-definite fallback and the cluster-robust **Mundlak (1978) / Wooldridge (2010)** Correlated Random Effects Wald test on entity means $\bar{\mathbf{x}}_i$.

* **Cross-Sectional Dependence & Slope Heterogeneity:**
  Detects cross-sectional dependence via **Pesaran (2004, 2021) CD** test ($CD \xrightarrow{d} N(0,1)$ with unbalanced pairwise $T_{ij}$) and slope heterogeneity via **Pesaran & Yamagata (2008)** $\tilde{\Delta}_{\text{adj}}$ test. Handles unobserved common factors $F_t$ with heterogeneous loadings $\gamma_i$ via **CCEP** (Pesaran, 2006), **Mean Group** (Pesaran & Smith, 1995), and **CCEMG** (Pesaran, 2006).

* **Panel Unit Root Tests (1st & 2nd Generation):**
  First-generation tests assuming cross-sectional independence include **Levin, Lin & Chu (2002)** pooled $t^*$, **Im, Pesaran & Shin (2003)** $W_{\bar{t}}$ with finite-sample moments, and **Maddala & Wu (1999)** Fisher-ADF $P = -2 \sum \ln p_i \sim \chi^2(2N)$. Under cross-sectional dependence, second-generation inference executes **Bai & Ng (2004) PANIC** (PCA factor extraction on first differences with $IC_{p2}$ factor selection, re-accumulated ADF factor tests, and Maddala-Wu on idiosyncratic residuals, tracking pre/post-PCA Pesaran CD) alongside **Pesaran (2007) CIPS**.

---

## 2. Backend Execution Reference

Data Factory OS supports three headless backend execution interfaces.

### 2.1 Unified Antigravity CLI (`worker/factory_cli.py`)

```powershell
# 1. Inspect schema and calculate exact null rates without loading data into RAM
python worker/factory_cli.py inspect data/sample_sales.csv --out results/schema.json

# 2. Clean dataset against ODCS contract and export sample attrition table
python worker/factory_cli.py clean data/sample_sales.csv `
  --contract domain_contracts/default_economic_contract.json `
  --out results/clean.parquet `
  --attrition results/table1_attrition.csv

# 3. Compute econometric dossier with optional ML modules, panel clustering, and SHA-256 cache
python worker/factory_cli.py compute results/clean.parquet `
  --lang en `
  --entity-col unit_id `
  --module ml `
  --ml-cluster `
  --use-cache `
  --out results/dossier.json

# 3b. Run univariate ARMA and multivariate cointegration / ARDL bounds testing
python worker/factory_cli.py timeseries results/clean_macro.parquet `
  --date timestamp `
  --target y `
  --regressors x1,x2 `
  --mode both `
  --ic bic `
  --bounds-case 3 `
  --out results/ts_dossier.json

# 3c. Run full panel econometrics (FE/RE/Hausman/Mundlak/CD/CCEP/CCEMG & Panel Unit Roots)
python worker/factory_cli.py panel results/clean_panel.parquet `
  --entity unit_id `
  --time year `
  --target y `
  --regressors x1,x2 `
  --out results/panel_dossier.json

# 4. Run Oster sensitivity and specification curve
python worker/factory_cli.py sensitivity results/clean.parquet `
  --dependent churn_risk `
  --treatment discount_rate `
  --controls revenue `
  --dossier results/dossier.json `
  --out results/sensitivity.json

# 5. Verify deliverable compliance against audience and objective gates
python worker/factory_cli.py verify results/spec.json `
  --dossier results/dossier.json `
  --audience academic `
  --objective descriptive

# 6. Render vector PDF report
python worker/factory_cli.py render results/clean.parquet `
  --spec results/spec.json `
  --dossier results/dossier.json `
  --audience executive `
  --out-dir results
```

### 2.2 FastAPI Microservice (`worker/api.py`)

```powershell
# Start HTTP microservice
uvicorn worker.api:app --host 127.0.0.1 --port 8000

# Health check
curl http://127.0.0.1:8000/health

# Synchronous execution (official decoupled engine; author defaults to DATA_FACTORY_AUTHOR if omitted)
curl -X POST http://127.0.0.1:8000/api/v1/analyze-sync `
  -H "Content-Type: application/json" `
  -d '{
    "csv_path": "data/sample_sales.csv",
    "objective": "Identify discount leakage and margin churn drivers",
    "author": "Your Name",
    "lang": "en",
    "mode": "decoupled"
  }'

# Asynchronous execution with job polling
curl -X POST http://127.0.0.1:8000/api/v1/analyze `
  -H "Content-Type: application/json" `
  -d '{
    "csv_path": "data/sample_sales.csv",
    "objective": "Identify discount leakage and margin churn drivers",
    "author": "Your Name",
    "async_mode": true,
    "mode": "decoupled"
  }'

curl http://127.0.0.1:8000/api/v1/jobs/<job_id>
```

### 2.3 Docker Containerized Runtime

```powershell
# Build and run non-root container
docker compose up -d worker-api

# Check container status
docker compose ps
docker compose logs -f worker-api

# Stop service
docker compose down
```
