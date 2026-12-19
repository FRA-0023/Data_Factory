# Audience & Objective Calibration Reference

This document formalizes the routing matrix, scoping boundaries, and editorial guidelines governing deliverable generation in Data Factory OS.

---

## 1. Audience Calibration Matrix

Data Factory OS calibrates report hierarchy, typographical styling, metrics, and vocabulary across three distinct client profiles:

| Dimension | Academic (`ACADEMIC`) | Executive (`EXECUTIVE`) | Technical-Operative (`TECHNICAL_OPERATIVE`) |
| :--- | :--- | :--- | :--- |
| **Primary Reader** | University professors, thesis evaluators, journal reviewers | Chief Executive Officers, Founders, Board Directors, Investors | Data engineers, quantitative analysts, system reviewers |
| **Document Masthead** | Slate Grey (`#334155`) with Oxford Navy accents | Deep Oxford Navy (`#0A192F`) with Warm Amber accents | Deep Teal (`#0F766E`) with Slate Grey accents |
| **Document Layout** | Working Paper / Technical Note format | Executive Strategic Memorandum | Engineering / Audit Dossier |
| **Primary Metrics** | Sample size ($N$), degrees of freedom, $t$-statistics, $p$-values, $R^2$, robust SE, Oster $\delta$, Cohen $d$ | EBITDA, revenue concentration (HHI), margin leakage, downside loss ceiling, risk-adjusted delta | Null rates, schema drift, VIF collinearity, execution latency, memory footprint, drift percentage |
| **Vocabulary Standard** | Formal econometric terminology, identification assumptions, potential outcomes framework | Strategic business language, capital efficiency, operational risk | Engineering diagnostics, execution telemetry, algorithmic thresholds |
| **Prohibited Terms** | Commercial buzzwords ("synergy", "game-changer", "roadmap", "ROI") | Raw code snippets, unformatted matrix algebra, granular $p$-value dumps | Marketing jargon, vague qualitative summaries, omitted parameters |
| **Key Takeaway Banner** | "NOTE METODOLOGICHE & IDENTIFICAZIONE" / "METHODOLOGICAL NOTES & IDENTIFICATION" | "IMPLICAZIONE STRATEGICA & DECISIONE" / "STRATEGIC IMPLICATION & DECISION" | "DIAGNOSTICA DI SISTEMA & TELEMETRIA" / "SYSTEM DIAGNOSTICS & TELEMETRY" |

---

## 2. Objective Scoping & Epistemic Boundaries

To prevent causal overclaiming and methodological mismatch, the Quality Gate (`worker/quality_gate.py`) enforces negation-aware scoping (`_is_negated_in_window`) between stated research objectives, audience profiles, and allowable analytical batteries:

- **Negation-Aware Matching:** Explicit epistemic disclaimers within the preceding 35-character sentence window (for example `"does not prove causality"` or `"senza alcun nesso causale"`) are recognized cleanly without triggering false-positive rejections.
- **Technical Identifier Exemption (`allow_backtick_identifiers`):** Under `AudienceProfile.TECHNICAL_OPERATIVE`, inline backticked identifiers matching dataset column names or schema references are permitted while prose-level raw file paths and internal artifact leaks remain blocked.

```
                            OBJECTIVE SCOPING GATES
                                       │
     ┌─────────────────────────────────┼─────────────────────────────────┐
     ▼                                 ▼                                 ▼
DESCRIPTIVE                DIAGNOSTIC / ASSOCIATIVE              CAUSAL INFERENCE
• Mean, median, IQR        • Correlation matrix, VIF             • DiD 2x2, RDD, OLS HC3/CR1
• Gini, HHI, Tukey tails   • Mann-Whitney U, Kruskal-Wallis      • Oster (2019) sensitivity delta
• Distribution histograms  • Supervised / Unsupervised ML        • Specification Curve analysis
• PROHIBITED: Causal claims• PROHIBITED: Causal claims           • ALLOWED: Probabilistic attribution
```

### 2.1 Descriptive Objectives (`DESCRIPTIVE`)
- **Admissible Batteries:** Univariate and bivariate summary statistics, quantiles, Gini coefficients, Herfindahl-Hirschman Index, Tukey outlier fences, cross-tabulations.
- **Epistemic Constraint:** Strictly prohibited from asserting treatment effects, policy impacts, or causal mechanisms. Violations trigger an immediate rejection by `verify_deliverable_spec()`.

### 2.2 Diagnostic & Associative Objectives (`DIAGNOSTIC_ASSOCIATIVE`)
- **Admissible Batteries:** Correlation structures, VIF collinearity checks, Mann-Whitney U rank sums, Cliff's delta effect sizes, K-Means clustering, decision tree segmentation.
- **Epistemic Constraint:** Phrasing must remain associative (e.g., "patterns consistent with", "statistically correlated with"). Direct causal assertions trigger gate rejection.

### 2.3 Causal Inference Objectives (`CAUSAL_INFERENCE`)
- **Admissible Batteries:** OLS with MacKinnon-White HC3 / Cameron-Miller CR1 corrections, Callaway-Sant'Anna 2x2 Difference-in-Differences with pre-trend testing, local linear Regression Discontinuity Designs with McCrary tests, Oster (2019) delta calculations, and specification curves.
- **Epistemic Constraint:** Requires explicit identification assumptions and formal sensitivity reporting against unobserved confounding.

### 2.4 Predictive & Segmentation Objectives (`PREDICTIVE_SEGMENTATION`)
- **Admissible Batteries:** Stratified 5-fold cross-validated classifiers, Out-Of-Fold ROC-AUC, Brier score calibration curves, Permutation Feature Importance, target-guided decision tree clustering.
- **Epistemic Constraint:** Focuses on out-of-sample generalizability and segment purity; prohibits structural parameter interpretation as policy invariants without identification checks.

---

## 3. Action Title Standards

Every section, chart, and table in Data Factory OS must feature an **Action Title**: a concise, professional synthesis of the empirical finding.

### Principles of Action Titles
1. **Direct Affirmation:** State the empirical reality directly. Prohibit artificial introductory denials ("Non è X, ma Y").
2. **Quantitative Anchoring:** Ground the title in verified numerical metrics (percentages, monetary deltas, sample shares) derived from the econometric dossier.
3. **Absence of Sensationalism:** Eliminate journalistic or theatrical hyperbole ("apocalyptic loss", "fatal shock", "revolutionary jump"). Maintain the detached, authoritative register of a senior quantitative advisor.
4. **Title Case & Typography:** Standard Title Case capitalization; all-caps titles are strictly prohibited.

#### Exemplary Transformations

| Raw File / Generic Title | Forbidden Broadsheet / Slop | Approved Action Title |
| :--- | :--- | :--- |
| `sample_sales_distribution` | "Incredibile Disparità tra Clienti!" | "Concentrazione dei Ricavi: Il 12% dei Clienti Genera il 68% del Fatturato" |
| `discount_regression_results` | "Gli Sconti Non Funzionano, Ma Distruggono il Margine" | "Sensibilità al Prezzo: Ogni Punto di Sconto Aggiuntivo Riduce il Margine Operativo di 1,4 Punti Percentuali" |
| `panel_stocks_cluster` | "Analisi Rivoluzionaria dei Titoli Minerari" | "Segmentazione del Rischio: Due Cluster Distinti Separano Titoli ad Alta Volatilità Intraday da Asset Difensivi" |
