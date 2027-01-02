"""
Test di regressione per i nuovi invarianti econometrici e anti-bug di Data Factory OS:
covarianza nelle combinazioni lineari, split quantili a livello entita e audit Rmd.
"""

from pathlib import Path
import math
import numpy as np
import pandas as pd

from worker.econometric_advanced import (
    compute_entity_level_split,
    compute_linear_combination,
)
from worker.contracts import DeliverableSection, DeliverableSpec, TableSpec
from worker.quality_gate import (
    verify_deliverable_spec,
    verify_markdown_text,
    verify_rmd_provenance,
)
from worker.reporting.html_template import spec_to_narrative_html


def test_linear_combination_includes_covariance():
    beta = np.array([0.1342, -0.0604])
    cov = np.array([
        [0.005425 ** 2, -0.00002806],
        [-0.00002806, 0.016984 ** 2],
    ])
    res = compute_linear_combination(beta, cov, weights=[1.0, 1.0])

    naive_se = math.sqrt(cov[0, 0] + cov[1, 1])
    assert res["estimate"] == beta[0] + beta[1]
    assert res["std_error"] < naive_se
    assert abs(res["std_error"] - 0.016179) < 1e-4


def test_entity_level_split_avoids_observation_weighting():
    # 2 piccole entita (1 riga ciascuna) e 1 grande entita (10 righe):
    # la mediana non ponderata per entita e 1.0, quella per riga e 10.0.
    df = pd.DataFrame({
        "agency_id": ["A1", "A2"] + ["A3"] * 10,
        "price": [10.0] * 12,
    })
    threshold, above = compute_entity_level_split(df, "agency_id", quantile=0.5)
    assert threshold == 1.0
    assert above.iloc[0] == 0
    assert above.iloc[1] == 0
    assert above.iloc[2] == 1


def test_verify_rmd_provenance_catches_hardcoded_values_and_naive_se(tmp_path: Path):
    bad_rmd = tmp_path / "bad.Rmd"
    bad_rmd.write_text(
        """---
title: "Bad"
---

```{r calc}
se_total_svc <- sqrt(se_base_good^2 + se_inter_svc^2)
```

In 2006 the markup was +20.46% with beta = 0.2046, which systematically inflate prices.
""",
        encoding="utf-8",
    )
    res = verify_rmd_provenance(bad_rmd)
    rules = {iss["rule"] for iss in res["issues"]}
    assert res["passed"] is False
    assert "hardcoded_percentage_in_rmd_prose" in rules
    assert "hardcoded_parameter_in_rmd_prose" in rules
    assert "omitted_covariance_in_se" in rules
    assert "causal_overclaim" in rules


def test_verify_rmd_provenance_passes_clean_rmd(tmp_path: Path):
    good_rmd = tmp_path / "good.Rmd"
    good_rmd.write_text(
        """---
title: "Clean"
---

```{r calc}
v_mat <- vcov(m_type)
se_total_svc <- sqrt(v_mat[1, 1] + v_mat[2, 2] + 2 * v_mat[1, 2])
```

In 2006 the differential was `r sprintf("+%.2f%%", markup_2006)` with 95% confidence bands.
""",
        encoding="utf-8",
    )
    res = verify_rmd_provenance(good_rmd)
    assert res["passed"] is True
    assert res["issue_count"] == 0


def test_causal_overclaim_blocks_uncalibrated_language():
    issues = verify_markdown_text(
        "The scheme operates as a permanent structural surcharge and eliminates sample selection bias.",
        where="summary",
    )
    rules = [iss["rule"] for iss in issues]
    assert "causal_overclaim" in rules


def test_verify_rmd_provenance_catches_editorial_and_notation_defects(tmp_path: Path):
    rmd = tmp_path / "polish_defects.Rmd"
    rmd.write_text(
        """---
title: "Editorial Defects"
---

```{r theme_setup}
theme_exec <- function() { theme_minimal() + theme(axis.title.y = element_blank()) }
```

```{r table1}
df_t1 <- data.frame(
  Stage = c("Raw", "Final"),
  Observations = c(1496747, 1404627),
  Dropped = c(0, 92120)
)
kable(df_t1)
```

```{r fig1}
ggplot(df_clean, aes(x = log_price)) + geom_density() + labs(y = "Density") + theme_exec()
```

```{r table3}
tab_prod <- data.frame(
  Metric = c("Physical Goods", "P-value", "Observations"),
  Coef = c("0.1342", "0.0001", "1,404,627"),
  SE = c("(0.0054)", "-", "-"),
  Markup = c("+14.36%", "-", "-")
)
kable(tab_prod)
```

Projecting onto $M_2 = I - X_2 (X_2^T X_2)^{-1} X_2^T$ confirms `m2` drops identical singletons.
""",
        encoding="utf-8",
    )
    res = verify_rmd_provenance(rmd)
    rules = {iss["rule"] for iss in res["issues"]}
    assert res["passed"] is False
    assert "unformatted_table_counts_in_rmd" in rules
    assert "missing_y_axis_title_in_rmd" in rules
    assert "blank_trailing_table_cells_in_rmd" in rules
    assert "math_notation_case_collision" in rules
    assert "missing_fig_cap_in_rmd_plot" in rules


def test_verify_deliverable_spec_catches_unformatted_counts_and_trailing_blanks():
    spec = DeliverableSpec(
        title="Audit Table Quality",
        lang="en",
        sections=[
            DeliverableSection(
                heading="Attrition and Heterogeneity",
                paragraphs=["Sample retention remains high across specifications."],
                table=TableSpec(
                    caption="Sample Summary",
                    headers=["Dimension", "Observations", "Clustered SE", "Markup"],
                    rows=[
                        ["Raw Sample", "1496747", "(0.0050)", "+13.61%"],
                        ["Observations", "1,404,627", "-", "-"],
                    ],
                ),
            )
        ],
    )
    res = verify_deliverable_spec(spec)
    rules = {iss["rule"] for iss in res["issues"]}
    assert res["passed"] is False
    assert "unformatted_table_count" in rules
    assert "blank_trailing_table_cells" in rules


def test_html_template_renders_table_note():
    spec = DeliverableSpec(
        title="Table Note Rendering",
        lang="en",
        sections=[
            DeliverableSection(
                heading="Heterogeneity",
                paragraphs=["Differential effects concentrated in physical goods."],
                table=TableSpec(
                    caption="Goods vs Services",
                    headers=["Category", "Coefficient", "SE"],
                    rows=[["Physical Goods", "0.1342***", "(0.0054)"]],
                    note="Notes: N = 1,404,627 auctions. Clustered SE in parentheses.",
                ),
            )
        ],
    )
    html_out = spec_to_narrative_html(spec)
    assert '<p class="table-note">Notes: N = 1,404,627 auctions. Clustered SE in parentheses.</p>' in html_out


def test_verify_rmd_provenance_handles_figure_numbering_and_cross_references(tmp_path: Path):
    bad_rmd = tmp_path / "bad_figs.Rmd"
    bad_rmd.write_text(
        """---
title: "Figure Numbering Test"
---

```{r plot_uncaptioned}
plot(x, y)
```

As demonstrated in Figure 3, the response collapses immediately.
""",
        encoding="utf-8",
    )
    res_bad = verify_rmd_provenance(bad_rmd)
    rules_bad = {iss["rule"] for iss in res_bad["issues"]}
    assert "missing_fig_cap_in_rmd_plot" in rules_bad
    assert "unmatched_figure_reference_in_rmd" in rules_bad

    good_rmd = tmp_path / "good_figs.Rmd"
    good_rmd.write_text(
        """---
title: "Figure Numbering Clean"
---

```{r plot_captioned, fig.cap="Dynamic Response across Horizons"}
plot(x, y)
```

As shown in Figure 1, the response converges to baseline.
""",
        encoding="utf-8",
    )
    res_good = verify_rmd_provenance(good_rmd)
    rules_good = {iss["rule"] for iss in res_good["issues"]}
    assert "missing_fig_cap_in_rmd_plot" not in rules_good
    assert "unmatched_figure_reference_in_rmd" not in rules_good


def test_verify_deliverable_spec_catches_invalid_figure_reference():
    spec = DeliverableSpec(
        title="Invalid Figure Reference",
        lang="it",
        exhibits=[
            {"type": "category_ranking", "cat_col": "region", "metric_col": "sales", "title": "Distribuzione vendite"}
        ],
        sections=[
            DeliverableSection(
                heading="Analisi Dinamica",
                paragraphs=["L'evidenza empirica mostrata in Figura 4 conferma la concentrazione."],
            )
        ],
    )
    res = verify_deliverable_spec(spec)
    rules = {iss["rule"] for iss in res["issues"]}
    assert "invalid_figure_reference" in rules


def test_html_template_renders_localized_figure_pills():
    from worker.reporting.html_template import build_mckinsey_html
    exhibits = [
        {"title": "Distribuzione Ricavi", "takeaway": "Takeaway 1", "svg_b64": "PHN2Zz48L3N2Zz4="}
    ]
    html_it = build_mckinsey_html(
        title="Test IT",
        kpis=[],
        narrative_html="<p>Test</p>",
        exhibits=exhibits,
        author="Tester",
        lang="it",
    )
    assert '<span class="exhibit-pill">FIGURA 1</span>' in html_it

    html_en = build_mckinsey_html(
        title="Test EN",
        kpis=[],
        narrative_html="<p>Test</p>",
        exhibits=exhibits,
        author="Tester",
        lang="en",
    )
    assert '<span class="exhibit-pill">EXHIBIT 1</span>' in html_en


def test_ols_diagnostics_clean_linear_homoskedastic_normal():
    from worker.econometric_advanced import compute_ols_robust

    rng = np.random.default_rng(123)
    n = 300
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    y = 2.0 + 1.5 * x1 - 0.8 * x2 + rng.normal(0.0, 0.5, n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    res = compute_ols_robust(df, "y", ["x1", "x2"])
    assert res is not None
    assert res.diagnostics is not None
    d = res.diagnostics
    assert d.collinearity_passed is True
    assert d.linearity_passed is True
    assert d.homoskedasticity_passed is True
    assert d.normality_passed is True
    assert d.influential_passed is True
    assert d.durbin_watson_stat is not None and 1.5 < d.durbin_watson_stat < 2.5
    assert res.remedial_huber is None


def test_ols_diagnostics_detects_nonlinearity_and_heteroskedasticity():
    from worker.econometric_advanced import compute_ols_robust

    rng = np.random.default_rng(42)
    n = 250
    x = rng.uniform(0.5, 5.0, n)
    # Forte componente quadratica + varianza crescente con x
    y = 1.0 + 0.5 * x + 1.2 * (x ** 2) + rng.normal(0.0, 0.8 * x, n)
    df = pd.DataFrame({"y": y, "x": x})

    res = compute_ols_robust(df, "y", ["x"])
    assert res is not None and res.diagnostics is not None
    d = res.diagnostics
    assert d.linearity_passed is False
    assert d.reset_p_value is not None and d.reset_p_value < 0.05
    assert d.homoskedasticity_passed is False
    assert d.bp_p_value is not None and d.bp_p_value < 0.05
    assert "flag_nonlinearity_specification_review" in d.remedial_actions
    assert "use_hc3_or_cr1_robust_se" in d.remedial_actions


def test_ols_diagnostics_detects_influential_outliers_and_triggers_huber_rlm():
    from worker.econometric_advanced import compute_ols_robust

    rng = np.random.default_rng(7)
    n = 120
    x = rng.normal(0.0, 1.0, n)
    y = 1.0 + 2.0 * x + rng.normal(0.0, 0.3, n)
    # Inserimento di un outlier ad alta leva che distorce fortemente OLS
    x[0] = 8.0
    y[0] = -40.0
    df = pd.DataFrame({"y": y, "x": x})

    res = compute_ols_robust(df, "y", ["x"])
    assert res is not None and res.diagnostics is not None
    assert res.diagnostics.influential_passed is False
    assert res.diagnostics.max_cooks_d is not None and res.diagnostics.max_cooks_d > 1.0
    assert res.remedial_huber is not None
    assert res.remedial_huber.converged is True

    ols_slope = next(c.estimate for c in res.coefficients if c.term == "x")
    huber_slope = next(c.estimate for c in res.remedial_huber.coefficients if c.term == "x")
    # Huber RLM resta vicino alla vera pendenza 2.0, molto meglio di OLS distorto
    assert abs(huber_slope - 2.0) < abs(ols_slope - 2.0)
    assert abs(huber_slope - 2.0) < 0.25


def test_attach_quasi_experimental_propagates_ols_diagnostic_gates():
    from worker.contracts import ColumnRoleAssignment, EconomicRole, EconomicSchemaMapping
    from worker.econometric_engine import EconometricEngine

    rng = np.random.default_rng(99)
    n = 150
    x = rng.uniform(1.0, 6.0, n)
    y = 2.0 + x ** 2 + rng.normal(0.0, 0.5 * x, n)
    df = pd.DataFrame({"revenue": y, "price_index": x})

    mapping = EconomicSchemaMapping(
        primary_monetary_col="revenue",
        assignments={
            "revenue": ColumnRoleAssignment(column="revenue", role=EconomicRole.MONETARY_FLOW),
            "price_index": ColumnRoleAssignment(column="price_index", role=EconomicRole.ECONOMIC_RATIO),
        },
    )
    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="synth.csv", lang="it")
    dossier = EconometricEngine.attach_quasi_experimental(
        dossier,
        df,
        ols={"dependent": "revenue", "predictors": ["price_index"]},
        lang="it",
    )
    assumptions = {g.assumption_name: g for g in dossier.identification_diagnostics}
    assert "functional_form_linearity" in assumptions
    assert assumptions["functional_form_linearity"].passed is False
    assert "homoskedasticity" in assumptions
    assert "residual_normality" in assumptions
    assert "no_dominant_influential_outliers" in assumptions


