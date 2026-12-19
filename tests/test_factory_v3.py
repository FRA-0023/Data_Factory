"""Test dei componenti v3: stimatori avanzati, layout tabelle, quality gate, contratti e CLI."""

import json

import numpy as np
import pandas as pd
import pytest

from worker.contracts import (
    DeliverableSection,
    DeliverableSpec,
    DynamicKPIItem,
    EconometricExhibitPlan,
    IdentificationRegime,
    TableSpec,
    humanize_label,
)
from worker.econometric_advanced import (
    benjamini_hochberg,
    cliffs_delta,
    compute_cohort_did,
    compute_local_rdd,
    compute_ols_robust,
    compute_vif_table,
    compute_within_group_decomposition,
    gini_coefficient,
)
from worker.quality_gate import verify_deliverable_spec, verify_markdown_text
from worker.table_layout import enforce_table_column_limit_html, limit_table_columns


def test_humanize_label_strips_snake_case_and_extension():
    assert humanize_label("gdp_growth_pct") == "GDP growth %"
    assert humanize_label("sample_sales.csv") == "Sample sales"


def test_exhibit_plan_normalizes_three_dialects():
    a = EconometricExhibitPlan.model_validate({"type": "category_ranking", "cat_col": "region", "metric_col": "revenue"})
    b = EconometricExhibitPlan.model_validate({"chart_type": "category_ranking", "x": "region", "y": "revenue"})
    c = EconometricExhibitPlan.model_validate({"type": "category_ranking", "primary_col": "region", "secondary_col": "revenue"})
    for plan in (a, b, c):
        spec = plan.to_chart_spec()
        assert spec["cat_col"] == "region" and spec["metric_col"] == "revenue"


def test_gini_and_bh():
    assert gini_coefficient(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(0.0, abs=1e-9)
    assert gini_coefficient(np.array([0.0, 0.0, 0.0, 10.0])) == pytest.approx(0.75, abs=1e-9)
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.20])
    assert all(qi >= pi for qi, pi in zip(q, [0.01, 0.04, 0.03, 0.20]))
    assert q[0] == pytest.approx(0.04)


def test_cliffs_delta_sign():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([10.0, 11.0, 12.0, 13.0])
    assert cliffs_delta(x, y) == pytest.approx(1.0)


def test_vif_detects_collinearity():
    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    df = pd.DataFrame({"a": a, "b": a + rng.normal(scale=0.05, size=300), "c": rng.normal(size=300)})
    table = {v.feature: v for v in compute_vif_table(df, ["a", "b", "c"])}
    assert table["a"].status == "CRITICA" and table["c"].status == "OK"


def test_ols_robust_recovers_slope_hc3_and_cr1():
    rng = np.random.default_rng(1)
    n = 400
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": 2.0 * x + rng.normal(size=n), "g": np.repeat(np.arange(20), 20)})
    hc3 = compute_ols_robust(df, "y", ["x"])
    cr1 = compute_ols_robust(df, "y", ["x"], cluster_col="g")
    assert hc3.se_type == "HC3" and cr1.se_type == "CR1_clustered" and cr1.n_clusters == 20
    assert hc3.coefficients[1].estimate == pytest.approx(2.0, abs=0.2)


def test_simpson_reversal_detected():
    rng = np.random.default_rng(2)
    rows = []
    for g in range(5):
        x = rng.normal(g * 5, 1, 60)
        y = -1.0 * x + g * 12 + rng.normal(0, 0.5, 60)
        rows += [{"g": g, "x": xi, "y": yi} for xi, yi in zip(x, y)]
    dec = compute_within_group_decomposition(pd.DataFrame(rows), "y", "g", covariate_col="x")
    assert dec.simpson_reversal_detected is True


def test_cohort_did_recovers_att():
    rng = np.random.default_rng(3)
    rows = []
    for u in range(60):
        treated = u < 30
        base = rng.normal(10, 1)
        for t in range(1, 6):
            d = int(treated and t >= 4)
            rows.append({"u": u, "t": t, "d": d, "y": base + 0.5 * t + 3.0 * d + rng.normal(0, 0.3)})
    res = compute_cohort_did(pd.DataFrame(rows), "y", "u", "t", "d")
    assert res.att_estimate == pytest.approx(3.0, abs=0.5)
    assert res.parallel_trends_plausible is True


def test_local_rdd_recovers_jump():
    rng = np.random.default_rng(4)
    x = rng.uniform(-1, 1, 2000)
    y = 1.0 * x + 2.5 * (x >= 0) + rng.normal(0, 0.3, 2000)
    res = compute_local_rdd(pd.DataFrame({"x": x, "y": y}), "y", "x", 0.0)
    assert res.late_jump_estimate == pytest.approx(2.5, abs=0.4)
    assert res.manipulation_warning is False


def test_table_columns_transposed_and_split():
    wide = [[f"h{i}" for i in range(9)]] + [[f"v{i}" for i in range(9)] for _ in range(3)]
    blocks = limit_table_columns(wide)
    assert len(blocks) == 1 and len(blocks[0][0]) == 4
    tall = [[f"h{i}" for i in range(12)]] + [[f"v{i}" for i in range(12)] for _ in range(10)]
    assert all(len(b[0]) <= 6 for b in limit_table_columns(tall))
    html = "<table><thead><tr>" + "".join(f"<th>h{i}</th>" for i in range(8)) + "</tr></thead><tbody><tr>" + "".join(f"<td>{i}</td>" for i in range(8)) + "</tr></tbody></table>"
    fixed = enforce_table_column_limit_html(html)
    assert fixed.count("<th>") <= 6 * fixed.count("<table")


def test_quality_gate_flags_slop():
    bad = "Questo non è un problema di prezzo, ma di struttura. La quota cresce - come previsto - nel trimestre. Colonna churn_risk in sample.csv."
    rules = {i["rule"] for i in verify_markdown_text(bad)}
    assert {"negative_contrast", "parenthetical_dash", "raw_identifier", "source_filename"} <= rules


def test_quality_gate_spec_checks_columns_and_causal_modesty():
    spec = DeliverableSpec(
        title="Margine sotto pressione",
        identification_regime=IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE,
        sections=[DeliverableSection(
            heading="Quadro",
            paragraphs=["I driver causali del margine sono i prezzi."],
            table=TableSpec(headers=[f"c{i}" for i in range(8)], rows=[["1"] * 8]),
        )],
        kpis=[DynamicKPIItem(label="x", sub="y", value="1")],
    )
    rules = {i["rule"] for i in verify_deliverable_spec(spec)["issues"]}
    assert {"table_columns", "causal_modesty"} <= rules


def test_cli_compute_and_verify(tmp_path, capsys):
    from worker import factory_cli

    out = tmp_path / "dossier.json"
    assert factory_cli.main(["compute", "data/sample_sales.csv", "--lang", "it", "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["identification_regime"] == "descriptive_associative"
    assert "_" not in " ".join(k["sub"] for k in payload["kpis"])

    spec = DeliverableSpec(title="Sintesi", sections=[DeliverableSection(heading="Quadro", paragraphs=["Il fatturato mediano resta stabile."])])
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(spec.model_dump_json(), encoding="utf-8")
    assert factory_cli.main(["verify", str(spec_path)]) == 0


def test_polars_lazy_reader_and_inspection(tmp_path):
    from worker.reader import scan_dataset_lazy, inspect_dataset_polars

    csv_path = tmp_path / "test_polars.csv"
    csv_path.write_text("id,val,category\n1,10.5,A\n2,20.0,B\n3,,A\n", encoding="utf-8")

    lazy = scan_dataset_lazy(csv_path)
    assert lazy is not None
    info = inspect_dataset_polars(csv_path)
    assert info["total_rows"] == 3
    assert info["total_cols"] == 3
    col_names = [c["name"] for c in info["columns"]]
    assert "val" in col_names
    val_info = next(c for c in info["columns"] if c["name"] == "val")
    assert val_info["null_count"] == 1


def test_odcs_contract_execution_and_attrition_ledger(tmp_path):
    from worker.cleaner import DataCleaner, SelectionDriftError
    from worker.contracts import ODCSContract, FeasibilityRule

    raw_df = pd.DataFrame({
        "account_id": ["A1", "A2", "A2", "A3", "A4", "A5"],
        "revenue": [100.0, 200.0, 200.0, -50.0, 500.0, 1000.0],
        "churn": [0, 1, 1, 0, 1, 0],
        "opt_in": [1.0, 0.0, 0.0, 1.0, np.nan, 1.0]
    })
    csv_file = tmp_path / "raw_data.csv"
    raw_df.to_csv(csv_file, index=False)

    contract = ODCSContract(
        contract_id="test_contract",
        primary_keys=["account_id"],
        target_col="churn",
        estimation_columns=["revenue", "churn", "opt_in"],
        feasibility_rules=[FeasibilityRule(column="revenue", operator=">", value=0.0)],
        outlier_policy="preserve_tails",
        max_target_drift_pct=50.0
    )

    clean_out = tmp_path / "clean.parquet"
    attrition_out = tmp_path / "attrition.csv"
    clean_df, ledger = DataCleaner().execute_odcs_contract(
        csv_file,
        contract,
        output_clean_path=clean_out,
        attrition_csv_path=attrition_out
    )

    assert clean_out.exists()
    assert attrition_out.exists()
    assert ledger.raw_rows == 6
    assert ledger.final_rows == 3  # A1, A2, A5 (duplicate A2 dropped at G1, negative A3 at G2, nan A4 at G3)
    assert len(ledger.sample_sha256) == 64
    assert len(ledger.stages) == 4

    # Test Selection Drift Error
    strict_contract = contract.model_copy(update={"max_target_drift_pct": 0.01})
    with pytest.raises(SelectionDriftError):
        DataCleaner().execute_odcs_contract(csv_file, strict_contract, strict_drift=True)


def test_cli_render_creates_valid_pdf(tmp_path):
    from worker import factory_cli

    spec = DeliverableSpec(
        title="Validazione Esecutiva",
        sections=[DeliverableSection(heading="Sintesi", paragraphs=["Il fatturato mediano si attesta a valori robusti."])],
        kpis=[DynamicKPIItem(label="Fatturato", sub="Valore mediano", value="1.820 €")]
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(spec.model_dump_json(), encoding="utf-8")
    out_dir = tmp_path / "out_pdf"

    ret = factory_cli.main(["render", "data/sample_sales.csv", "--spec", str(spec_path), "--out-dir", str(out_dir)])
    assert ret == 0
    pdfs = list(out_dir.glob("*.pdf"))
    assert len(pdfs) == 1
    assert pdfs[0].stat().st_size > 10000


def test_cli_compute_modular_analytics(tmp_path):
    from worker import factory_cli

    dossier_path = tmp_path / "dossier.json"
    ret = factory_cli.main(["compute", "data/sample_sales.csv", "--module", "all", "--out", str(dossier_path)])
    assert ret == 0
    assert dossier_path.exists()
    data = json.loads(dossier_path.read_text(encoding="utf-8"))
    assert data["rfm_analysis"] is not None
    assert data["time_series_analysis"] is not None
    assert data["unit_economics"] is not None
    assert data["domain_archetype"] == "macro_panel"


