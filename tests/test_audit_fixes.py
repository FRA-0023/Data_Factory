"""Regression tests for security, efficiency, and correctness fixes identified in audit."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from worker.analytics_modules import compute_rfm_analysis, compute_time_series_analysis
from worker.charts import ChartToolkit
from worker.contracts import (
    ConcentrationMetrics,
    DeliverableSection,
    DeliverableSpec,
    EconometricDossier,
    EconomicRole,
    EconomicSchemaMapping,
    FalsificationCriterion,
    IdentificationRegime,
    QuestionEvaluationVerdict,
    ResearchProtocol,
    ResearchQuestion,
    ResearchQuestionType,
)
from worker.data_alignment import DataAlignmentEngine
from worker.econometric_advanced import compute_ols_robust, compute_vif_table
from worker.llm_client import LLMClient, is_local_llm_endpoint, resolve_llm_config
from worker.ml_engine import (
    compute_supervised_classification,
    compute_supervised_clustering,
    compute_unsupervised_clustering,
)
from worker.panel.core import prepare_panel_frame
from worker.panel.diagnostics import compute_pesaran_cd
from worker.panel.heterogeneous import run_pesaran_yamagata_test
from worker.profiler import DataProfiler
from worker.provenance import resolve_deliverable_spec, resolve_dossier_path
from worker.reporting.chart_dispatcher import parse_and_generate_charts
from worker.reporting.html_template import build_mckinsey_html
from worker.reporting.reporter import ExecutiveReporter
from worker.research_questions import ResearchProtocolEvaluator, create_default_protocol
from worker.security import validate_outbound_url
from worker.sensitivity import compute_oster_bounds, compute_specification_curve
from worker.taxonomy import SemanticLedger, SemanticSchemaMapper
from worker.timeseries.cointegration import estimate_ardl_bounds_test
from worker.timeseries.pipeline import compute_ardl_irf_comparison, run_multivariate_timeseries
from worker.timeseries.stationarity import _safe_kpss
from worker.timeseries.univariate import run_univariate_arma


def test_ssrf_local_endpoint_and_ipv6_mapped_blocks():
    assert is_local_llm_endpoint("http://localhost:11434/v1") is True
    assert is_local_llm_endpoint("http://127.0.0.1:8000/v1") is True
    assert is_local_llm_endpoint("http://169.254.169.254/ollama") is False
    assert is_local_llm_endpoint("https://evil.com/localhost") is False
    assert is_local_llm_endpoint("https://localhost.evil.com/v1") is False

    ok_v6, _ = validate_outbound_url("http://[::ffff:127.0.0.1]/admin", allow_private=False)
    assert ok_v6 is False
    ok_meta, _ = validate_outbound_url("http://[::ffff:169.254.169.254]/latest/meta-data/", allow_private=False)
    assert ok_meta is False


def test_llm_client_reuses_http_client(monkeypatch):
    created_clients: List[Any] = []

    class FakeResp:
        status_code = 200
        text = "{}"
        headers: Dict[str, str] = {}

        def json(self) -> Dict[str, Any]:
            return {"choices": [{"message": {"content": "ok"}}]}

    class FakeHttpxClient:
        def __init__(self, **kwargs: Any):
            self.is_closed = False
            self.calls = 0
            created_clients.append(self)

        def post(self, url: str, headers: Any = None, json: Any = None) -> FakeResp:
            self.calls += 1
            return FakeResp()

        def close(self) -> None:
            self.is_closed = True

    monkeypatch.setattr("worker.llm_client.httpx.Client", FakeHttpxClient)
    cfg = resolve_llm_config(api_key="k", base_url="http://localhost:11434/v1", model="m")
    client = LLMClient(cfg, inter_call_delay=0.0)
    client.chat_completion([{"role": "user", "content": "one"}])
    client.chat_completion([{"role": "user", "content": "two"}])
    assert len(created_clients) == 1
    assert created_clients[0].calls == 2
    client.close()


def test_provenance_blocks_dunder_and_preserves_exhibit_refs():
    dossier = EconometricDossier(
        dataset_name="sales",
        total_rows=10,
        total_cols=2,
        domain_archetype="general_economic",
        identification_regime=IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE,
        schema_mapping=EconomicSchemaMapping(),
    )
    ok, val = resolve_dossier_path(dossier, "__class__.__init__.__globals__")
    assert ok is False and val is None
    ok_priv, _ = resolve_dossier_path(dossier, "_private_attr")
    assert ok_priv is False

    spec = DeliverableSpec(
        title="Report {{dossier.dataset_name}}",
        sections=[
            DeliverableSection(
                heading="Sec 1",
                paragraphs=["Rows: {{dossier.total_rows}}"],
                exhibit_refs=[1],
            )
        ],
    )
    resolved = resolve_deliverable_spec(spec, dossier)
    assert resolved.sections[0].exhibit_refs == [1]


def test_html_template_and_eda1_escape_untrusted_inputs(tmp_path: Path):
    html_out = build_mckinsey_html(
        title="<script>alert(1)</script>",
        kpis=[{"label": "<img src=x onerror=alert(2)>", "val": "100", "main": "100", "sub": "<b>sub</b>"}],
        narrative_html="<p>Body</p>",
        exhibits=[],
        author="<script>evil()</script>",
        lang="en",
        audience_profile="custom",
        custom_domain="<svg onload=alert(3)>",
    )
    assert "<script>alert(1)</script>" not in html_out
    assert "<img src=x onerror=alert(2)>" not in html_out
    assert "<script>evil()</script>" not in html_out
    assert "<svg onload=alert(3)>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out

    df = pd.DataFrame({
        "spend": [10.0, 20.0, 30.0, 40.0],
        "<script>bad_col</script>": ["<img src=x>", "ok", "ok", "ok"],
        "target": [0, 1, 0, 1],
    })
    csv_path = tmp_path / "xss.csv"
    df.to_csv(csv_path, index=False)

    captured_html: Dict[str, str] = {}

    def fake_compile(h_path: Path, p_path: Path) -> bool:
        captured_html["content"] = h_path.read_text(encoding="utf-8")
        p_path.write_bytes(b"%PDF-1.4 mock")
        return True

    reporter = ExecutiveReporter(output_dir=tmp_path)
    import worker.reporting.reporter as rep_mod
    orig_compile = rep_mod.compile_pdf
    rep_mod.compile_pdf = fake_compile
    try:
        reporter.generate_eda1_report(csv_path, author="<script>a</script>")
    finally:
        rep_mod.compile_pdf = orig_compile

    assert "<script>bad_col</script>" not in captured_html["content"]
    assert "<script>a</script>" not in captured_html["content"]


def test_chart_dispatcher_discontinuity_and_string_metrics_and_thread_safety():
    df = pd.DataFrame({
        "discount_rate": [0.05, 0.10, 0.25, 0.30, 0.15, 0.35],
        "churn_risk": [0, 0, 1, 1, 0, 1],
        "segment": ["A", "A", "B", "B", "C", "C"],
        "rev_str": ["100", "200", "300", "400", "500", "600"],
    })
    tk = ChartToolkit()
    profile = {"domain": "sales", "metric_col": "rev_str", "group_col": "segment", "metric_unit": "€"}
    exhibits = parse_and_generate_charts(
        tk,
        [{"type": "discontinuity_threshold", "metric_col": "discount_rate", "risk_col": "churn_risk", "threshold": 0.20}],
        df,
        profile,
        lang="en",
    )
    assert len(exhibits) == 1
    assert "svg_b64" in exhibits[0]

    cat_res = tk.plot_category_ranking(df, "segment", "rev_str")
    assert "chart" in cat_res

    errors: List[Exception] = []

    def worker_fn() -> None:
        try:
            res = tk.plot_horizontal_ranking(df, "segment", "rev_str")
            assert "svg_b64" in res
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker_fn) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_data_alignment_resolves_non_mining_context_filenames(tmp_path: Path, monkeypatch):
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=10, freq="D"),
        "ret": np.linspace(0.01, 0.05, 10),
    })
    engine = DataAlignmentEngine(storage_dir=tmp_path)
    report = engine.audit_alignment(df, context="macro_europe")
    assert report.fully_aligned is False

    saved_paths: List[Path] = []

    class FakeAcq:
        def __init__(self, headless: bool = True):
            pass

        def fetch_yahoo_historical(self, ticker: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
            return pd.DataFrame({"date": pd.date_range("2024-01-01", "2026-01-01", freq="D"), "close": 1.1})

        def save_acquired_data(self, data: pd.DataFrame, output_path: Path, source_label: str = "") -> Dict[str, Any]:
            saved_paths.append(output_path.name)
            output_path.write_text("dummy", encoding="utf-8")
            data.to_parquet(output_path, index=False)
            return {"status": "ok"}

        def close(self) -> None:
            pass

    monkeypatch.setattr("worker.data_acquisition.WebDataAcquisition", FakeAcq)
    updated = engine.reconcile_and_acquire(report, auto_fetch=True)
    assert set(saved_paths) == {"stoxx50_europe.parquet", "eurusd_fx.parquet"}
    assert updated.fully_aligned is True


def test_profiler_handles_bool_nan_friction_empty_audit_and_target_recipe():
    df_bool = pd.DataFrame({
        "predicted_probability": [0.1, 0.8, 0.2, 0.9],
        "predicted_class": [0, 1, 0, 1],
        "monthly_spend": [50.0, 120.0, 60.0, 140.0],
        "support_tickets": [0, np.nan, 1, 4],
        "is_vip": [True, False, True, False],
    })
    prof = DataProfiler.detect_dataset_profile(df_bool)
    kpis = DataProfiler.build_dynamic_kpis(df_bool, prof)
    assert len(kpis) == 5

    dossier = DataProfiler.build_full_eda1_dossier(df_bool)
    assert dossier["modeling_recipe"]["target_column"] not in dossier["modeling_recipe"]["features_to_exclude"]

    df_empty_audit = pd.DataFrame({"problem_type": pd.Series([], dtype="object"), "note": pd.Series([], dtype="object")})
    prof_empty = DataProfiler.detect_dataset_profile(df_empty_audit)
    kpis_empty = DataProfiler.build_dynamic_kpis(df_empty_audit, prof_empty)
    assert len(kpis_empty) == 5


def test_taxonomy_handles_sorted_cols_large_ids_and_keyword_boundaries(tmp_path: Path):
    rows = 600
    df = pd.DataFrame({
        "country": ["IT"] * 300 + ["DE"] * 300,
        "entity_num": list(range(1, rows + 1)),
        "comparison_val": np.linspace(1850.0, 2050.0, rows),
        "pilot_score": np.linspace(1900, 2000, rows).astype(int),
        "corporate_tax": np.linspace(100.0, 500.0, rows),
    })
    ledger = SemanticLedger(tmp_path / "ledger.json")
    mapper = SemanticSchemaMapper(ledger=ledger)
    mapping = mapper.map_dataframe(df, sample_rows=200, enable_ledger=True)

    assert mapping.assignments["country"].role != EconomicRole.METADATA_OR_NOISE
    assert mapping.assignments["entity_num"].role == EconomicRole.ENTITY_ID
    assert mapping.assignments["comparison_val"].role != EconomicRole.ENTITY_ID
    assert mapping.assignments["pilot_score"].role != EconomicRole.TIME_INDEX
    assert mapping.assignments["corporate_tax"].role != EconomicRole.ECONOMIC_RATIO


def test_econometrics_sensitivity_and_ml_edge_cases():
    rng = np.random.default_rng(123)
    n = 60
    df = pd.DataFrame({
        "y": rng.normal(10, 2, n),
        "x1": rng.normal(0, 1, n),
        "x2": rng.normal(0, 1, n),
        "const_col": np.ones(n),
        "cl": np.repeat(np.arange(10), 6),
    })
    vif = compute_vif_table(df, ["x1", "x2", "const_col"])
    assert len(vif) == 2

    df_inf = df.copy()
    df_inf.loc[0, "x1"] = np.inf
    ols = compute_ols_robust(df_inf, "y", ["x1", "x2"], cluster_col="x1")
    assert ols is not None and ols.n_obs == n - 1

    curve = compute_specification_curve(
        df,
        dependent_var="y",
        treatment_var="x1",
        candidate_controls=["x2", "const_col"],
        max_control_subsets=2,
    )
    assert curve is not None
    assert any(set(s.controls) == {"x2", "const_col"} for s in curve.specifications)

    _, delta_exact, _, zero_excl = compute_oster_bounds(1.0, 0.5, 2.0, 1.0)
    assert delta_exact is not None and zero_excl is True

    df_const_cluster = pd.DataFrame({"a": [1.0] * 20, "b": [2.0] * 20})
    res_km = compute_unsupervised_clustering(df_const_cluster, feature_cols=["a", "b"], k_range=(2, 3))
    assert res_km.optimal_k == 1

    df_clf = pd.DataFrame({
        "y": ["No"] * 29 + ["Yes"],
        "f1": np.linspace(0, 1, 30),
        "f2": rng.normal(0, 1, 30),
    })
    res_clf = compute_supervised_classification(df_clf, "y", feature_cols=["f1", "f2"])
    assert res_clf.roc_auc >= 0.0

    df_sup_c = pd.DataFrame({
        "y": [1] * 15 + [2] * 15,
        "f1": np.concatenate([np.zeros(15), np.ones(15)]),
        "f2": rng.normal(0, 1, 30),
    })
    res_sup = compute_supervised_clustering(df_sup_c, "y", feature_cols=["f1", "f2"])
    assert res_sup.num_segments >= 1


def test_analytics_and_research_questions_fixes():
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    df_ts = pd.DataFrame({"dt": dates, "val": np.linspace(100, 150, 30)})
    res_daily = compute_time_series_analysis(df_ts, "dt", "val", freq="daily", lang="en")
    assert res_daily.total_periods == 30
    res_weekly = compute_time_series_analysis(df_ts, "dt", "val", freq="weekly", lang="en")
    assert len({pt.period for pt in res_weekly.history}) == len(res_weekly.history)

    df_rfm = pd.DataFrame({
        "cid": ["A", "B", "C", "D", "A", "B"],
        "dt": pd.date_range("2025-01-01", periods=6, freq="D"),
        "amt": ["100", "200", "300", "400", "50", "75"],
    })
    rfm = compute_rfm_analysis(df_rfm, "cid", "dt", "amt", lang="en")
    assert rfm.total_entities == 4

    proto = create_default_protocol("commercial")
    dossier = EconometricDossier(
        dataset_name="sales",
        total_rows=100,
        total_cols=5,
        domain_archetype="micro_commercial",
        identification_regime=IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE,
        schema_mapping=EconomicSchemaMapping(),
        rfm_analysis=rfm,
        time_series_analysis=res_daily,
        concentration=ConcentrationMetrics(
            dimension_col="cid",
            metric_col="amt",
            hhi_index=2000.0,
            hhi_qualification="moderate",
            top_1_share_pct=30.0,
            top_4_share_pct=80.0,
            top_20_pct_share_pareto=60.0,
            is_pareto_skewed=False,
            gini_coefficient=None,
        ),
    )
    evaluator = ResearchProtocolEvaluator()
    eval_res = evaluator.evaluate(proto, dossier)
    assert len(eval_res.evaluations) == len(proto.research_questions)

    proto_neg = ResearchProtocol(
        study_id="neg_crit",
        title="Negated criterion",
        domain="general",
        business_context="test",
        research_questions=[
            ResearchQuestion(
                id="RQ1",
                title="Gini check",
                question="Is Gini below 0.2?",
                type=ResearchQuestionType.DESCRIPTIVE,
                target_variable="amt",
                null_hypothesis="H0",
                alternative_hypothesis="H1",
                falsification_criteria=[
                    FalsificationCriterion(metric="gini_coefficient", operator=">", threshold=0.5, reject_null_if=False)
                ],
                recommended_estimator="gini_concentration",
            )
        ],
    )
    dossier.concentration.gini_coefficient = 0.25
    res_neg = evaluator.evaluate(proto_neg, dossier)
    assert res_neg.evaluations[0].verdict == QuestionEvaluationVerdict.CONFIRMED


def test_panel_and_timeseries_edge_cases(monkeypatch):
    rng_p = np.random.default_rng(42)
    rows = []
    for e in range(4):
        for t in range(1, 12):
            x1_val = float(t + rng_p.normal(0, 0.5))
            x2_val = float(e * 0.3 + rng_p.normal(0, 0.5))
            rows.append({"ent": f"E{e}", "t": t, "y": float(e + 2 * x1_val - x2_val + rng_p.normal(0, 0.1)), "x1": x1_val, "x2": x2_val})
    df_p = pd.DataFrame(rows)
    clean_p, struct = prepare_panel_frame(df_p, "ent", "t", "y", ["x1", "x2"])
    # Simulate estimate_within_fe dropping one collinear regressor
    import worker.panel.heterogeneous as het_mod
    orig_fe = het_mod.estimate_within_fe

    def fe_subset(*args: Any, **kwargs: Any) -> Any:
        res = orig_fe(*args, **kwargs)
        if res is not None:
            res[0].coefficients = res[0].coefficients[:1]
        return res

    monkeypatch.setattr(het_mod, "estimate_within_fe", fe_subset)
    py = run_pesaran_yamagata_test(clean_p, struct, "y", ["x1", "x2"])
    assert py is not None

    df_dup = pd.concat([df_p, df_p.iloc[[0]]], ignore_index=True)
    cd = compute_pesaran_cd(df_dup, "ent", "t", "y")
    assert cd is not None

    t_vals = np.arange(40, dtype=float)
    trend_y = 2.0 + 0.5 * t_vals
    kpss_res = _safe_kpss(trend_y, spec="ct")
    assert np.isfinite(kpss_res.statistic) and np.isfinite(kpss_res.p_value)

    df_const_ts = pd.DataFrame({"dt": pd.date_range("2025-01-01", periods=40, freq="D"), "y": trend_y})
    arma = run_univariate_arma(df_const_ts, "dt", "y", max_p=1, max_q=1, d=1)
    assert all(np.isfinite(v) for v in arma.acf_values)

    rng = np.random.default_rng(7)
    df_multi = pd.DataFrame({
        "dt": pd.date_range("2020-01-01", periods=45, freq="ME"),
        "y": np.cumsum(rng.normal(0, 1, 45)) + 50.0,
        "x_noise": rng.normal(0, 1, 45),
    })
    multi_res = run_multivariate_timeseries(df_multi, "dt", "y", ["x_noise"], max_lags=2)
    assert multi_res.ardl_bounds_test is not None

    with pytest.raises(ValueError, match="regressore"):
        run_multivariate_timeseries(df_multi, "dt", "y", [])

    # Also verify empty dl_lags list handling directly
    from worker.timeseries.stationarity import diagnose_stationarity
    profs = {c: diagnose_stationarity(df_multi[c].values, name=c) for c in ("y", "x_noise")}
    ardl = estimate_ardl_bounds_test(df_multi[["y", "x_noise"]], "y", ["x_noise"], stationarity_profiles=profs, max_ar_lags=2, max_dl_lags=2)
    assert ardl is not None
    irf = compute_ardl_irf_comparison(df_multi[["y", "x_noise"]], "y", ["x_noise"], stationarity_profiles=profs, max_lags=2)
    assert irf is not None
