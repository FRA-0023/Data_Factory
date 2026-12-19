"""
Test di integrazione e unita per lo Stadio 1 (Provenance Interpolation, Anti-Ghost Numerico,
Gate Epistemici di Identificazione) e lo Stadio 2 (Specification Curve, Oster 2019 e Charting).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from worker.charts import ChartToolkit
from worker.contracts import (
    DeliverableSection,
    DeliverableSpec,
    DynamicKPIItem,
    EconometricExhibitPlan,
    FalsificationCriterion,
    IdentificationRegime,
    QuestionEvaluationVerdict,
    ResearchProtocol,
    ResearchQuestion,
    ResearchQuestionType,
    RoadmapItem,
)
from worker.econometric_engine import EconometricEngine
from worker.factory_cli import main as cli_main
from worker.provenance import (
    interpolate_text,
    resolve_deliverable_spec,
    resolve_dossier_path,
)
from worker.quality_gate import verify_deliverable_spec
from worker.reporting.chart_dispatcher import parse_and_generate_charts
from worker.research_questions import (
    ResearchProtocolCompiler,
    ResearchProtocolEvaluator,
)
from worker.sensitivity import compute_oster_bounds, compute_specification_curve
from worker.taxonomy import SemanticSchemaMapper


def _build_synthetic_sales_df(seed: int = 42, n: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    segment = rng.choice(["Enterprise", "MidMarket", "SMB", "Public", "Retail"], size=n)
    discount = rng.uniform(0.02, 0.35, size=n)
    tenure = rng.uniform(1.0, 10.0, size=n)
    revenue = 1200.0 - 850.0 * discount + 45.0 * tenure + rng.normal(0.0, 35.0, size=n)
    return pd.DataFrame({
        "segment": segment,
        "discount": discount,
        "tenure": tenure,
        "revenue": revenue,
    })


def test_provenance_resolution_and_formatting_it_en():
    df = _build_synthetic_sales_df()
    mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="synthetic_sales", lang="it")
    dossier = EconometricEngine.attach_quasi_experimental(
        dossier,
        df,
        ols={"dependent": "revenue", "predictors": ["discount", "tenure"]},
        lang="it",
    )

    ok_idx, r2_val = resolve_dossier_path(dossier, "ols_models[0].r_squared")
    assert ok_idx is True and r2_val > 0.5

    ok_key, coef_est = resolve_dossier_path(dossier, "ols_models[0].coefficients[discount].estimate")
    assert ok_key is True and coef_est < -700.0

    ok_bad, bad_val = resolve_dossier_path(dossier, "ols_models[0].coefficients[non_esiste].estimate")
    assert ok_bad is False and bad_val is None

    spec = DeliverableSpec(
        title="Analisi dei ricavi su {{dossier.total_rows}} contratti commerciali",
        lang="it",
        identification_regime=dossier.identification_regime,
        kpis=[
            DynamicKPIItem(
                label="Elasticita sconto",
                sub="Stima OLS robusta",
                value="{{dossier.ols_models[0].coefficients[discount].estimate|.2f}}",
            )
        ],
        sections=[
            DeliverableSection(
                heading="Evidenza empirica sui margini",
                paragraphs=[
                    "Su {{dossier.total_rows}} osservazioni validate, la pendenza associata allo sconto "
                    "risulta pari a {{dossier.ols_models[0].coefficients[discount].estimate|.2f}} "
                    "con bonta di adattamento R2 = {{dossier.ols_models[0].r_squared|.3f}} "
                    "e intervallo di confidenza al 95%."
                ],
            ),
            DeliverableSection(
                heading="Stabilita lungo le specificazioni",
                paragraphs=[
                    "La curva delle specificazioni su {{dossier.sensitivity_analysis.n_specifications}} modelli "
                    "mostra una concordanza di segno pari a {{dossier.sensitivity_analysis.share_same_sign_pct|pct}}."
                ],
            ),
        ],
        roadmap=[
            RoadmapItem(
                lever="Governance scontistica",
                prescription="Ancorare le soglie commerciali alla mediana osservata nel portafoglio.",
            ),
            RoadmapItem(
                lever="Monitoraggio trimestrale",
                prescription="Verificare la tenuta dei contratti ad alta anzianita.",
            ),
        ],
    )

    gate_report = verify_deliverable_spec(spec, dossier)
    assert gate_report["passed"] is True, gate_report["issues"]

    resolved_it = resolve_deliverable_spec(spec, dossier)
    assert "{{" not in resolved_it.sections[0].paragraphs[0]
    assert "," in resolved_it.kpis[0].value

    en_text, unresolved = interpolate_text(
        "Estimated slope is {{dossier.ols_models[0].coefficients[discount].estimate|.2f}}",
        dossier,
        lang="en",
    )
    assert not unresolved
    assert "." in en_text


def test_unresolved_provenance_pointer_blocked():
    df = _build_synthetic_sales_df()
    mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="sales")

    spec = DeliverableSpec(
        title=" Sintesi direzionale sul portafoglio clienti",
        lang="it",
        sections=[
            DeliverableSection(
                heading="Quadro generale",
                paragraphs=["Il parametro stimato vale {{dossier.ols_models[9].r_squared}}."],
            ),
            DeliverableSection(
                heading="Implicazioni operative",
                paragraphs=["Mantenere il presidio sui segmenti principali del portafoglio."],
            ),
        ],
        roadmap=[
            RoadmapItem(lever="Controllo", prescription="Revisione periodica dei listini."),
            RoadmapItem(lever="Audit", prescription="Verifica trimestrale della tenuta."),
        ],
    )

    res_with_dossier = verify_deliverable_spec(spec, dossier)
    assert res_with_dossier["passed"] is False
    assert any(i["rule"] == "unresolved_provenance_pointer" for i in res_with_dossier["issues"])

    res_without_dossier = verify_deliverable_spec(spec, None)
    assert res_without_dossier["passed"] is False
    assert any(i["rule"] == "unresolved_provenance_pointer" for i in res_without_dossier["issues"])


def test_anti_ghost_numeric_gate_currency_stats_and_pct():
    df = _build_synthetic_sales_df()
    mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="sales")

    spec = DeliverableSpec(
        title="Analisi della redditivita commerciale",
        lang="it",
        identification_regime=IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE,
        sections=[
            DeliverableSection(
                heading="Anomalie inventate",
                paragraphs=[
                    "L'emorragia occulta ammonta a € 9.876,50 con coefficiente beta = -0,9123 "
                    "e concentrazione del 88,7% sul portafoglio."
                ],
            ),
            DeliverableSection(
                heading="Secondo blocco",
                paragraphs=["Il p-value = 0.00077 suggerisce una divergenza marcata."],
            ),
        ],
        roadmap=[
            RoadmapItem(lever="Revisione", prescription="Controllo delle scontistiche fuori soglia."),
            RoadmapItem(lever="Presidio", prescription="Allineamento degli incentivi di rete."),
        ],
    )

    report = verify_deliverable_spec(spec, dossier)
    assert report["passed"] is False
    ghost_details = [i["detail"] for i in report["issues"] if i["rule"] == "ghost_statistic"]
    assert len(ghost_details) >= 3


def test_did_pretrend_failure_degrades_regime_and_blocks_rq_confirmation():
    rng = np.random.default_rng(123)
    rows = []
    for unit_id in range(40):
        is_treated_group = unit_id >= 20
        for t in [1, 2, 3]:
            # Divergenza marcata gia tra t=1 e t=2 (prima del trattamento in t=3)
            pre_drift = (6.0 * t) if is_treated_group else 0.0
            treat_active = 1 if (is_treated_group and t == 3) else 0
            post_effect = 15.0 if treat_active else 0.0
            y = 50.0 + pre_drift + post_effect + rng.normal(0.0, 0.8)
            rows.append({
                "firm_id": f"F_{unit_id:02d}",
                "year": t,
                "treated": treat_active,
                "margin": y,
            })
    df = pd.DataFrame(rows)
    mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="did_panel")
    dossier.identification_regime = IdentificationRegime.QUASI_EXPERIMENTAL

    dossier = EconometricEngine.attach_quasi_experimental(
        dossier,
        df,
        did={"outcome": "margin", "unit": "firm_id", "time": "year", "treatment": "treated"},
    )

    assert dossier.cohort_did is not None
    assert dossier.cohort_did.parallel_trends_plausible is False
    assert dossier.identification_regime == IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE
    assert any(
        d.estimator == "callaway_santanna_did" and d.assumption_name == "parallel_pre_trends" and not d.passed
        for d in dossier.identification_diagnostics
    )

    protocol = ResearchProtocol(
        study_id="STUDY_DID",
        title="Valutazione DiD",
        domain="general_economic",
        business_context="Verifica tenuta margini su panel imprese.",
        research_questions=[
            ResearchQuestion(
                id="RQ_DID_1",
                title="Impatto causale del programma sui margini",
                question="Il programma produce un incremento causale netto sui margini?",
                type=ResearchQuestionType.CAUSAL_INFERENCE,
                null_hypothesis="ATT pari a zero",
                alternative_hypothesis="ATT positivo sui margini",
                target_variable="margin",
                treatment_or_exposure="treated",
                recommended_estimator="callaway_santanna_did",
            )
        ],
    )
    eval_report = ResearchProtocolEvaluator().evaluate(protocol, dossier)
    assert eval_report.evaluations[0].verdict == QuestionEvaluationVerdict.INCONCLUSIVE


def test_rdd_manipulation_warning_degrades_regime_and_blocks_rq():
    rng = np.random.default_rng(77)
    # Forte accumulo artificiale appena a destra della soglia zero (manipolazione del running score)
    left_x = rng.uniform(-1.0, -0.02, size=35)
    right_x = np.concatenate([rng.uniform(0.001, 0.15, size=180), rng.uniform(0.15, 1.0, size=60)])
    running = np.concatenate([left_x, right_x])
    outcome = 10.0 + 2.0 * running + 8.0 * (running >= 0.0) + rng.normal(0.0, 0.5, size=len(running))
    df = pd.DataFrame({"score": running, "outcome": outcome})

    mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="rdd_bunching")
    dossier.identification_regime = IdentificationRegime.QUASI_EXPERIMENTAL

    dossier = EconometricEngine.attach_quasi_experimental(
        dossier,
        df,
        rdd={"outcome": "outcome", "running": "score", "cutoff": 0.0, "bandwidth": 0.25},
    )

    assert dossier.local_rdd is not None
    assert dossier.local_rdd.manipulation_warning is True
    assert dossier.identification_regime == IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE

    protocol = ResearchProtocol(
        study_id="STUDY_RDD",
        title="Valutazione RDD",
        domain="general_economic",
        business_context="Analisi attorno alla soglia amministrativa.",
        research_questions=[
            ResearchQuestion(
                id="RQ_RDD_1",
                title="Effetto alla soglia di ammissibilita",
                question="Il superamento della soglia genera un salto locale genuino?",
                type=ResearchQuestionType.CAUSAL_INFERENCE,
                null_hypothesis="Salto locale nullo al cutoff",
                alternative_hypothesis="Salto positivo oltre la soglia",
                target_variable="outcome",
                treatment_or_exposure="score",
                recommended_estimator="local_rdd",
            )
        ],
    )
    eval_report = ResearchProtocolEvaluator().evaluate(protocol, dossier)
    assert eval_report.evaluations[0].verdict == QuestionEvaluationVerdict.INCONCLUSIVE


def test_ols_forbidden_collider_blocks_rq_confirmation():
    df = _build_synthetic_sales_df(seed=99)
    df["post_satisfaction"] = 0.5 * df["revenue"] - 100.0 * df["discount"]
    mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
    dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name="collider_check")
    dossier = EconometricEngine.attach_quasi_experimental(
        dossier,
        df,
        ols={"dependent": "revenue", "predictors": ["discount", "tenure", "post_satisfaction"]},
    )

    protocol = ResearchProtocol(
        study_id="STUDY_COLLIDER",
        title="Audit Collider",
        domain="commercial",
        business_context="Verifica condizionamento indebito su variabile post-trattamento.",
        research_questions=[
            ResearchQuestion(
                id="RQ_COLLIDER",
                title="Impatto dello sconto al netto dei controlli pre-trattamento",
                question="Lo sconto riduce i ricavi al netto dell'anzianita contrattuale?",
                type=ResearchQuestionType.CAUSAL_INFERENCE,
                null_hypothesis="Effetto nullo dello sconto",
                alternative_hypothesis="Effetto negativo dello sconto sui ricavi",
                target_variable="revenue",
                treatment_or_exposure="discount",
                covariates=["tenure"],
                forbidden_controls=["post_satisfaction"],
                recommended_estimator="ols_hc3",
            )
        ],
    )
    eval_report = ResearchProtocolEvaluator().evaluate(protocol, dossier)
    assert eval_report.evaluations[0].verdict == QuestionEvaluationVerdict.INCONCLUSIVE


def test_oster_bounds_and_specification_curve_unconfounded_robust():
    rng = np.random.default_rng(2026)
    n = 240
    clusters = rng.choice([f"C{i}" for i in range(8)], size=n)
    d = rng.normal(0.0, 1.0, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    y = 2.5 * d + 1.4 * x1 - 1.1 * x2 + rng.normal(0.0, 0.7, size=n)
    collider = 0.8 * y + 0.9 * d + rng.normal(0.0, 0.2, size=n)

    df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2, "collider": collider, "cluster_id": clusters})
    curve = compute_specification_curve(
        df,
        dependent_var="y",
        treatment_var="d",
        candidate_controls=["x1", "x2", "collider"],
        forbidden_controls=["collider"],
        cluster_col="cluster_id",
    )

    assert curve is not None
    assert all("collider" not in s.controls for s in curve.specifications)
    assert curve.share_same_sign_pct == 100.0
    assert curve.zero_excluded_from_identified_set is True
    assert curve.oster_delta is not None and abs(curve.oster_delta) > 1.0
    assert curve.robustness_verdict == "ROBUST"


def test_specification_curve_confounded_detects_vulnerability():
    rng = np.random.default_rng(314)
    n = 250
    confounder = rng.normal(0.0, 1.0, size=n)
    d = 1.6 * confounder + rng.normal(0.0, 0.55, size=n)
    y = 0.04 * d + 3.2 * confounder + rng.normal(0.0, 0.5, size=n)
    df = pd.DataFrame({"y": y, "d": d, "confounder": confounder})

    r_max, delta, beta_star, zero_excl = compute_oster_bounds(
        beta_uncontrolled=1.80,
        r2_uncontrolled=0.55,
        beta_controlled=0.05,
        r2_controlled=0.92,
    )
    assert r_max == 1.0
    assert delta is not None and abs(delta) < 1.0
    assert beta_star is not None and beta_star < 0.0
    assert zero_excl is False

    curve = compute_specification_curve(
        df,
        dependent_var="y",
        treatment_var="d",
        candidate_controls=["confounder"],
    )
    assert curve is not None
    assert curve.zero_excluded_from_identified_set is False
    assert curve.robustness_verdict in ("UNOBSERVABLE_VULNERABLE", "FRAGILE_SIGN_FLIP", "SENSITIVE_TO_CONTROLS")


def test_plot_specification_curve_dual_vector_export_and_dispatcher():
    df = _build_synthetic_sales_df(seed=11)
    curve = compute_specification_curve(
        df,
        dependent_var="revenue",
        treatment_var="discount",
        candidate_controls=["tenure"],
        cluster_col="segment",
    )
    assert curve is not None

    toolkit = ChartToolkit()
    direct_res = toolkit.plot_specification_curve(curve)
    assert "chart" in direct_res and len(direct_res["chart"]) > 500
    assert "svg" in direct_res and "<svg" in direct_res["svg"]
    assert "svg_b64" in direct_res

    exhibit_plan = EconometricExhibitPlan(
        type="specification_curve",
        primary_col="revenue",
        secondary_col="discount",
        cols=["tenure"],
        group_col="segment",
        title="Figura 1: Stabilita dell'elasticita allo sconto",
    )
    dispatched = parse_and_generate_charts(
        toolkit,
        [{**exhibit_plan.to_chart_spec(), "spec_curve": curve}],
        df,
        {"metric_col": "revenue", "group_col": "segment"},
    )
    assert len(dispatched) == 1
    assert "svg_b64" in dispatched[0]


def test_cli_sensitivity_and_protocol_compiler_integration(tmp_path: Path):
    df = _build_synthetic_sales_df(seed=55, n=120)
    csv_path = tmp_path / "sales_sens.csv"
    dossier_path = tmp_path / "dossier.json"
    sens_path = tmp_path / "sensitivity.json"
    df.to_csv(csv_path, index=False)

    rc_comp = cli_main(["compute", str(csv_path), "--out", str(dossier_path)])
    assert rc_comp == 0

    rc_sens = cli_main([
        "sensitivity",
        str(csv_path),
        "--dependent", "revenue",
        "--treatment", "discount",
        "--controls", "tenure",
        "--cluster", "segment",
        "--dossier", str(dossier_path),
        "--out", str(sens_path),
    ])
    assert rc_sens == 0
    assert sens_path.exists()

    updated_dossier = json.loads(dossier_path.read_text(encoding="utf-8"))
    assert updated_dossier["sensitivity_analysis"] is not None
    assert updated_dossier["sensitivity_analysis"]["treatment_var"] == "discount"

    protocol = ResearchProtocol(
        study_id="STUDY_SENS",
        title="Protocollo Commerciale",
        domain="commercial",
        business_context="Stima elasticita ricavi allo sconto con diagnostica Oster.",
        research_questions=[
            ResearchQuestion(
                id="RQ_1",
                title="Elasticita ricavi allo sconto",
                question="Lo sconto riduce in modo strutturalmente stabile il ricavo netto?",
                type=ResearchQuestionType.CAUSAL_INFERENCE,
                null_hypothesis="Impatto nullo",
                alternative_hypothesis="Impatto negativo",
                target_variable="revenue",
                treatment_or_exposure="discount",
                covariates=["tenure"],
                forbidden_controls=["post_churn"],
                recommended_estimator="ols_hc3",
                falsification_criteria=[
                    FalsificationCriterion(
                        metric="oster_delta",
                        operator=">=",
                        threshold=1.0,
                        rationale="Stabilita minima ai non osservabili secondo Oster (2019).",
                    )
                ],
            )
        ],
    )
    plan = ResearchProtocolCompiler().compile(protocol, dataset_path=str(csv_path))
    robust_task = next(
        t for p in plan.phases for t in p.tasks if t.task_id == "TASK_4_1_ROBUSTNESS"
    )
    assert robust_task.cli_command.startswith("python worker/factory_cli.py sensitivity")
    assert '--forbidden "post_churn"' in robust_task.cli_command
