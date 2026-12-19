"""
Suite di Test per il Modulo di Formalizzazione delle Domande di Ricerca e Compilatore Operativo.
Verifica:
1. Generazione e validazione dei template di ResearchProtocol (mining, commercial, general).
2. Compilazione deterministica del protocollo in ResearchExecutionPlan a 5 fasi esecutive.
3. Valutazione oggettiva contro EconometricDossier con verdetti CONFIRMED, FALSIFIED, INCONCLUSIVE.
4. Funzionamento dei comandi CLI `protocol init`, `protocol compile`, `protocol evaluate`.
"""

import json

import pytest

from worker.contracts import (
    EconometricDossier,
    EconomicSchemaMapping,
    FalsificationCriterion,
    IdentificationRegime,
    RegressionCoefficient,
    OLSRegressionResult,
    QuestionEvaluationVerdict,
    ResearchProtocol,
    ResearchQuestion,
    ResearchQuestionType,
    UnitEconomicsResult,
    CategoryMarginBreakdown,
)
from worker.factory_cli import build_parser
from worker.research_questions import (
    ResearchProtocolCompiler,
    ResearchProtocolEvaluator,
    create_default_protocol,
)


@pytest.fixture
def sample_dossier():
    return EconometricDossier(
        dataset_name="sample_sales",
        total_rows=1000,
        total_cols=8,
        domain_archetype="micro_commercial",
        identification_regime=IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE,
        schema_mapping=EconomicSchemaMapping(
            target_metric="sales",
            treatment_var="discount",
        ),
        ols_models=[
            OLSRegressionResult(
                dependent_var="margin_ratio",
                r_squared=0.45,
                adj_r_squared=0.44,
                n_obs=1000,
                se_type="HC3",
                coefficients=[
                    RegressionCoefficient(
                        term="const",
                        estimate=0.35,
                        std_error=0.02,
                        t_stat=17.5,
                        p_value=0.0001,
                        ci95_low=0.31,
                        ci95_high=0.39,
                    ),
                    RegressionCoefficient(
                        term="discount",
                        estimate=-0.42,
                        std_error=0.08,
                        t_stat=-5.25,
                        p_value=0.0001,
                        ci95_low=-0.58,
                        ci95_high=-0.26,
                    ),
                ],
            )
        ],
        unit_economics=UnitEconomicsResult(
            revenue_col="sales",
            total_revenue=150000.0,
            total_cogs=90000.0,
            overall_gross_margin=60000.0,
            overall_margin_ratio_pct=40.0,
            discount_elasticity_r=-0.45,
            top_categories=[
                CategoryMarginBreakdown(
                    category="Electronics",
                    total_revenue=80000.0,
                    total_cogs=45000.0,
                    gross_margin=35000.0,
                    margin_ratio_pct=43.75,
                    volume_units=1000.0,
                    margin_per_unit=35.0,
                    pareto_cumulative_margin_pct=58.33,
                )
            ],
            summary_text="Margine complessivo del 40.0% con elasticita degli sconti a -0.45.",
        ),
        ground_truth_facts=["Margine complessivo pari a 40.0%."],
        sample_sha256="abc123sha256",
    )


def test_create_default_protocol():
    for ctx in ["mining", "commercial", "general"]:
        proto = create_default_protocol(ctx)
        assert isinstance(proto, ResearchProtocol)
        assert len(proto.research_questions) >= 1
        for rq in proto.research_questions:
            assert rq.id.startswith("RQ")
            assert len(rq.title) > 0
            assert len(rq.question) > 0
            assert rq.null_hypothesis != ""
            assert rq.alternative_hypothesis != ""
            assert rq.recommended_estimator != ""


def test_compile_protocol_to_execution_plan():
    proto = create_default_protocol("commercial")
    compiler = ResearchProtocolCompiler()
    plan = compiler.compile(
        protocol=proto,
        dataset_path="data/sample_sales.csv",
        output_clean_path="results/test_clean.parquet",
        output_dossier_path="results/test_dossier.json",
    )

    assert plan.study_id == proto.study_id
    assert plan.total_phases >= 4
    assert plan.total_tasks >= 5

    # Verifica presenza delle fasi standard
    phase_ids = [p.phase_id for p in plan.phases]
    assert "PHASE_1_HYGIENE" in phase_ids
    assert "PHASE_3_ESTIMATION" in phase_ids
    assert "PHASE_4_ROBUSTNESS" in phase_ids
    assert "PHASE_5_DELIVERABLE" in phase_ids

    # Verifica che ogni task abbia comandi deterministici validi
    for phase in plan.phases:
        for task in phase.tasks:
            assert task.cli_command.startswith("python worker/factory_cli.py")
            assert len(task.success_criteria) > 0
            assert task.action_type in [
                "CONTRACT_CLEANING",
                "DATA_ACQUISITION",
                "TEMPORAL_ALIGNMENT",
                "ECONOMETRIC_ESTIMATION",
                "ROBUSTNESS_AUDIT",
                "DELIVERABLE_SYNTHESIS",
            ]


def test_evaluate_protocol_confirmed(sample_dossier):
    proto = ResearchProtocol(
        study_id="margin_discount_test",
        title="Test Impatto Sconti su Margini",
        domain="commercial_retail",
        business_context="Verifica empirica dell'elasticita degli sconti sui margini.",
        research_questions=[
            ResearchQuestion(
                id="RQ1",
                title="Erosione Margine da Sconto Commerciale",
                question="Lo sconto riduce significativamente la marginalita operativa?",
                type=ResearchQuestionType.DIAGNOSTIC_ASSOCIATIVE,
                target_variable="margin_ratio",
                treatment_or_exposure="discount",
                null_hypothesis="Lo sconto non ha effetto sul margine.",
                alternative_hypothesis="Lo sconto riduce significativamente il margine.",
                falsification_criteria=[
                    FalsificationCriterion(
                        metric="p_value",
                        operator="<",
                        threshold=0.05,
                        reject_null_if=True,
                    ),
                    FalsificationCriterion(
                        metric="ols_coefficient_beta",
                        operator="<",
                        threshold=0.0,
                        reject_null_if=True,
                    ),
                ],
                recommended_estimator="ols_hc3",
            )
        ],
    )

    evaluator = ResearchProtocolEvaluator()
    evaluation = evaluator.evaluate(proto, sample_dossier)

    assert evaluation.all_confirmed is True
    assert len(evaluation.evaluations) == 1
    res = evaluation.evaluations[0]
    assert res.verdict == QuestionEvaluationVerdict.CONFIRMED
    assert res.observed_statistic == -0.42
    assert res.p_value == 0.0001
    assert "confermata dai dati" in res.executive_statement


def test_evaluate_protocol_falsified(sample_dossier):
    proto = ResearchProtocol(
        study_id="margin_positive_test",
        title="Test Aumento Margini da Sconto",
        domain="commercial_retail",
        business_context="Ipotesi contro-intuitiva di aumento margini.",
        research_questions=[
            ResearchQuestion(
                id="RQ1",
                title="Aumento Margine da Sconto",
                question="Lo sconto aumenta il margine operativo?",
                type=ResearchQuestionType.DIAGNOSTIC_ASSOCIATIVE,
                target_variable="margin_ratio",
                treatment_or_exposure="discount",
                null_hypothesis="Lo sconto non aumenta il margine.",
                alternative_hypothesis="Lo sconto aumenta il margine (beta > 0).",
                falsification_criteria=[
                    FalsificationCriterion(
                        metric="ols_coefficient_beta",
                        operator=">",
                        threshold=0.0,
                        reject_null_if=True,
                    )
                ],
                recommended_estimator="ols_hc3",
            )
        ],
    )

    evaluator = ResearchProtocolEvaluator()
    evaluation = evaluator.evaluate(proto, sample_dossier)

    assert evaluation.all_confirmed is False
    res = evaluation.evaluations[0]
    assert res.verdict == QuestionEvaluationVerdict.FALSIFIED
    assert "non trova riscontro nei dati" in res.executive_statement


def test_evaluate_protocol_inconclusive():
    empty_dossier = EconometricDossier(
        dataset_name="empty_test",
        total_rows=10,
        total_cols=2,
        domain_archetype="general_economic",
        identification_regime=IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE,
        schema_mapping=EconomicSchemaMapping(target_metric="sales"),
    )

    proto = create_default_protocol("general")
    evaluator = ResearchProtocolEvaluator()
    evaluation = evaluator.evaluate(proto, empty_dossier)

    assert evaluation.all_confirmed is False
    assert evaluation.evaluations[0].verdict == QuestionEvaluationVerdict.INCONCLUSIVE


def test_cli_protocol_commands(tmp_path):
    parser = build_parser()

    # 1. Test `protocol init`
    proto_out = tmp_path / "protocol_init.json"
    args_init = parser.parse_args(["protocol", "init", "--context", "commercial", "--out", str(proto_out)])
    assert args_init.func(args_init) == 0
    assert proto_out.exists()
    proto_data = json.loads(proto_out.read_text(encoding="utf-8"))
    assert proto_data["study_id"] == "commercial_margin_erosion_v1"

    # 2. Test `protocol compile`
    plan_out = tmp_path / "plan.json"
    args_compile = parser.parse_args([
        "protocol", "compile", str(proto_out),
        "--dataset", "data/sample_sales.csv",
        "--out", str(plan_out),
    ])
    assert args_compile.func(args_compile) == 0
    assert plan_out.exists()
    plan_data = json.loads(plan_out.read_text(encoding="utf-8"))
    assert plan_data["study_id"] == "commercial_margin_erosion_v1"
    assert plan_data["total_phases"] >= 4

    # 3. Test `protocol evaluate`
    from worker.contracts import EconomicSchemaMapping, EconometricDossier, IdentificationRegime
    dossier_mock = EconometricDossier(
        dataset_name="sample_sales",
        total_rows=100,
        total_cols=5,
        domain_archetype="micro_commercial",
        identification_regime=IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE,
        schema_mapping=EconomicSchemaMapping(target_metric="sales"),
    )
    dossier_out = tmp_path / "dossier.json"
    dossier_out.write_text(dossier_mock.model_dump_json(), encoding="utf-8")

    eval_out = tmp_path / "evaluation.json"
    args_eval = parser.parse_args([
        "protocol", "evaluate", str(proto_out),
        "--dossier", str(dossier_out),
        "--out", str(eval_out),
    ])
    assert args_eval.func(args_eval) == 0
    assert eval_out.exists()
    eval_data = json.loads(eval_out.read_text(encoding="utf-8"))
    assert eval_data["study_id"] == "commercial_margin_erosion_v1"
    assert len(eval_data["evaluations"]) >= 1
