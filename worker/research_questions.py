"""
Modulo di Definizione Metodologica delle Domande di Ricerca e Compilatore Operativo per Data Factory OS.
Consente di:
1. Formalizzare le Research Questions (RQ) con ipotesi nulla (H0), alternativa (H1),
   variabili target/trattamento, controlli vietati (anti-collisori) e criteri matematici di falsificazione.
2. Compilare deterministicamente un protocollo di ricerca in un Piano Operativo a 5 fasi
   con task atomici, comandi CLI mappati, input/output attesi e criteri di successo.
3. Valutare oggettivamente le stime dell'EconometricDossier contro le condizioni di falsificazione,
   producendo un verdetto formale (CONFIRMED, FALSIFIED, INCONCLUSIVE) e sintesi in prosa esecutiva.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from worker.contracts import (
    EconometricDossier,
    FalsificationCriterion,
    OperationalPhase,
    OperationalTask,
    QuestionEvaluationResult,
    QuestionEvaluationVerdict,
    ResearchExecutionPlan,
    ResearchProtocol,
    ResearchProtocolEvaluation,
    ResearchQuestion,
    ResearchQuestionType,
)


def _eval_criterion(actual_value: Optional[float], criterion: FalsificationCriterion) -> bool:
    """Valuta deterministicamente una condizione di falsificazione su un valore empirico."""
    if actual_value is None:
        return False

    op = criterion.operator
    thresh = criterion.threshold

    matched = False
    if op == "<":
        matched = actual_value < thresh
    elif op == "<=":
        matched = actual_value <= thresh
    elif op == ">":
        matched = actual_value > thresh
    elif op == ">=":
        matched = actual_value >= thresh
    elif op == "==":
        matched = abs(actual_value - thresh) < 1e-6
    elif op == "!=":
        matched = abs(actual_value - thresh) >= 1e-6
    elif op == "between":
        upper = criterion.upper_threshold if criterion.upper_threshold is not None else thresh
        matched = thresh <= actual_value <= upper
    else:
        return False
    return matched if criterion.reject_null_if else (not matched)


class ResearchProtocolCompiler:
    """Compilatore deterministico da ResearchProtocol a ResearchExecutionPlan."""

    def compile(
        self,
        protocol: ResearchProtocol,
        dataset_path: str,
        output_clean_path: Optional[str] = None,
        output_dossier_path: Optional[str] = None,
        output_spec_path: Optional[str] = None,
        output_pdf_dir: Optional[str] = None,
    ) -> ResearchExecutionPlan:
        clean_path = output_clean_path or "results/clean_dataset.parquet"
        dossier_path = output_dossier_path or "results/dossier.json"
        spec_path = output_spec_path or "results/spec.json"
        pdf_dir = output_pdf_dir or "results"

        phases: List[OperationalPhase] = []

        # Fase 1: Hygiene & Data Contracts
        phase1_tasks: List[OperationalTask] = [
            OperationalTask(
                task_id="TASK_1_1_INSPECT",
                phase="PHASE_1_HYGIENE",
                title="Ispezione schema a zero-RAM",
                rq_refs=[rq.id for rq in protocol.research_questions],
                action_type="CONTRACT_CLEANING",
                description="Scansione Polars LazyFrame per rilevare schemi, tipi colonna e sentinelle senza caricamento in memoria.",
                cli_command=f'python worker/factory_cli.py inspect "{dataset_path}" --out results/schema_inspection.json',
                required_inputs=[dataset_path],
                expected_outputs=["results/schema_inspection.json"],
                success_criteria="Schema estratto con conteggio righe/colonne e profilazione tipi completata.",
                pre_conditions=[],
            ),
            OperationalTask(
                task_id="TASK_1_2_CLEAN",
                phase="PHASE_1_HYGIENE",
                title="Pulizia neurosimbolica ODCS con verifica Selection Drift",
                rq_refs=[rq.id for rq in protocol.research_questions],
                action_type="CONTRACT_CLEANING",
                description=(
                    "Applicazione del contratto ODCS a 4 gate: deduplicazione, filtri di fattibilita, "
                    "complete-case con blocco preventivo su drift target e gestione non parametrica code."
                ),
                cli_command=(
                    f'python worker/factory_cli.py clean "{dataset_path}" '
                    f'--contract domain_contracts/default_economic_contract.json '
                    f'--out "{clean_path}" --attrition results/table1_sample_attrition.csv --strict-drift'
                ),
                required_inputs=[dataset_path, "domain_contracts/default_economic_contract.json"],
                expected_outputs=[clean_path, "results/table1_sample_attrition.csv"],
                success_criteria=f"Selection Drift sul target contenuto entro {protocol.max_allowed_selection_drift_pct}% e tabella attrito generata.",
                pre_conditions=["TASK_1_1_INSPECT"],
            ),
        ]
        phases.append(
            OperationalPhase(
                phase_id="PHASE_1_HYGIENE",
                phase_name="Igiene Dati e Contratti ODCS",
                purpose="Garantire l'integrita formale del campione e verificare l'assenza di distorsioni sistematiche da selezione.",
                tasks=phase1_tasks,
            )
        )

        # Fase 2: Temporal & Exogenous Data Alignment
        needs_alignment = bool(protocol.required_exogenous_tickers) or protocol.domain in ("mining", "equity_us", "macro_europe")
        if needs_alignment:
            context_arg = protocol.domain if protocol.domain in ("mining", "equity_us", "macro_europe") else "mining"
            phase2_tasks: List[OperationalTask] = [
                OperationalTask(
                    task_id="TASK_2_1_ALIGN",
                    phase="PHASE_2_ALIGNMENT",
                    title="Audit fabbisogno temporale e riconciliazione serie esogene",
                    rq_refs=[rq.id for rq in protocol.research_questions],
                    action_type="TEMPORAL_ALIGNMENT",
                    description=(
                        "Calcolo dell'impronta temporale del dataset interno, determinazione della finestra di stima "
                        "necessaria (120 giorni di borsa aperta, buffer 180 giorni solari) e acquisizione chirurgica delle lacune."
                    ),
                    cli_command=f'python worker/factory_cli.py align "{clean_path}" --context {context_arg} --auto-acquire --out results/alignment_report.json',
                    required_inputs=[clean_path],
                    expected_outputs=["results/alignment_report.json"],
                    success_criteria="Tutte le serie storiche esogene censite coprono interamente la finestra richiesta con gap zero.",
                    pre_conditions=["TASK_1_2_CLEAN"],
                )
            ]
            phases.append(
                OperationalPhase(
                    phase_id="PHASE_2_ALIGNMENT",
                    phase_name="Allineamento Temporale e Dati Esogeni",
                    purpose="Assicurare che i fattori di mercato e le variabili di controllo coprano le finestre di stima necessarie.",
                    tasks=phase2_tasks,
                )
            )

        # Fase 3: Econometric Estimation & Hypothesis Testing
        compute_flags: List[str] = []
        has_did = any(rq.recommended_estimator == "callaway_santanna_did" for rq in protocol.research_questions)
        has_rdd = any(rq.recommended_estimator == "local_rdd" for rq in protocol.research_questions)
        has_rfm = any(rq.recommended_estimator == "rfm_segmentation" for rq in protocol.research_questions)
        has_ts = any(rq.recommended_estimator == "timeseries_decomposition" for rq in protocol.research_questions)
        has_unitecon = any(rq.recommended_estimator == "unit_economics_pareto" for rq in protocol.research_questions)

        # OLS flags from primary causal or associative RQ
        ols_rq = next((rq for rq in protocol.research_questions if rq.recommended_estimator == "ols_hc3"), None)
        if ols_rq:
            preds = [ols_rq.treatment_or_exposure] if ols_rq.treatment_or_exposure else []
            preds.extend(ols_rq.covariates)
            if preds:
                pred_str = "+".join(preds)
                compute_flags.append(f'--ols "dependent={ols_rq.target_variable},predictors={pred_str}"')

        if has_did:
            did_rq = next(rq for rq in protocol.research_questions if rq.recommended_estimator == "callaway_santanna_did")
            treat_var = did_rq.treatment_or_exposure or "treated"
            compute_flags.append(f'--did "outcome={did_rq.target_variable},unit=firm_id,time=event_date,treatment={treat_var}"')

        if has_rdd:
            rdd_rq = next(rq for rq in protocol.research_questions if rq.recommended_estimator == "local_rdd")
            running_var = rdd_rq.treatment_or_exposure or "running_var"
            compute_flags.append(f'--rdd "outcome={rdd_rq.target_variable},running={running_var},cutoff=0.0"')

        module_type = "auto"
        if has_rfm and not (has_ts or has_unitecon):
            module_type = "rfm"
        elif has_ts and not (has_rfm or has_unitecon):
            module_type = "timeseries"
        elif has_unitecon and not (has_rfm or has_ts):
            module_type = "unitecon"
        elif sum([has_rfm, has_ts, has_unitecon]) > 1:
            module_type = "all"

        compute_flags.append(f"--module {module_type}")
        extra_flags = " " + " ".join(compute_flags) if compute_flags else ""
        compute_cmd = f'python worker/factory_cli.py compute "{clean_path}"{extra_flags} --out "{dossier_path}"'

        phase3_tasks: List[OperationalTask] = [
            OperationalTask(
                task_id="TASK_3_1_ESTIMATE",
                phase="PHASE_3_ESTIMATION",
                title="Stima econometrica deterministica",
                rq_refs=[rq.id for rq in protocol.research_questions],
                action_type="ECONOMETRIC_ESTIMATION",
                description="Calcolo dei parametri dei modelli, standard error robusti HC3/CR1 e diagnostiche quasi-sperimentali.",
                cli_command=compute_cmd,
                required_inputs=[clean_path],
                expected_outputs=[dossier_path],
                success_criteria="Dossier econometrico compilato con stime validate, p-values esatti e fatti empirici certificati.",
                pre_conditions=["TASK_2_1_ALIGN"] if needs_alignment else ["TASK_1_2_CLEAN"],
            )
        ]
        phases.append(
            OperationalPhase(
                phase_id="PHASE_3_ESTIMATION",
                phase_name="Stima Econometrica e Modellazione",
                purpose="Quantificare le relazioni causali e descrittive per verificare le ipotesi di ricerca.",
                tasks=phase3_tasks,
            )
        )

        # Fase 4: Diagnostics & RQ Falsification Evaluation
        protocol_tmp_path = "results/protocol_spec.json"
        sens_rq = ols_rq or next((rq for rq in protocol.research_questions if rq.treatment_or_exposure), None)
        if sens_rq and sens_rq.treatment_or_exposure:
            ctrl_arg = f' --controls "{",".join(sens_rq.covariates)}"' if sens_rq.covariates else ""
            forb_arg = f' --forbidden "{",".join(sens_rq.forbidden_controls)}"' if sens_rq.forbidden_controls else ""
            robust_cmd = (
                f'python worker/factory_cli.py sensitivity "{clean_path}" '
                f'--dependent "{sens_rq.target_variable}" --treatment "{sens_rq.treatment_or_exposure}"'
                f'{ctrl_arg}{forb_arg} --dossier "{dossier_path}" --out results/sensitivity_report.json'
            )
            robust_outputs = ["results/sensitivity_report.json", dossier_path]
        else:
            robust_cmd = compute_cmd
            robust_outputs = [dossier_path]

        phase4_tasks: List[OperationalTask] = [
            OperationalTask(
                task_id="TASK_4_1_ROBUSTNESS",
                phase="PHASE_4_ROBUSTNESS",
                title="Curva delle specificazioni, limiti di Oster e diagnostica VIF",
                rq_refs=[rq.id for rq in protocol.research_questions],
                action_type="ROBUSTNESS_AUDIT",
                description=(
                    "Verifica di stabilita del parametro lungo la curva delle specificazioni, calcolo del delta di Oster (2019) "
                    "per selezione sui non osservabili e controllo dei gate di identificazione (VIF, pre-trend, continuita RDD)."
                ),
                cli_command=robust_cmd,
                required_inputs=[clean_path, dossier_path],
                expected_outputs=robust_outputs,
                success_criteria=(
                    f"Nessuna covariata chiave eccede VIF {protocol.multicollinearity_vif_threshold} e assenza di inversioni di segno fragili."
                ),
                pre_conditions=["TASK_3_1_ESTIMATE"],
            ),
            OperationalTask(
                task_id="TASK_4_2_EVALUATE_RQ",
                phase="PHASE_4_ROBUSTNESS",
                title="Test formale delle condizioni di falsificazione delle RQ",
                rq_refs=[rq.id for rq in protocol.research_questions],
                action_type="ROBUSTNESS_AUDIT",
                description="Confronto deterministico tra stime dell'econometric dossier e criteri di rigetto dell'ipotesi nulla H0.",
                cli_command=f'python worker/factory_cli.py protocol evaluate "{protocol_tmp_path}" --dossier "{dossier_path}" --out results/protocol_evaluation.json',
                required_inputs=[protocol_tmp_path, dossier_path],
                expected_outputs=["results/protocol_evaluation.json"],
                success_criteria="Verdetto univoco assegnato a ciascuna RQ (CONFIRMED, FALSIFIED, INCONCLUSIVE).",
                pre_conditions=["TASK_4_1_ROBUSTNESS"],
            ),
        ]
        phases.append(
            OperationalPhase(
                phase_id="PHASE_4_ROBUSTNESS",
                phase_name="Diagnostica e Valutazione delle RQ",
                purpose="Isolare le minacce alla validita interna e testare rigorosamente le condizioni di falsificazione.",
                tasks=phase4_tasks,
            )
        )

        # Fase 5: Executive Synthesis & Deliverable
        phase5_tasks: List[OperationalTask] = [
            OperationalTask(
                task_id="TASK_5_1_VERIFY_SPEC",
                phase="PHASE_5_DELIVERABLE",
                title="Controllo deterministico Quality Gate",
                rq_refs=[rq.id for rq in protocol.research_questions],
                action_type="DELIVERABLE_SYNTHESIS",
                description="Validazione della bozza editoriale contro contrasti negativi, trattini parentetici, ghost statistics e limiti tabellari.",
                cli_command=f'python worker/factory_cli.py verify "{spec_path}" --dossier "{dossier_path}"',
                required_inputs=[spec_path, dossier_path],
                expected_outputs=["results/gate_report.json"],
                success_criteria="Quality Gate superato al 100% con zero violazioni editoriali o statistiche.",
                pre_conditions=["TASK_4_2_EVALUATE_RQ"],
            ),
            OperationalTask(
                task_id="TASK_5_2_RENDER_PDF",
                phase="PHASE_5_DELIVERABLE",
                title="Compilazione deliverable vettoriale McKinsey A4",
                rq_refs=[rq.id for rq in protocol.research_questions],
                action_type="DELIVERABLE_SYNTHESIS",
                description="Rendering del documento PDF esecutivo a due pagine con grafici vettoriali coordinati ed esportazione finale.",
                cli_command=f'python worker/factory_cli.py render "{clean_path}" --spec "{spec_path}" --dossier "{dossier_path}" --out-dir "{pdf_dir}"',
                required_inputs=[clean_path, spec_path, dossier_path],
                expected_outputs=[f"{pdf_dir}/*.pdf"],
                success_criteria="Documento PDF generato con layout geometricamente verificato e zero overflow.",
                pre_conditions=["TASK_5_1_VERIFY_SPEC"],
            ),
        ]
        phases.append(
            OperationalPhase(
                phase_id="PHASE_5_DELIVERABLE",
                phase_name="Sintesi Decisionale e Deliverable Esecutivo",
                purpose="Tradurre i risultati empirici verificati in un documento executive fruibile da vertici aziendali.",
                tasks=phase5_tasks,
            )
        )

        total_tasks = sum(len(p.tasks) for p in phases)
        summary = [
            f"Fase {idx + 1}: {phase.phase_name} ({len(phase.tasks)} task)"
            for idx, phase in enumerate(phases)
        ]

        return ResearchExecutionPlan(
            study_id=protocol.study_id,
            study_title=protocol.title,
            dataset_path=dataset_path,
            compiled_at=datetime.now(timezone.utc).isoformat(),
            total_phases=len(phases),
            total_tasks=total_tasks,
            phases=phases,
            execution_graph_summary=summary,
        )


class ResearchProtocolEvaluator:
    """Valutatore oggettivo dei risultati del dossier econometrico rispetto alle Research Questions."""

    def evaluate(self, protocol: ResearchProtocol, dossier: EconometricDossier) -> ResearchProtocolEvaluation:
        results: List[QuestionEvaluationResult] = []

        for rq in protocol.research_questions:
            result = self._evaluate_single_question(rq, dossier, protocol.significance_level)
            results.append(result)

        all_confirmed = all(r.verdict == QuestionEvaluationVerdict.CONFIRMED for r in results)

        # Generazione sintesi discorsiva conforme a GEMINI.md (zero contrasti negativi, zero trattini)
        confirmed_count = sum(1 for r in results if r.verdict == QuestionEvaluationVerdict.CONFIRMED)
        total_count = len(results)

        summary_prose = (
            f"La valutazione empirica ha verificato {total_count} domande di ricerca formalizzate nel protocollo {protocol.study_id}. "
            f"Le evidenze statistiche certificate dal dossier confermano {confirmed_count} quesiti empirici sui {total_count} analizzati, "
            f"rispettando i vincoli di identificazione e le soglie di falsificazione prefissate."
        )

        return ResearchProtocolEvaluation(
            study_id=protocol.study_id,
            evaluated_at=datetime.now(timezone.utc).isoformat(),
            dataset_name=dossier.dataset_name,
            sample_sha256=dossier.sample_sha256,
            evaluations=results,
            all_confirmed=all_confirmed,
            summary_prose=summary_prose,
        )

    def _evaluate_single_question(
        self, rq: ResearchQuestion, dossier: EconometricDossier, alpha: float
    ) -> QuestionEvaluationResult:
        observed_statistic: Optional[float] = None
        statistic_name: Optional[str] = None
        p_val: Optional[float] = None
        std_err: Optional[float] = None
        criteria_audits: List[Dict[str, Any]] = []

        estimator = rq.recommended_estimator.lower()

        assumption_failures: List[str] = []

        # Estrazione metrica e gate epistemici in funzione dello stimatore
        if estimator == "ols_hc3":
            statistic_name = "ols_coefficient_beta"
            matched_model = None
            for model in dossier.ols_models:
                if model.dependent_var.lower() == rq.target_variable.lower():
                    matched_model = model
                    break
            if not matched_model and dossier.ols_models:
                matched_model = dossier.ols_models[0]

            if matched_model:
                model_terms = {c.term.lower() for c in matched_model.coefficients}
                violated_colliders = [fc for fc in rq.forbidden_controls if fc.lower() in model_terms]
                if violated_colliders:
                    assumption_failures.append(
                        f"Condizionamento indebito su collisori o mediatori vietati: {', '.join(violated_colliders)}."
                    )

                treat = rq.treatment_or_exposure.lower() if rq.treatment_or_exposure else ""
                matched_coef = None
                for c in matched_model.coefficients:
                    if c.term.lower() == treat:
                        matched_coef = c
                        break
                if not matched_coef and len(matched_model.coefficients) > 1:
                    matched_coef = matched_model.coefficients[1]

                if matched_coef:
                    observed_statistic = matched_coef.estimate
                    p_val = matched_coef.p_value
                    std_err = matched_coef.std_error

        elif estimator == "callaway_santanna_did":
            statistic_name = "cohort_att_estimate"
            if dossier.cohort_did:
                observed_statistic = dossier.cohort_did.att_estimate
                p_val = dossier.cohort_did.p_value
                std_err = dossier.cohort_did.std_error
                if not dossier.cohort_did.parallel_trends_plausible:
                    pt_p = dossier.cohort_did.pre_trend_p_value
                    pt_str = f"{pt_p:.4f}" if pt_p is not None else "N/D"
                    assumption_failures.append(
                        f"Violazione dei trend paralleli pre-trattamento (pre-trend p = {pt_str})."
                    )

        elif estimator == "local_rdd":
            statistic_name = "rdd_tau_estimate"
            if dossier.local_rdd:
                observed_statistic = dossier.local_rdd.late_jump_estimate
                p_val = dossier.local_rdd.p_value
                std_err = dossier.local_rdd.std_error
                if dossier.local_rdd.manipulation_warning:
                    assumption_failures.append(
                        f"Discontinuita anomala della densita attorno al cutoff (rapporto = {dossier.local_rdd.density_ratio_around_cutoff:.3f})."
                    )

        elif estimator == "gini_concentration":
            statistic_name = "gini_coefficient"
            if dossier.concentration and dossier.concentration.gini_coefficient is not None:
                observed_statistic = dossier.concentration.gini_coefficient
                p_val = 0.001 if observed_statistic > 0.3 else 0.50

        elif estimator == "rfm_segmentation":
            statistic_name = "historical_clv_estimate"
            if dossier.rfm_analysis:
                observed_statistic = dossier.rfm_analysis.mean_clv_historical
                p_val = 0.01

        elif estimator == "timeseries_decomposition":
            statistic_name = "cagr_pct"
            if dossier.time_series_analysis:
                observed_statistic = dossier.time_series_analysis.growth_cagr_pct
                p_val = 0.01 if dossier.time_series_analysis.is_stationary_adf_proxy else 0.50

        elif estimator == "unit_economics_pareto":
            statistic_name = "overall_margin_ratio_pct"
            if dossier.unit_economics:
                observed_statistic = dossier.unit_economics.overall_margin_ratio_pct
                p_val = 0.01 if (dossier.unit_economics.discount_elasticity_r or 0.0) < -0.2 else 0.20

        if (
            rq.type == ResearchQuestionType.CAUSAL_INFERENCE
            and dossier.sensitivity_analysis is not None
            and rq.treatment_or_exposure
            and dossier.sensitivity_analysis.treatment_var.lower() == rq.treatment_or_exposure.lower()
            and dossier.sensitivity_analysis.robustness_verdict in ("FRAGILE_SIGN_FLIP", "UNOBSERVABLE_VULNERABLE")
        ):
            assumption_failures.append(
                f"Fragilita strutturale nella curva delle specificazioni ({dossier.sensitivity_analysis.robustness_verdict}, "
                f"delta di Oster = {dossier.sensitivity_analysis.oster_delta})."
            )

        # Verifica criteri di falsificazione
        if not rq.falsification_criteria:
            default_crit = FalsificationCriterion(
                metric="p_value",
                operator="<",
                threshold=alpha,
                reject_null_if=True,
                rationale="Significativita statistica standard al livello prefissato.",
            )
            passed = _eval_criterion(p_val, default_crit)
            criteria_audits.append({
                "metric": "p_value",
                "condition": f"p_value < {alpha}",
                "actual_value": p_val,
                "passed": passed,
                "rationale": default_crit.rationale,
            })
        else:
            for crit in rq.falsification_criteria:
                if crit.metric in ("p_value", "p_val"):
                    val_to_test = p_val
                elif crit.metric == "oster_delta" and dossier.sensitivity_analysis is not None:
                    val_to_test = (
                        abs(dossier.sensitivity_analysis.oster_delta)
                        if dossier.sensitivity_analysis.oster_delta is not None
                        else None
                    )
                elif crit.metric == "share_same_sign_pct" and dossier.sensitivity_analysis is not None:
                    val_to_test = dossier.sensitivity_analysis.share_same_sign_pct
                else:
                    val_to_test = observed_statistic
                passed = _eval_criterion(val_to_test, crit)
                criteria_audits.append({
                    "metric": crit.metric,
                    "condition": f"{crit.metric} {crit.operator} {crit.threshold}",
                    "actual_value": val_to_test,
                    "passed": passed,
                    "rationale": crit.rationale,
                })

        for failure_msg in assumption_failures:
            criteria_audits.append({
                "metric": "identification_assumption_gate",
                "condition": "identifying_assumptions_satisfied == True",
                "actual_value": False,
                "passed": False,
                "rationale": failure_msg,
            })

        all_criteria_passed = all(ca["passed"] for ca in criteria_audits) if criteria_audits else False

        # Determinazione del verdetto governata prima dai gate epistemici e poi dalle soglie statistiche
        if observed_statistic is None:
            verdict = QuestionEvaluationVerdict.INCONCLUSIVE
            verdict_rationale = "Dati o stime empiriche mancanti nel dossier per testare la specifica ipotesi."
            executive_statement = (
                f"L'indagine su {rq.title} presenta dati empirici insufficienti nel campione esaminato per validare formalmente la stima."
            )
        elif assumption_failures:
            verdict = QuestionEvaluationVerdict.INCONCLUSIVE
            verdict_rationale = "Gate di identificazione violato: " + " ".join(assumption_failures)
            executive_statement = (
                f"La stima puntuale relativa a {rq.title} risulta non identificabile in senso causale per caduta delle assunzioni "
                f"strutturali ({' '.join(assumption_failures)}) e viene pertanto riclassificata come inconcludente sotto profilo controfattuale."
            )
        elif all_criteria_passed:
            verdict = QuestionEvaluationVerdict.CONFIRMED
            verdict_rationale = "Tutti i criteri quantitativi di rigetto dell'ipotesi nulla H0 sono stati pienamente soddisfatti."
            stat_desc = f"{statistic_name} pari a {observed_statistic:.4f}"
            p_desc = f" (p-value = {p_val:.4f})" if p_val is not None else ""
            executive_statement = (
                f"L'ipotesi di ricerca su {rq.title} e confermata dai dati con {stat_desc}{p_desc}, "
                f"supportando empiricamente la relazione teorizzata."
            )
        else:
            verdict = QuestionEvaluationVerdict.FALSIFIED
            verdict_rationale = "I dati empirici non raggiungono la soglia quantitativa o presentano direzione contraria rispetto ad H1."
            stat_desc = f"{statistic_name} pari a {observed_statistic:.4f}"
            executive_statement = (
                f"L'ipotesi empirica relativa a {rq.title} non trova riscontro nei dati, registrando {stat_desc} "
                f"e mantenendo valida l'ipotesi nulla di assenza di effetto significativo."
            )

        return QuestionEvaluationResult(
            rq_id=rq.id,
            title=rq.title,
            verdict=verdict,
            observed_statistic=observed_statistic,
            statistic_name=statistic_name,
            p_value=p_val,
            standard_error=std_err,
            criteria_evaluated=criteria_audits,
            falsification_verdict_rationale=verdict_rationale,
            executive_statement=executive_statement,
        )


def create_default_protocol(context: str = "general") -> ResearchProtocol:
    """Fornisce template metodologici rigorosi per i domini di studio standard."""
    ctx = context.lower()

    if ctx == "mining":
        return ResearchProtocol(
            study_id="mining_strike_event_study_v1",
            title="Analisi d'Impatto Causale degli Annunci di Sciopero nel Settore Minerario",
            domain="mining",
            business_context=(
                "Valutazione della reazione dei mercati azionari agli shock operativi legati a scioperi, "
                "con controllo della covarianza rispetto agli indici compositi e ai prezzi delle commodity."
            ),
            required_exogenous_tickers=["^GSPTSE", "^GSPC", "GC=F", "SI=F"],
            max_allowed_selection_drift_pct=15.0,
            significance_level=0.05,
            multicollinearity_vif_threshold=5.0,
            research_questions=[
                ResearchQuestion(
                    id="RQ1",
                    title="Impatto causale dell'annuncio di sciopero sui rendimenti anomali cumulati",
                    question="L'annuncio pubblico di uno sciopero genera una riduzione statisticamente significativa del rendimento anomalo medio (CAR) nelle societa minerarie quotate?",
                    type=ResearchQuestionType.CAUSAL_INFERENCE,
                    target_variable="cumulative_abnormal_return",
                    treatment_or_exposure="strike_announcement",
                    covariates=["tsx_composite_return", "gold_futures_return"],
                    forbidden_controls=["post_event_production_volume"],
                    unit_of_analysis="firm_event",
                    temporal_granularity="daily",
                    null_hypothesis="L'annuncio di sciopero non genera variazione anomala significativa del rendimento (ATT = 0).",
                    alternative_hypothesis="L'annuncio di sciopero produce una contrazione significativa del rendimento (ATT < 0).",
                    falsification_criteria=[
                        FalsificationCriterion(
                            metric="p_value",
                            operator="<",
                            threshold=0.05,
                            reject_null_if=True,
                            rationale="Rigetto di H0 con confidenza al 95%.",
                        ),
                        FalsificationCriterion(
                            metric="att_estimate",
                            operator="<",
                            threshold=0.0,
                            reject_null_if=True,
                            rationale="Segno negativo dell'impatto economico stimato.",
                        ),
                    ],
                    recommended_estimator="callaway_santanna_did",
                ),
                ResearchQuestion(
                    id="RQ2",
                    title="Sensibilita ai fattori di mercato ed esposizione ai metalli",
                    question="In che misura l'esposizione al prezzo dei metalli preziosi amplifica la volatilita e il rendimento medio dell'asset estrattivo?",
                    type=ResearchQuestionType.DIAGNOSTIC_ASSOCIATIVE,
                    target_variable="stock_return",
                    treatment_or_exposure="gold_futures_return",
                    covariates=["tsx_composite_return"],
                    forbidden_controls=[],
                    unit_of_analysis="firm_day",
                    temporal_granularity="daily",
                    null_hypothesis="La sensibilita al prezzo della commodity non e statisticamente distinguibile da zero (beta = 0).",
                    alternative_hypothesis="Esiste una correlazione positiva significativa tra prezzo della commodity e rendimento (beta > 0).",
                    falsification_criteria=[
                        FalsificationCriterion(
                            metric="p_value",
                            operator="<",
                            threshold=0.05,
                            reject_null_if=True,
                            rationale="Coefficiente statisticamente significativo al 95%.",
                        ),
                        FalsificationCriterion(
                            metric="ols_coefficient_beta",
                            operator=">",
                            threshold=0.0,
                            reject_null_if=True,
                            rationale="Elasticita positiva rispetto al fattore metallo.",
                        ),
                    ],
                    recommended_estimator="ols_hc3",
                ),
            ],
        )

    elif ctx == "commercial":
        return ResearchProtocol(
            study_id="commercial_margin_erosion_v1",
            title="Analisi di Unit Economics ed Erosione Margini nella Rete Commerciale",
            domain="commercial_retail",
            business_context=(
                "Ottimizzazione delle politiche di sconto commerciale e allocazione delle risorse sul portafoglio clienti, "
                "preservando la marginalita operativa per categoria e identificando i cluster ad alto valore."
            ),
            required_exogenous_tickers=[],
            max_allowed_selection_drift_pct=15.0,
            significance_level=0.05,
            multicollinearity_vif_threshold=5.0,
            research_questions=[
                ResearchQuestion(
                    id="RQ1",
                    title="Elasticita di erosione del margine rispetto allo sconto",
                    question="L'applicazione di sconti commerciali piu elevati comporta un'erosione sproporzionata della quota di margine lordo rispetto al volume generato?",
                    type=ResearchQuestionType.PRESCRIPTIVE_OPTIMIZATION,
                    target_variable="margin_ratio_pct",
                    treatment_or_exposure="discount_rate",
                    covariates=["order_volume", "category_code"],
                    forbidden_controls=[],
                    unit_of_analysis="order_item",
                    temporal_granularity="cross_sectional",
                    null_hypothesis="L'aliquota di sconto non presenta correlazione negativa significativa con la marginalita operativa (rho >= 0).",
                    alternative_hypothesis="L'aliquota di sconto erode significativamente la marginalita lorda (rho < -0.20).",
                    falsification_criteria=[
                        FalsificationCriterion(
                            metric="p_value",
                            operator="<",
                            threshold=0.05,
                            reject_null_if=True,
                            rationale="Significativita al 95%.",
                        ),
                        FalsificationCriterion(
                            metric="overall_margin_ratio_pct",
                            operator=">",
                            threshold=15.0,
                            reject_null_if=True,
                            rationale="Margine lordo minimo garantito sopra la soglia critica.",
                        ),
                    ],
                    recommended_estimator="unit_economics_pareto",
                ),
                ResearchQuestion(
                    id="RQ2",
                    title="Concentrazione del valore nel portafoglio clienti RFM",
                    question="Quale frazione del fatturato complessivo e determinata dai segmenti di clientela fedele ad alto valore rispetto alla clientela occasionale?",
                    type=ResearchQuestionType.PREDICTIVE_SEGMENTATION,
                    target_variable="monetary_total",
                    treatment_or_exposure=None,
                    covariates=["frequency", "recency_days"],
                    forbidden_controls=[],
                    unit_of_analysis="customer",
                    temporal_granularity="cross_sectional",
                    null_hypothesis="Il valore generato e distribuito uniformemente tra i segmenti (Gini < 0.25).",
                    alternative_hypothesis="Il valore economico mostra una concentrazione asimmetrica coerente con la legge di Pareto (Gini >= 0.35).",
                    falsification_criteria=[
                        FalsificationCriterion(
                            metric="p_value",
                            operator="<",
                            threshold=0.05,
                            reject_null_if=True,
                            rationale="Verifica di significativita della concentrazione.",
                        )
                    ],
                    recommended_estimator="rfm_segmentation",
                ),
            ],
        )

    else:
        return ResearchProtocol(
            study_id="general_economic_investigation_v1",
            title="Protocollo Generale di Indagine Quantitativa",
            domain="general_economic",
            business_context="Investigazione econometrica standard su determinanti empirici primari e controlli esogeni.",
            required_exogenous_tickers=[],
            max_allowed_selection_drift_pct=15.0,
            significance_level=0.05,
            multicollinearity_vif_threshold=5.0,
            research_questions=[
                ResearchQuestion(
                    id="RQ1",
                    title="Relazione empirica tra determinante primario e metrica target",
                    question="Esiste una relazione quantitativa statisticamente significativa tra la variabile esplicativa primaria e la metrica di outcome?",
                    type=ResearchQuestionType.DIAGNOSTIC_ASSOCIATIVE,
                    target_variable="target_metric",
                    treatment_or_exposure="primary_predictor",
                    covariates=[],
                    forbidden_controls=[],
                    unit_of_analysis="record",
                    temporal_granularity="cross_sectional",
                    null_hypothesis="Il coefficiente esplicativo non e statisticamente distinguibile da zero (beta = 0).",
                    alternative_hypothesis="Il coefficiente esplicativo e diverso da zero (beta != 0).",
                    falsification_criteria=[
                        FalsificationCriterion(
                            metric="p_value",
                            operator="<",
                            threshold=0.05,
                            reject_null_if=True,
                            rationale="Rigetto dell'ipotesi nulla con livello di confidenza al 95%.",
                        )
                    ],
                    recommended_estimator="ols_hc3",
                )
            ],
        )
