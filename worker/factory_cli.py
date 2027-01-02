"""
Interfaccia a riga di comando deterministica di Data Factory OS per l'uso da parte di Antigravity.
Ogni sottocomando legge file, esegue calcoli senza LLM e stampa un riepilogo JSON su stdout.

    python worker/factory_cli.py inspect <dataset> [--out schema.json]
    python worker/factory_cli.py clean <dataset> [--contract c.json] [--out clean.parquet] [--attrition t.csv]
    python worker/factory_cli.py compute <dataset> [--lang it|en] [--did ...] [--rdd ...] [--ols ...] [--out dossier.json]
    python worker/factory_cli.py sensitivity <dataset> --dependent <y> --treatment <d> [--controls a,b] [--forbidden x] [--dossier d.json] [--out sens.json]
    python worker/factory_cli.py verify <spec.json> [--dossier dossier.json]
    python worker/factory_cli.py render <dataset> --spec <spec.json> [--dossier dossier.json] [--out-dir results]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worker.cleaner import DataCleaner, SelectionDriftError
from worker.contracts import (
    AnalysisObjective,
    AudienceProfile,
    DeliverableSpec,
    EconometricDossier,
    ODCSContract,
)
from worker.econometric_engine import EconometricEngine
from worker.quality_gate import verify_deliverable_spec, verify_pdf_output
from worker.reader import inspect_dataset_polars, load_dataset_memory_safe
from worker.taxonomy import SemanticSchemaMapper

DEFAULT_CONTRACT = ROOT / "domain_contracts" / "default_economic_contract.json"


def _emit(payload: Dict[str, Any], out: Optional[str] = None) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8")
    print(text)


def _kv(pairs: Optional[str]) -> Optional[Dict[str, str]]:
    """Converte 'chiave=valore,chiave=valore' in dizionario."""
    if not pairs:
        return None
    return dict(p.split("=", 1) for p in pairs.split(",") if "=" in p)


def cmd_acquire(args: argparse.Namespace) -> int:
    from worker.data_acquisition import WebDataAcquisition

    acq = WebDataAcquisition(headless=not args.headful, timeout_ms=args.timeout)
    out_path = Path(args.out or (ROOT / "data" / "acquired_dataset.parquet"))

    try:
        if args.mode == "yahoo":
            ticker = args.ticker or args.source
            df = acq.fetch_yahoo_historical(ticker, start_date=args.start, end_date=args.end, interval=args.interval)
            source_label = f"yahoo_finance:{ticker}"
        else:
            df = acq.scrape_tables(args.source, selector=args.selector, table_index=args.table_index)
            source_label = args.source

        meta = acq.save_acquired_data(df, out_path, source_label=source_label)
        _emit(meta)
        return 0
    except Exception as exc:
        _emit({"status": "acquisition_failed", "error": str(exc), "source": args.source})
        return 1


def cmd_align(args: argparse.Namespace) -> int:
    from worker.data_alignment import DataAlignmentEngine

    engine = DataAlignmentEngine(storage_dir=args.storage_dir)
    report = engine.audit_alignment(
        dataset_path_or_df=args.dataset,
        context=args.context,
        estimation_buffer_days=args.estimation_days,
        post_event_buffer_days=args.post_days,
        time_col=args.time_col,
    )

    if args.auto_acquire and not report.fully_aligned:
        report = engine.reconcile_and_acquire(report, auto_fetch=True)

    _emit(report.model_dump(), args.out)
    return 0 if report.fully_aligned else 1


def cmd_inspect(args: argparse.Namespace) -> int:
    _emit(inspect_dataset_polars(args.dataset), args.out)
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    contract_path = Path(args.contract) if args.contract else DEFAULT_CONTRACT
    contract = ODCSContract.model_validate_json(contract_path.read_text(encoding="utf-8"))
    out_clean = args.out or str(ROOT / "results" / "clean_dataset.parquet")
    attrition = args.attrition or str(ROOT / "results" / "table1_sample_attrition.csv")
    try:
        _, ledger = DataCleaner().execute_odcs_contract(
            args.dataset, contract, output_clean_path=out_clean,
            attrition_csv_path=attrition, strict_drift=args.strict_drift,
        )
    except SelectionDriftError as exc:
        _emit({"status": "selection_drift_blocked", "detail": str(exc)})
        return 2
    _emit({"status": "ok", "ledger": ledger.model_dump()})
    return 0


def cmd_compute(args: argparse.Namespace) -> int:
    from worker.cache import build_dossier_cache_key, load_cached_dossier, save_cached_dossier

    dataset_path = Path(args.dataset).resolve()
    did, rdd, ols = _kv(args.did), _kv(args.rdd), _kv(args.ols)
    if ols and "predictors" in ols:
        ols["predictors"] = ols["predictors"].split("+")

    module = getattr(args, "module", "auto")
    rfm_cfg = _kv(getattr(args, "rfm", None))
    ts_cfg = _kv(getattr(args, "ts", None))
    unitecon_cfg = _kv(getattr(args, "unitecon", None))
    ml_cluster_cfg = _kv(getattr(args, "ml_cluster", None))
    ml_propensity_cfg = _kv(getattr(args, "ml_propensity", None))
    ml_sup_cluster_cfg = _kv(getattr(args, "ml_sup_cluster", None))
    panel_cfg = _kv(getattr(args, "panel", None))
    entity_col = getattr(args, "entity_col", None)
    use_cache = bool(getattr(args, "use_cache", False))

    cache_params = {
        "lang": args.lang,
        "module": module,
        "did": did,
        "rdd": rdd,
        "ols": ols,
        "rfm": rfm_cfg,
        "ts": ts_cfg,
        "unitecon": unitecon_cfg,
        "ml_cluster": ml_cluster_cfg,
        "ml_propensity": ml_propensity_cfg,
        "ml_sup_cluster": ml_sup_cluster_cfg,
        "panel": panel_cfg,
        "entity_col": entity_col,
    }
    cache_key = build_dossier_cache_key(dataset_path, cache_params) if use_cache else None
    dossier = load_cached_dossier(cache_key) if cache_key else None
    cache_hit = dossier is not None

    if dossier is None:
        df, _, _ = load_dataset_memory_safe(dataset_path, entity_col=entity_col)
        mapping = SemanticSchemaMapper().map_dataframe(df, enable_ledger=False)
        dossier = EconometricEngine.compute_dossier(df, mapping, dataset_name=dataset_path.stem, lang=args.lang)
        dossier = EconometricEngine.attach_quasi_experimental(dossier, df, did=did, rdd=rdd, ols=ols, lang=args.lang)
        dossier = EconometricEngine.attach_modular_analytics(
            dossier, df, module=module, rfm=rfm_cfg, ts=ts_cfg, unitecon=unitecon_cfg,
            ml_cluster=ml_cluster_cfg, ml_propensity=ml_propensity_cfg, ml_sup_cluster=ml_sup_cluster_cfg,
            panel=panel_cfg, lang=args.lang
        )
        if cache_key:
            save_cached_dossier(dossier, cache_key)

    payload = json.loads(dossier.model_dump_json())
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "status": "ok",
        "cache_hit": cache_hit,
        "archetype": dossier.domain_archetype,
        "identification_regime": dossier.identification_regime.value,
        "has_rfm": dossier.rfm_analysis is not None,
        "has_time_series": dossier.time_series_analysis is not None,
        "has_unit_economics": dossier.unit_economics is not None,
        "has_unsupervised_clustering": dossier.unsupervised_clustering is not None,
        "has_supervised_classification": dossier.supervised_classification is not None,
        "has_supervised_clustering": dossier.supervised_clustering is not None,
        "has_panel_econometrics": dossier.panel_econometrics is not None,
        "has_sensitivity": dossier.sensitivity_analysis is not None,
        "identification_diagnostics": [d.model_dump() for d in dossier.identification_diagnostics],
        "kpis": [k.model_dump() for k in dossier.kpis],
        "ground_truth_facts": dossier.ground_truth_facts,
        "dossier_path": args.out,
    }, indent=2, ensure_ascii=False))
    return 0


def _load_spec(path: str) -> DeliverableSpec:
    return DeliverableSpec.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _load_dossier(path: Optional[str]) -> Optional[EconometricDossier]:
    if not path:
        return None
    return EconometricDossier.model_validate_json(Path(path).read_text(encoding="utf-8"))


def cmd_protocol_init(args: argparse.Namespace) -> int:
    from worker.research_questions import create_default_protocol

    protocol = create_default_protocol(args.context)
    _emit(protocol.model_dump(), args.out)
    return 0


def cmd_protocol_compile(args: argparse.Namespace) -> int:
    from worker.contracts import ResearchProtocol
    from worker.research_questions import ResearchProtocolCompiler

    protocol = ResearchProtocol.model_validate_json(Path(args.protocol).read_text(encoding="utf-8"))
    plan = ResearchProtocolCompiler().compile(
        protocol,
        dataset_path=args.dataset,
        output_clean_path=args.clean_out,
        output_dossier_path=args.dossier_out,
        output_spec_path=args.spec_out,
        output_pdf_dir=args.out_dir,
    )
    _emit(plan.model_dump(), args.out)
    return 0


def cmd_protocol_evaluate(args: argparse.Namespace) -> int:
    from worker.contracts import EconometricDossier, ResearchProtocol
    from worker.research_questions import ResearchProtocolEvaluator

    protocol = ResearchProtocol.model_validate_json(Path(args.protocol).read_text(encoding="utf-8"))
    dossier = EconometricDossier.model_validate_json(Path(args.dossier).read_text(encoding="utf-8"))
    evaluation = ResearchProtocolEvaluator().evaluate(protocol, dossier)
    _emit(evaluation.model_dump(), args.out)
    return 0


def cmd_sensitivity(args: argparse.Namespace) -> int:
    from worker.sensitivity import compute_specification_curve

    df, _, _ = load_dataset_memory_safe(Path(args.dataset))
    controls = [c.strip() for c in args.controls.split(",") if c.strip()] if args.controls else []
    forbidden = [c.strip() for c in args.forbidden.split(",") if c.strip()] if args.forbidden else []

    curve = compute_specification_curve(
        df,
        dependent_var=args.dependent,
        treatment_var=args.treatment,
        candidate_controls=controls,
        forbidden_controls=forbidden,
        cluster_col=args.cluster,
    )
    if curve is None:
        _emit({"status": "insufficient_data_for_sensitivity", "dependent": args.dependent, "treatment": args.treatment})
        return 1

    if args.dossier and Path(args.dossier).exists():
        dossier = EconometricDossier.model_validate_json(Path(args.dossier).read_text(encoding="utf-8"))
        dossier.sensitivity_analysis = curve
        delta_txt = f"{curve.oster_delta:.2f}" if curve.oster_delta is not None else "N/A"
        fact = (
            f"Curva delle specificazioni su {curve.n_specifications} modelli: stima mediana "
            f"{curve.median_estimate:.4f}, concordanza di segno al {curve.share_same_sign_pct:.1f}%, "
            f"delta di Oster = {delta_txt} ({curve.robustness_verdict})."
        )
        if fact not in dossier.ground_truth_facts:
            dossier.ground_truth_facts.append(fact)
        Path(args.dossier).write_text(
            json.dumps(json.loads(dossier.model_dump_json()), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    _emit(curve.model_dump(), args.out)
    return 0


def cmd_timeseries(args: argparse.Namespace) -> int:
    from worker.econometric_timeseries import run_multivariate_timeseries, run_univariate_arma

    df, _, _ = load_dataset_memory_safe(Path(args.dataset))
    regressors = [c.strip() for c in args.regressors.split(",") if c.strip()] if args.regressors else []

    payload: Dict[str, Any] = {}
    dossier = None
    if args.dossier and Path(args.dossier).exists():
        dossier = EconometricDossier.model_validate_json(Path(args.dossier).read_text(encoding="utf-8"))

    if args.mode in ("univariate", "both"):
        uni_res = run_univariate_arma(
            df=df,
            time_col=args.date,
            target_col=args.target,
            max_p=args.max_p,
            max_q=args.max_q,
            d=args.d,
            ic=args.ic,
            test_ratio=args.test_ratio,
            forecast_steps=args.forecast_steps,
            freq=args.freq,
        )
        payload["univariate_arma"] = uni_res.model_dump()
        if dossier is not None:
            dossier.univariate_arma = uni_res
            if uni_res.summary_text not in dossier.ground_truth_facts:
                dossier.ground_truth_facts.append(uni_res.summary_text)

    if args.mode in ("multivariate", "both") and regressors:
        multi_res = run_multivariate_timeseries(
            df=df,
            time_col=args.date,
            dependent_var=args.target,
            regressors=regressors,
            freq=args.freq,
            max_lags=args.max_lags,
            ic="aic" if args.ic == "aic" else "bic",
            bounds_case=args.bounds_case,
            run_johansen=not args.no_johansen,
        )
        payload["multivariate_timeseries"] = multi_res.model_dump()
        if dossier is not None:
            dossier.multivariate_timeseries = multi_res
            if multi_res.summary_text not in dossier.ground_truth_facts:
                dossier.ground_truth_facts.append(multi_res.summary_text)
    elif args.mode == "multivariate" and not regressors:
        _emit({"status": "error", "detail": "La modalità multivariate richiede --regressors."})
        return 1

    if dossier is not None and args.dossier:
        Path(args.dossier).write_text(
            json.dumps(json.loads(dossier.model_dump_json()), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    _emit(payload, args.out)
    return 0


def cmd_panel(args: argparse.Namespace) -> int:
    from worker.econometric_panel import run_panel_econometrics

    df, _, _ = load_dataset_memory_safe(Path(args.dataset))
    regressors = [c.strip() for c in args.regressors.split(",") if c.strip()]
    res = run_panel_econometrics(
        df=df,
        entity_col=args.entity,
        time_col=args.time,
        dependent_var=args.target,
        regressors=regressors,
        cluster_se=not args.no_cluster_se,
        run_unit_roots=not args.no_unit_roots,
        unit_root_deterministic=args.ur_det,
        n_panic_factors=args.n_factors,
    )
    payload = res.model_dump()

    if args.dossier and Path(args.dossier).exists():
        dossier = EconometricDossier.model_validate_json(Path(args.dossier).read_text(encoding="utf-8"))
        dossier.panel_econometrics = res
        dossier.identification_diagnostics.extend(res.selection_diagnostics)
        if res.summary_text not in dossier.ground_truth_facts:
            dossier.ground_truth_facts.append(res.summary_text)
        Path(args.dossier).write_text(
            json.dumps(json.loads(dossier.model_dump_json()), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    _emit(payload, args.out)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    spec = _load_spec(args.spec)
    if getattr(args, "audience", None):
        spec.audience_profile = AudienceProfile(args.audience)
    if getattr(args, "objective", None):
        spec.analysis_objective = AnalysisObjective(args.objective)
    report = verify_deliverable_spec(spec, _load_dossier(args.dossier))
    _emit(report)
    return 0 if report["passed"] else 1


def cmd_render(args: argparse.Namespace) -> int:
    from worker.reporter import ExecutiveReporter

    spec = _load_spec(args.spec)
    if getattr(args, "audience", None):
        spec.audience_profile = AudienceProfile(args.audience)
    if getattr(args, "objective", None):
        spec.analysis_objective = AnalysisObjective(args.objective)
    dossier = _load_dossier(args.dossier)
    gate = verify_deliverable_spec(spec, dossier)
    if not gate["passed"] and not args.force:
        _emit({"status": "blocked_by_quality_gate", "gate": gate})
        return 1
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    result = ExecutiveReporter(output_dir=out_dir).render_deliverable_spec(Path(args.dataset), spec, dossier=dossier)
    pdf_check = verify_pdf_output(result["pdf"]) if result.get("pdf") else {"passed": False, "issues": [{"rule": "no_pdf"}]}
    _emit({"status": "ok" if pdf_check["passed"] else "pdf_check_failed", "pdf": result.get("pdf"), "pdf_check": pdf_check})
    return 0 if pdf_check["passed"] else 1


def cmd_audit_pdf(args: argparse.Namespace) -> int:
    pdf_path = Path(args.pdf).resolve()
    manifest = None
    if args.manifest:
        from worker.contracts.facts_manifest import FactsManifest
        manifest = FactsManifest.load_json(Path(args.manifest).resolve())
    check = verify_pdf_output(pdf_path, facts_manifest=manifest)
    _emit({"status": "ok" if check["passed"] else "issues_found", "audit": check})
    return 0 if check["passed"] else 1


def cmd_schema_audit(args: argparse.Namespace) -> int:
    from worker.data_quality import audit_relational_source

    fk_rules = []
    for raw_rule in (args.fk or []):
        parts = [p.strip() for p in raw_rule.split(":")]
        if len(parts) == 2 and "." in parts[0] and "." in parts[1]:
            c_tbl, c_col = parts[0].split(".", 1)
            p_tbl, p_col = parts[1].split(".", 1)
            fk_rules.append((c_tbl.strip(), c_col.strip(), p_tbl.strip(), p_col.strip()))

    report = audit_relational_source(
        Path(args.source).resolve(),
        fk_rules=fk_rules or None,
        infer_fks=not args.no_infer_fks,
    )
    if args.mermaid:
        m_path = Path(args.mermaid)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(f"```mermaid\n{report.mermaid_er_diagram}\n```\n", encoding="utf-8")
    if args.doc:
        doc_path = Path(args.doc)
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(report.schema_markdown, encoding="utf-8")

    payload = report.model_dump(mode="json")
    _emit(payload, Path(args.out) if args.out else None)
    return 0 if (report.referential_integrity_passed and not report.join_explosion_risk_detected) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="factory_cli", description="Harness computazionale Data Factory OS")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("acquire")
    s.add_argument("source", help="URL o ticker di mercato")
    s.add_argument("--mode", default="table", choices=["table", "yahoo"])
    s.add_argument("--ticker")
    s.add_argument("--selector")
    s.add_argument("--table-index", type=int, default=0)
    s.add_argument("--start")
    s.add_argument("--end")
    s.add_argument("--interval", default="1d")
    s.add_argument("--out")
    s.add_argument("--timeout", type=int, default=30000)
    s.add_argument("--headful", action="store_true")
    s.set_defaults(func=cmd_acquire)

    s = sub.add_parser("align")
    s.add_argument("dataset", help="Dataset interno da analizzare per il fabbisogno temporale")
    s.add_argument("--context", default="mining", choices=["mining", "equity_us", "macro_europe"])
    s.add_argument("--estimation-days", type=int, default=180)
    s.add_argument("--post-days", type=int, default=15)
    s.add_argument("--time-col")
    s.add_argument("--storage-dir")
    s.add_argument("--auto-acquire", action="store_true", help="Scarica automaticamente le serie mancanti o parziali")
    s.add_argument("--out")
    s.set_defaults(func=cmd_align)

    s = sub.add_parser("inspect")
    s.add_argument("dataset")
    s.add_argument("--out")
    s.set_defaults(func=cmd_inspect)

    s = sub.add_parser("clean")
    s.add_argument("dataset")
    s.add_argument("--contract")
    s.add_argument("--out")
    s.add_argument("--attrition")
    s.add_argument("--strict-drift", action="store_true")
    s.set_defaults(func=cmd_clean)

    s = sub.add_parser("compute")
    s.add_argument("dataset")
    s.add_argument("--lang", default="it", choices=["it", "en"])
    s.add_argument("--module", default="auto", choices=["auto", "all", "rfm", "timeseries", "unitecon", "ml", "panel", "none"])
    s.add_argument("--rfm", help="entity_col=..,time_col=..,monetary_col=..")
    s.add_argument("--ts", help="time_col=..,metric_col=..")
    s.add_argument("--unitecon", help="rev_col=..[,cost_col=..,cat_col=..,units_col=..]")
    s.add_argument("--ml-cluster", help="features=col1,col2..")
    s.add_argument("--ml-propensity", help="target_col=..[,features=col1,col2..]")
    s.add_argument("--ml-sup-cluster", help="target_col=..[,features=col1,col2..]")
    s.add_argument("--panel", help="entity_col=..,time_col=..,dependent_var=..,regressors=x1+x2")
    s.add_argument("--did", help="outcome=..,unit=..,time=..,treatment=..")
    s.add_argument("--rdd", help="outcome=..,running=..,cutoff=..[,bandwidth=..]")
    s.add_argument("--ols", help="dependent=..,predictors=a+b[,cluster_col=..]")
    s.add_argument("--entity-col", help="Colonna entità per campionamento a grappolo su panel di grandi dimensioni")
    s.add_argument("--use-cache", action="store_true", help="Riutilizza il dossier calcolato in precedenza per il medesimo hash SHA-256")
    s.add_argument("--out")
    s.set_defaults(func=cmd_compute)

    s = sub.add_parser("sensitivity", help="Curva delle specificazioni e limiti di Oster (2019)")
    s.add_argument("dataset")
    s.add_argument("--dependent", required=True)
    s.add_argument("--treatment", required=True)
    s.add_argument("--controls", help="Controlli candidati separati da virgola")
    s.add_argument("--forbidden", help="Controlli vietati (collider) separati da virgola")
    s.add_argument("--cluster", help="Colonna per standard error clusterizzati CR1")
    s.add_argument("--dossier", help="Dossier JSON da arricchire in-place con sensitivity_analysis")
    s.add_argument("--out")
    s.set_defaults(func=cmd_sensitivity)

    s_ts = sub.add_parser("timeseries", help="Econometria delle serie storiche: ARMA/ARIMA, ADF/KPSS, Spurious, Engle-Granger ECM e ARDL Bounds Test")
    s_ts.add_argument("dataset")
    s_ts.add_argument("--date", required=True, help="Colonna temporale o indice progressivo")
    s_ts.add_argument("--target", required=True, help="Serie dipendente o target univariata")
    s_ts.add_argument("--regressors", help="Regressori esogeni separati da virgola per cointegrazione / ARDL")
    s_ts.add_argument("--mode", default="both", choices=["univariate", "multivariate", "both"])
    s_ts.add_argument("--freq", help="Frequenza di resampling opzionale (es. D, W, ME, QE)")
    s_ts.add_argument("--max-p", type=int, default=3)
    s_ts.add_argument("--max-q", type=int, default=3)
    s_ts.add_argument("--d", type=int, help="Ordine di differenziazione manuale per ARIMA (default: automatico da ADF-KPSS)")
    s_ts.add_argument("--max-lags", type=int, default=4, help="Massimo lag per ARDL Bounds Test")
    s_ts.add_argument("--ic", default="bic", choices=["aic", "bic", "hqic"])
    s_ts.add_argument("--bounds-case", type=int, default=3, choices=[1, 2, 3, 4, 5], help="Caso deterministico Pesaran-Shin-Smith (1..5)")
    s_ts.add_argument("--test-ratio", type=float, default=0.2, help="Quota finale riservata alla validazione walk-forward")
    s_ts.add_argument("--forecast-steps", type=int, default=6)
    s_ts.add_argument("--no-johansen", action="store_true")
    s_ts.add_argument("--dossier", help="Dossier JSON da arricchire in-place")
    s_ts.add_argument("--out")
    s_ts.set_defaults(func=cmd_timeseries)

    s_pan = sub.add_parser("panel", help="Econometria panel: Pooled OLS, Between, Within FE, Random Effects EGLS, Hausman/Mundlak, Pesaran CD, CCEP/CCEMG e Unit Root 1a/2a gen")
    s_pan.add_argument("dataset")
    s_pan.add_argument("--entity", required=True, help="Colonna identificativa dell'individuo/entità")
    s_pan.add_argument("--time", required=True, help="Colonna temporale del pannello")
    s_pan.add_argument("--target", required=True, help="Variabile dipendente")
    s_pan.add_argument("--regressors", required=True, help="Regressori separati da virgola")
    s_pan.add_argument("--no-cluster-se", action="store_true", help="Disattiva standard error Arellano clusterizzati per entità")
    s_pan.add_argument("--no-unit-roots", action="store_true", help="Salta i test di radice unitaria panel")
    s_pan.add_argument("--ur-det", default="c", choices=["c", "ct"], help="Specifica deterministica per unit root panel")
    s_pan.add_argument("--n-factors", type=int, help="Numero fisso di fattori comuni per PANIC (default: IC_p2 automatico)")
    s_pan.add_argument("--dossier", help="Dossier JSON da arricchire in-place con panel_econometrics")
    s_pan.add_argument("--out")
    s_pan.set_defaults(func=cmd_panel)

    s = sub.add_parser("verify")
    s.add_argument("spec")
    s.add_argument("--dossier")
    s.add_argument("--audience", choices=["academic", "executive", "technical_operative"], help="Override profilo committente")
    s.add_argument("--objective", choices=["descriptive", "diagnostic_associative", "causal_inference", "predictive_segmentation"], help="Override obiettivo analitico")
    s.set_defaults(func=cmd_verify)

    s_proto = sub.add_parser("protocol", help="Definizione e compilazione operativa delle Research Questions")
    proto_subs = s_proto.add_subparsers(dest="protocol_action", required=True)

    p_init = proto_subs.add_parser("init", help="Inizializza un template di protocollo di ricerca")
    p_init.add_argument("--context", default="mining", choices=["mining", "commercial", "procurement", "general"])
    p_init.add_argument("--out")
    p_init.set_defaults(func=cmd_protocol_init)

    p_comp = proto_subs.add_parser("compile", help="Compila il protocollo in un piano operativo a fasi per l'agente")
    p_comp.add_argument("protocol", help="File JSON del protocollo")
    p_comp.add_argument("--dataset", required=True, help="Dataset target")
    p_comp.add_argument("--clean-out")
    p_comp.add_argument("--dossier-out")
    p_comp.add_argument("--spec-out")
    p_comp.add_argument("--out-dir")
    p_comp.add_argument("--out")
    p_comp.set_defaults(func=cmd_protocol_compile)

    p_eval = proto_subs.add_parser("evaluate", help="Valuta le RQ rispetto all'econometric dossier")
    p_eval.add_argument("protocol", help="File JSON del protocollo")
    p_eval.add_argument("--dossier", required=True, help="File JSON del dossier econometrico")
    p_eval.add_argument("--out")
    p_eval.set_defaults(func=cmd_protocol_evaluate)

    s = sub.add_parser("render")
    s.add_argument("dataset")
    s.add_argument("--spec", required=True)
    s.add_argument("--dossier")
    s.add_argument("--out-dir", default=str(ROOT / "results"))
    s.add_argument("--audience", choices=["academic", "executive", "technical_operative"], help="Override profilo committente")
    s.add_argument("--objective", choices=["descriptive", "diagnostic_associative", "causal_inference", "predictive_segmentation"], help="Override obiettivo analitico")
    s.add_argument("--force", action="store_true", help="compila anche con violazioni del quality gate")
    s.set_defaults(func=cmd_render)

    s_audit = sub.add_parser("audit-pdf", help="Esegue l'audit post-render di qualità, tipografia e riconciliazione su PDF vettoriale")
    s_audit.add_argument("pdf", help="Percorso del file PDF da audire")
    s_audit.add_argument("--manifest", help="Percorso opzionale del FactsManifest JSON per la riconciliazione numerica")
    s_audit.set_defaults(func=cmd_audit_pdf)

    s_schema = sub.add_parser(
        "schema-audit",
        help="Audit deterministico di data quality, integrita referenziale PK/FK, cardinalita join e diagramma ER Mermaid",
    )
    s_schema.add_argument("source", help="Percorso a database SQLite (.db/.sqlite), cartella multi-tabella o file tabellare")
    s_schema.add_argument(
        "--fk",
        action="append",
        help="Regola FK esplicita nel formato child_table.child_col:parent_table.parent_col (ripetibile)",
    )
    s_schema.add_argument("--no-infer-fks", action="store_true", help="Disattiva inferenza automatica delle chiavi esterne *_id")
    s_schema.add_argument("--mermaid", help="Percorso opzionale file .md dove salvare il solo diagramma ER Mermaid")
    s_schema.add_argument("--doc", help="Percorso opzionale file .md dove scrivere in chiaro il documento completo di Schema Manifest e Data Quality")
    s_schema.add_argument("--out", help="Percorso opzionale file JSON del manifest completo")
    s_schema.set_defaults(func=cmd_schema_audit)
    return p


def main(argv: Optional[list] = None) -> int:
    from worker.license_guard import LicenseError, require_valid_license

    args = build_parser().parse_args(argv)
    try:
        require_valid_license()
    except LicenseError as exc:
        _emit({"status": "license_error", "error": str(exc)})
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
