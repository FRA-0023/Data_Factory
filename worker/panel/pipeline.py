"""Pipeline end-to-end di econometria panel."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence

import pandas as pd

from worker.contracts.econometrics import IdentificationGateDiagnostic
from worker.contracts.panel_econometrics import (
    CrossSectionalDependenceResult,
    HausmanTestResult,
    PanelADLIRFPoint,
    PanelADLLongRunResult,
    PanelADLVariantResult,
    PanelDynamicsResult,
    PanelEconometricsResult,
    PanelFTestResult,
    PanelLPEquivalenceCheck,
    PanelLPHorizonPoint,
    PanelLPSuiteResult,
    PanelUnitRootFirstGenResult,
    PanelUnitRootSecondGenResult,
)

from worker.panel.core import prepare_panel_frame
from worker.panel.diagnostics import (
    compute_pesaran_cd,
    run_f_test_individual,
    run_f_test_time,
    run_hausman_and_mundlak,
)
from worker.panel.estimators import (
    estimate_between,
    estimate_pooled_ols,
    estimate_random_effects,
    estimate_within_fe,
)
from worker.panel.heterogeneous import (
    estimate_ccemg,
    estimate_ccep,
    estimate_mean_group,
    run_pesaran_yamagata_test,
)
from worker.panel.dynamics import (
    run_country_adf_battery,
    run_panel_adl_suite,
    run_panel_lp_suite,
)
from worker.panel.unit_root import (
    run_panel_unit_root_first_gen,
    run_panel_unit_root_second_gen,
)


def run_panel_econometrics(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    dependent_var: str,
    regressors: Sequence[str],
    cluster_se: bool = True,
    run_unit_roots: bool = True,
    unit_root_deterministic: Literal["c", "ct"] = "c",
    n_panic_factors: Optional[int] = None,
    run_dynamics: bool = False,
    max_horizon: int = 5,
) -> PanelEconometricsResult:
    """
    Esegue la pipeline econometrica panel completa secondo l'albero decisionale della letteratura:
    1) Pooled OLS, Between, Within FE (One-Way e Two-Way), Random Effects EGLS (One-Way e Two-Way).
    2) Test di selezione formale: F-test individuale, F-test temporale, Hausman (1978) + Mundlak (1978).
    3) Diagnostica avanzata macro-panel: Pesaran CD (dipendenza cross-section), Pesaran-Yamagata
       (omogeneità delle pendenze), CCEP, Mean Group e CCEMG.
    4) Batteria di radice unitaria panel di 1a generazione (LLC, IPS, MW) e 2a generazione (PANIC, CIPS).
    """
    clean_df, structure = prepare_panel_frame(df, entity_col, time_col, dependent_var, regressors)

    pols_res, _, ssr_pols = estimate_pooled_ols(clean_df, structure, dependent_var, regressors, cluster_se=cluster_se)
    between_out = estimate_between(clean_df, structure, dependent_var, regressors)
    between_res = between_out[0] if between_out else None
    sigma2_between = between_out[1] if between_out else None

    fe1_out = estimate_within_fe(clean_df, structure, dependent_var, regressors, effect="oneway", cluster_se=cluster_se)
    fe1_res = fe1_out[0] if fe1_out else None
    fe2_out = estimate_within_fe(clean_df, structure, dependent_var, regressors, effect="twoway", cluster_se=cluster_se)
    fe2_res = fe2_out[0] if fe2_out else None

    re1_out = (
        estimate_random_effects(
            clean_df, structure, dependent_var, regressors,
            sigma2_eps=fe1_out[3], sigma2_between=sigma2_between, effect="oneway", cluster_se=cluster_se,
        )
        if fe1_out is not None
        else None
    )
    re1_res = re1_out[0] if re1_out else None

    re2_out = (
        estimate_random_effects(
            clean_df, structure, dependent_var, regressors,
            sigma2_eps=fe2_out[3], sigma2_between=sigma2_between, effect="twoway", cluster_se=cluster_se,
        )
        if fe2_out is not None
        else None
    )
    re2_res = re2_out[0] if re2_out else None

    f_ind: Optional[PanelFTestResult] = None
    if fe1_res is not None and fe1_out is not None:
        f_ind = run_f_test_individual(structure, ssr_pols, fe1_out[2], fe1_res.df_resid)

    f_time: Optional[PanelFTestResult] = None
    if fe1_out is not None and fe2_out is not None and fe2_res is not None:
        f_time = run_f_test_time(structure, fe1_out[2], fe2_out[2], fe2_res.df_resid)

    haus_1: Optional[HausmanTestResult] = None
    if fe1_out is not None and re1_out is not None:
        haus_1 = run_hausman_and_mundlak(
            clean_df, structure, dependent_var, regressors,
            fe1_out[0], fe1_out[4], re1_out[0], re1_out[1],
            compared_label="within_oneway_vs_random_effects_oneway",
        )

    haus_2: Optional[HausmanTestResult] = None
    if fe2_out is not None and re2_out is not None:
        haus_2 = run_hausman_and_mundlak(
            clean_df, structure, dependent_var, regressors,
            fe2_out[0], fe2_out[4], re2_out[0], re2_out[1],
            compared_label="within_twoway_vs_random_effects_twoway",
        )

    csd_dep = compute_pesaran_cd(clean_df, entity_col, time_col, dependent_var, label=dependent_var)
    csd_fe: Optional[CrossSectionalDependenceResult] = None
    if fe1_out is not None:
        res_df = clean_df[[entity_col, time_col]].copy()
        res_df["_fe_resid"] = fe1_out[1]
        csd_fe = compute_pesaran_cd(res_df, entity_col, time_col, "_fe_resid", label="within_fe_residuals")

    slope_hom = run_pesaran_yamagata_test(clean_df, structure, dependent_var, regressors)
    ccep_res = estimate_ccep(clean_df, structure, dependent_var, regressors)
    mg_res = estimate_mean_group(clean_df, structure, dependent_var, regressors)
    ccemg_res = estimate_ccemg(clean_df, structure, dependent_var, regressors)

    # Batteria radice unitaria panel su tutte le variabili tempo-varianti se T medio >= 8
    ur_first: Dict[str, PanelUnitRootFirstGenResult] = {}
    ur_second: Dict[str, PanelUnitRootSecondGenResult] = {}
    if run_unit_roots and structure.mean_periods >= 8.0:
        ur_vars = [dependent_var, *structure.time_varying_regressors]
        for v in ur_vars:
            try:
                ur_first[v] = run_panel_unit_root_first_gen(
                    clean_df, entity_col, time_col, v, deterministic=unit_root_deterministic
                )
            except Exception:
                pass
            try:
                ur_second[v] = run_panel_unit_root_second_gen(
                    clean_df, entity_col, time_col, v, deterministic=unit_root_deterministic, n_factors=n_panic_factors
                )
            except Exception:
                pass

    # Selezione deterministica dello stimatore raccomandato tramite albero a gate sequenziali
    diagnostics: List[IdentificationGateDiagnostic] = []
    has_csd = bool(csd_fe and csd_fe.csd_detected_5pct)
    has_slope_het = bool(slope_hom and slope_hom.reject_homogeneity_5pct)

    if f_ind is not None:
        diagnostics.append(
            IdentificationGateDiagnostic(
                estimator="panel_f_test_individual",
                assumption_name="homogeneous_entity_intercepts",
                passed=not f_ind.reject_h0_5pct,
                diagnostic_stat=f_ind.f_stat,
                threshold=0.05,
                action_taken="pooled_ols_sufficient" if not f_ind.reject_h0_5pct else "individual_effects_required",
                rationale=f_ind.rationale,
            )
        )

    if haus_1 is not None:
        exo_ok = not (haus_1.reject_h0_5pct or bool(haus_1.mundlak_reject_h0_5pct))
        diagnostics.append(
            IdentificationGateDiagnostic(
                estimator="hausman_mundlak_oneway",
                assumption_name="random_effects_orthogonality",
                passed=exo_ok,
                diagnostic_stat=haus_1.chi2_stat,
                threshold=0.05,
                action_taken="random_effects_consistent_efficient" if exo_ok else "fixed_effects_required_endogeneity",
                rationale=haus_1.rationale,
            )
        )

    if f_time is not None:
        diagnostics.append(
            IdentificationGateDiagnostic(
                estimator="panel_f_test_time",
                assumption_name="zero_common_time_shocks",
                passed=not f_time.reject_h0_5pct,
                diagnostic_stat=f_time.f_stat,
                threshold=0.05,
                action_taken="oneway_sufficient" if not f_time.reject_h0_5pct else "twoway_time_effects_required",
                rationale=f_time.rationale,
            )
        )

    if csd_fe is not None:
        diagnostics.append(
            IdentificationGateDiagnostic(
                estimator="pesaran_cd_test",
                assumption_name="cross_sectional_independence",
                passed=not csd_fe.csd_detected_5pct,
                diagnostic_stat=csd_fe.pesaran_cd_stat,
                threshold=0.05,
                action_taken="standard_fe_re_valid" if not csd_fe.csd_detected_5pct else "common_factor_cce_recommended",
                rationale=(
                    f"Pesaran CD sui residui FE = {csd_fe.pesaran_cd_stat:.3f} (p = {csd_fe.p_value:.4e}, "
                    f"rho_medio = {csd_fe.avg_pair_corr:.3f})."
                ),
            )
        )

    if slope_hom is not None:
        diagnostics.append(
            IdentificationGateDiagnostic(
                estimator="pesaran_yamagata_delta",
                assumption_name="slope_homogeneity",
                passed=not slope_hom.reject_homogeneity_5pct,
                diagnostic_stat=slope_hom.delta_adj_stat,
                threshold=0.05,
                action_taken="pooled_slopes_valid" if not slope_hom.reject_homogeneity_5pct else "heterogeneous_slopes_mg_ccemg",
                rationale=slope_hom.rationale,
            )
        )

    # Priorità gerarchica di selezione: fattori comuni/eterogeneità -> effetti individuali/temporali -> Hausman
    if has_csd and has_slope_het and ccemg_res is not None and structure.mean_periods >= 10:
        rec: Literal[
            "POOLED_OLS",
            "RANDOM_EFFECTS_ONEWAY",
            "FIXED_EFFECTS_ONEWAY",
            "RANDOM_EFFECTS_TWOWAY",
            "FIXED_EFFECTS_TWOWAY",
            "CCEP",
            "CCEMG",
        ] = "CCEMG"
    elif has_csd and ccep_res is not None and structure.mean_periods >= 10:
        rec = "CCEP"
    elif f_ind is not None and not f_ind.reject_h0_5pct:
        rec = "POOLED_OLS"
    else:
        use_twoway = bool(f_time and f_time.reject_h0_5pct)
        if use_twoway:
            exo_2 = bool(haus_2 and not (haus_2.reject_h0_5pct or bool(haus_2.mundlak_reject_h0_5pct)))
            rec = "RANDOM_EFFECTS_TWOWAY" if (exo_2 and re2_res is not None) else "FIXED_EFFECTS_TWOWAY"
        else:
            exo_1 = bool(haus_1 and not (haus_1.reject_h0_5pct or bool(haus_1.mundlak_reject_h0_5pct)))
            rec = "RANDOM_EFFECTS_ONEWAY" if (exo_1 and re1_res is not None) else "FIXED_EFFECTS_ONEWAY"

    summary = (
        f"Analisi panel su {structure.n_obs} osservazioni (N={structure.n_entities} entità, "
        f"T={'bilanciato ' + str(structure.n_periods) if structure.is_balanced else f'{structure.min_periods}..{structure.max_periods}'}). "
        + (f"F-test individuale p={f_ind.p_value:.4e}; " if f_ind else "")
        + (f"Hausman p={haus_1.p_value:.4e}; " if haus_1 else "")
        + (f"Pesaran CD residui={csd_fe.pesaran_cd_stat:.2f} (p={csd_fe.p_value:.4e}); " if csd_fe else "")
        + f"Stimatore raccomandato: {rec}."
    )

    dynamics_res: Optional[PanelDynamicsResult] = None
    if run_dynamics and structure.mean_periods >= 8.0:
        try:
            adf_bat = {
                v: run_country_adf_battery(clean_df, entity_col, time_col, v)
                for v in [dependent_var, regressors[0]]
            }
            lp_raw = run_panel_lp_suite(clean_df, entity_col, time_col, max_horizon=max_horizon)
            adl_raw = run_panel_adl_suite(clean_df, entity_col, time_col, horizon=max_horizon + 1)

            lp_model = PanelLPSuiteResult(
                sd_shock_baseline_h0=lp_raw["sd_dTariff_baseline_h0"],
                baseline_1pp=[PanelLPHorizonPoint(**r) for r in lp_raw["baseline_1pp"]],
                baseline_1sd=[PanelLPHorizonPoint(**r) for r in lp_raw["baseline_1sd"]],
                variant_a_growth=[PanelLPHorizonPoint(**r) for r in lp_raw["variant_a_growth"]],
                variant_b_level_tariff=[PanelLPHorizonPoint(**r) for r in lp_raw["variant_b_level_tariff"]],
                variant_c_level_output=[PanelLPHorizonPoint(**r) for r in lp_raw["variant_c_level_output"]],
                variant_d_tariff_path=[PanelLPHorizonPoint(**r) for r in lp_raw["variant_d_tariff_path"]],
                timing_lagged_shock=[PanelLPHorizonPoint(**r) for r in lp_raw["timing_lagged_shock"]],
                level_output_equivalence=[PanelLPEquivalenceCheck(**r) for r in lp_raw["level_output_equivalence"]],
            )
            adl_models = {
                nm: PanelADLVariantResult(
                    n_obs=val["n_obs"],
                    n_entities=val["n_entities"],
                    n_periods=val["n_periods"],
                    pesaran_cd=CrossSectionalDependenceResult(**val["pesaran_cd"]) if val["pesaran_cd"] else None,
                    irf_level_nw=[PanelADLIRFPoint(**r) for r in val["irf_level_nw"]["irf"]],
                    irf_level_scc=[PanelADLIRFPoint(**r) for r in val["irf_level_scc"]["irf"]],
                    long_run_nw=PanelADLLongRunResult(**val["irf_level_nw"]["long_run"]),
                    long_run_scc=PanelADLLongRunResult(**val["irf_level_scc"]["long_run"]),
                )
                for nm, val in adl_raw.items()
            }
            h4 = lp_model.baseline_1sd[min(4, len(lp_model.baseline_1sd) - 1)]
            d_end = lp_model.variant_d_tariff_path[-1]
            dyn_sum = (
                f"Panel LP (1 SD = {lp_model.sd_shock_baseline_h0:.3f} pp): "
                f"risposta output a h={h4.horizon} pari a {h4.irf:.3f}% (NW 90% [{h4.nw_low90:.3f}, {h4.nw_up90:.3f}]). "
                f"Persistenza dazio a h={d_end.horizon}: {d_end.irf:.3f} pp."
            )
            dynamics_res = PanelDynamicsResult(
                adf_battery=adf_bat,
                lp_suite=lp_model,
                adl_suite=adl_models,
                summary_text=dyn_sum,
            )
        except Exception:
            dynamics_res = None

    return PanelEconometricsResult(
        structure=structure,
        dependent_var=dependent_var,
        regressors=list(regressors),
        pooled_ols=pols_res,
        between=between_res,
        within_oneway=fe1_res,
        within_twoway=fe2_res,
        random_effects_oneway=re1_res,
        random_effects_twoway=re2_res,
        ccep=ccep_res,
        mean_group=mg_res,
        ccemg=ccemg_res,
        f_test_individual=f_ind,
        f_test_time=f_time,
        hausman_oneway=haus_1,
        hausman_twoway=haus_2,
        csd_on_dependent=csd_dep,
        csd_on_fe_residuals=csd_fe,
        slope_homogeneity=slope_hom,
        unit_root_first_gen=ur_first,
        unit_root_second_gen=ur_second,
        recommended_estimator=rec,
        selection_diagnostics=diagnostics,
        dynamics=dynamics_res,
        summary_text=summary,
    )
