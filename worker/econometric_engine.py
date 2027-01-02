"""
Motore econometrico deterministico di Data Factory OS.
Esegue statistiche descrittive, concentrazione (HHI, Gini, Pareto), test non parametrici con effect size
e correzione FDR, diagnostica di multicollinearità (VIF) e decomposizioni condizionate.
Gli stimatori avanzati (OLS robusto, DiD, RDD) risiedono in worker/econometric_advanced.py.
Emette un contratto tipizzato: EconometricDossier (Pydantic v2).
"""

import math
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

from worker.econometric_advanced import (
    benjamini_hochberg,
    cliffs_delta,
    cohens_d,
    compute_cohort_did,
    compute_local_rdd,
    compute_ols_robust,
    compute_vif_table,
    compute_within_group_decomposition,
    effect_magnitude,
    gini_coefficient,
    median_diff_ci,
)
from worker.contracts import (
    humanize_label,
    humanize_archetype,
    IdentificationGateDiagnostic,
    IdentificationRegime,
    EconomicRole,
    EconomicSchemaMapping,
    UnivariateStatistic,
    ConcentrationMetrics,
    HypothesisTestResult,
    MulticollinearityPair,
    DynamicKPIItem,
    EconometricExhibitPlan,
    EconometricDossier,
    FactsManifest,
    ModelFactSpec,
)


def format_euro_val(val: float, unit: str = "€", lang: str = "en") -> str:
    """Formatta un valore numerico con standard di localizzazione (IT o EN)."""
    if math.isnan(val):
        return "N/A" if lang == "en" else "N/D"
    abs_val = abs(val)
    sign = "-" if val < 0 else ""
    if abs_val >= 1_000_000:
        res = f"{sign}{abs_val / 1_000_000:.1f}M {unit}".strip()
    elif abs_val >= 1_000:
        res = f"{sign}{abs_val / 1_000:.1f}k {unit}".strip()
    else:
        res = f"{sign}{abs_val:.1f} {unit}".strip()
    if lang == "it":
        res = res.replace(".", ",")
    return res


class EconometricEngine:
    """
    Motore matematico ed econometrico puro di Data Factory OS.
    Opera su puntatori astratti isolando il calcolo da qualsiasi allucinazione di testo.
    """

    @staticmethod
    def compute_dossier(
        df: pd.DataFrame,
        mapping: EconomicSchemaMapping,
        dataset_name: str = "dataset.csv",
        cleaning_summary: Optional[str] = None,
        lang: str = "en"
    ) -> EconometricDossier:
        total_rows, total_cols = df.shape

        # Oltre 250.000 righe si usa un campione riproducibile (seed 42) per i calcoli pesanti
        calc_df = df
        if total_rows > 250_000:
            calc_df = df.sample(n=250_000, random_state=42)

        # 1. Identificazione dell'Archetipo di Dominio
        archetype = EconometricEngine._detect_domain_archetype(calc_df, mapping)

        # 2. Statistiche Univariate per tutte le grandezze continue
        univariate_stats = EconometricEngine._compute_univariate_stats(calc_df, mapping)

        # 3. Metriche di Concentrazione Industriale (HHI e Pareto)
        concentration = EconometricEngine._compute_concentration(calc_df, mapping, lang=lang)

        # 4. Test Statistici di Ipotesi (Mann-Whitney U su target)
        hypothesis_tests = EconometricEngine._compute_hypothesis_tests(calc_df, mapping, lang=lang)

        # 5. Multicollinearità
        multicollinear_pairs = EconometricEngine._compute_multicollinearity(calc_df, mapping, lang=lang)

        cont_cols = [
            c for c, a in mapping.assignments.items()
            if a.role in {EconomicRole.MONETARY_FLOW, EconomicRole.VOLUME_EXPOSURE, EconomicRole.ECONOMIC_RATIO}
            and c in calc_df.columns
            and np.issubdtype(calc_df[c].dtype, np.number)
        ]
        vif_table = compute_vif_table(calc_df, cont_cols)
        vif_by_col = {v.feature: v.vif for v in vif_table}
        spearman_matrix = (
            calc_df[cont_cols].corr(method="spearman")
            if len(cont_cols) >= 2
            else pd.DataFrame()
        )
        for pair in multicollinear_pairs:
            pair.vif_max = max(vif_by_col.get(pair.feature_a, 0.0), vif_by_col.get(pair.feature_b, 0.0))
            if pair.feature_a in spearman_matrix.columns and pair.feature_b in spearman_matrix.columns:
                rho_val = spearman_matrix.loc[pair.feature_a, pair.feature_b]
                if pd.notna(rho_val):
                    pair.spearman_rho = round(float(rho_val), 3)

        conditional = []
        group_cols = mapping.get_columns_by_role(EconomicRole.CATEGORICAL_SEGMENT)
        if group_cols and cont_cols:
            cov_col = cont_cols[1] if len(cont_cols) > 1 else None
            dec = compute_within_group_decomposition(calc_df, cont_cols[0], group_cols[0], covariate_col=cov_col, time_col=mapping.time_col)
            if dec:
                conditional.append(dec)

        # 6. KPI Dinamici Direzionali
        kpis = EconometricEngine._build_dynamic_kpis(calc_df, mapping, archetype, univariate_stats, concentration, lang=lang)

        # 7. Raccomandazione Deterministica Exhibit Grafici
        recommended_exhibits = EconometricEngine._build_exhibit_plans(calc_df, mapping, archetype, univariate_stats, hypothesis_tests, concentration, lang=lang)

        # 8. Ground Truth Facts (Verità empiriche verificate)
        ground_truth_facts = EconometricEngine._generate_ground_truth_facts(
            df, mapping, archetype, univariate_stats, concentration, hypothesis_tests, kpis, lang=lang
        )

        humanizer = EconometricEngine._make_text_humanizer(list(df.columns), lang=lang)
        for kpi in kpis:
            kpi.label, kpi.sub = humanizer(kpi.label), humanizer(kpi.sub)
        ground_truth_facts = [humanizer(f) for f in ground_truth_facts]
        for plan in recommended_exhibits:
            plan.title, plan.takeaway = humanizer(plan.title), humanizer(plan.takeaway)

        return EconometricDossier(
            dataset_name=dataset_name,
            total_rows=total_rows,
            total_cols=total_cols,
            domain_archetype=archetype,
            schema_mapping=mapping,
            kpis=kpis,
            univariate_stats=univariate_stats,
            concentration=concentration,
            hypothesis_tests=hypothesis_tests,
            multicollinear_pairs=multicollinear_pairs,
            vif_table=vif_table,
            conditional_decompositions=conditional,
            human_labels={c: humanize_label(c) for c in df.columns},
            recommended_exhibits=recommended_exhibits,
            ground_truth_facts=ground_truth_facts,
            cleaning_summary=cleaning_summary
        )

    @staticmethod
    def _detect_domain_archetype(df: pd.DataFrame, mapping: EconomicSchemaMapping) -> str:
        time_col = mapping.time_col
        target_col = mapping.target_col
        entity_col = mapping.entity_col
        monetary_cols = mapping.get_columns_by_role(EconomicRole.MONETARY_FLOW)
        volume_cols = mapping.get_columns_by_role(EconomicRole.VOLUME_EXPOSURE)

        if time_col and entity_col and df[time_col].nunique() > 2:
            return "macro_panel"
        if target_col and (df[target_col].nunique() == 2 or df[target_col].nunique() <= 5):
            return "risk_credit"
        if monetary_cols and (volume_cols or entity_col):
            return "micro_commercial"
        if any("capacity" in c.lower() or "mw" in c.lower() for c in df.columns):
            return "operations_cost"
        return "general_economic"

    @staticmethod
    def _compute_univariate_stats(
        df: pd.DataFrame,
        mapping: EconomicSchemaMapping
    ) -> Dict[str, UnivariateStatistic]:
        stats_dict = {}
        candidate_roles = {EconomicRole.MONETARY_FLOW, EconomicRole.VOLUME_EXPOSURE, EconomicRole.ECONOMIC_RATIO}

        for col, assign in mapping.assignments.items():
            if assign.role not in candidate_roles:
                continue
            if not np.issubdtype(df[col].dtype, np.number):
                continue

            series = df[col].dropna()
            if len(series) == 0:
                continue

            vals = series.values
            count = len(vals)
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=1)) if count > 1 else 0.0
            med_val = float(np.median(vals))
            q25 = float(np.percentile(vals, 25))
            q75 = float(np.percentile(vals, 75))
            iqr = q75 - q25
            min_val = float(np.min(vals))
            max_val = float(np.max(vals))

            # Asimmetria distributiva: valori elevati (>1.5) segnalano code pesanti a destra tipiche di flussi finanziari o fatturati, sconsigliando modelli lineari privi di trasformazioni logaritmiche.
            skew_val = float(stats.skew(vals)) if count > 2 and std_val > 0 else 0.0

            # Rilevamento empirico delle code estreme tramite intervallo interquartilico per quantificare la vulnerabilita del campione a shock puntuali.
            if iqr > 0:
                lower_bound = q25 - 1.5 * iqr
                upper_bound = q75 + 1.5 * iqr
                outliers_count = np.sum((vals < lower_bound) | (vals > upper_bound))
                outliers_pct = float((outliers_count / count) * 100.0)
            else:
                outliers_pct = 0.0

            # Rapporto di divergenza media/mediana: scostamenti significativi da 1.0 indicano che la media aritmetica sovrastima l'osservazione tipica a causa della concentrazione nei percentili alti.
            scale_ratio = float(mean_val / med_val) if abs(med_val) > 1e-9 else 1.0

            unit = EconometricEngine._infer_unit(col, assign.role)

            stats_dict[col] = UnivariateStatistic(
                column=col,
                role=assign.role,
                unit=unit,
                count=count,
                mean=mean_val,
                std=std_val,
                median=med_val,
                q25=q25,
                q75=q75,
                iqr=iqr,
                min_val=min_val,
                max_val=max_val,
                skewness=skew_val,
                tukey_outliers_pct=outliers_pct,
                scale_divergence_ratio=scale_ratio,
                human_label=humanize_label(col),
                cv=float(std_val / abs(mean_val)) if abs(mean_val) > 1e-12 else 0.0,
                gini=gini_coefficient(vals)
            )
        return stats_dict

    @staticmethod
    def _compute_concentration(
        df: pd.DataFrame,
        mapping: EconomicSchemaMapping,
        lang: str = "en"
    ) -> Optional[ConcentrationMetrics]:
        dim_candidates = mapping.get_columns_by_role(EconomicRole.CATEGORICAL_SEGMENT) or mapping.get_columns_by_role(EconomicRole.ENTITY_ID)
        val_candidates = mapping.get_columns_by_role(EconomicRole.MONETARY_FLOW) or mapping.get_columns_by_role(EconomicRole.VOLUME_EXPOSURE)

        if not dim_candidates or not val_candidates:
            return None

        dim_col = dim_candidates[0]
        val_col = val_candidates[0]
        if dim_col not in df.columns or val_col not in df.columns or not np.issubdtype(df[val_col].dtype, np.number):
            return None

        grouped = df.groupby(dim_col)[val_col].sum().sort_values(ascending=False)
        grouped = grouped[grouped > 0]
        total_val = float(grouped.sum())
        if total_val <= 0 or grouped.empty:
            return None

        shares_pct = (grouped / total_val) * 100.0
        hhi = float(np.sum(shares_pct ** 2))

        if lang == "en":
            if hhi < 1500:
                hhi_qual = "competitive / balanced"
            elif hhi <= 2500:
                hhi_qual = "moderate concentration"
            else:
                hhi_qual = "high concentration / oligopoly"
        else:
            if hhi < 1500:
                hhi_qual = "concorrenziale / bilanciato"
            elif hhi <= 2500:
                hhi_qual = "moderata concentrazione"
            else:
                hhi_qual = "forte polarizzazione / oligopolio"

        top_1 = float(shares_pct.iloc[0]) if len(shares_pct) >= 1 else 0.0
        top_4 = float(shares_pct.iloc[:4].sum()) if len(shares_pct) >= 4 else float(shares_pct.sum())

        # Verifica del principio di Pareto: calcola la quota assorbita dal primo quintile (top 20%) delle entita; quote >= 70% confermano fragilita strutturale per dipendenza da pochi account chiave.
        top_20_count = max(1, int(len(grouped) * 0.20))
        top_20_share = float(shares_pct.iloc[:top_20_count].sum())
        is_pareto = bool(top_20_share >= 70.0)

        return ConcentrationMetrics(
            dimension_col=dim_col,
            metric_col=val_col,
            hhi_index=round(hhi, 1),
            hhi_qualification=hhi_qual,
            top_1_share_pct=round(top_1, 1),
            top_4_share_pct=round(top_4, 1),
            top_20_pct_share_pareto=round(top_20_share, 1),
            is_pareto_skewed=is_pareto,
            gini_coefficient=gini_coefficient(grouped.values)
        )

    @staticmethod
    def _compute_hypothesis_tests(
        df: pd.DataFrame,
        mapping: EconomicSchemaMapping,
        lang: str = "en"
    ) -> List[HypothesisTestResult]:
        target_col = mapping.target_col
        if not target_col or df[target_col].nunique() != 2:
            return []

        results = []
        classes = sorted(df[target_col].dropna().unique())
        grp0 = df[df[target_col] == classes[0]]
        grp1 = df[df[target_col] == classes[1]]

        continuous_cols = (
            mapping.get_columns_by_role(EconomicRole.MONETARY_FLOW) +
            mapping.get_columns_by_role(EconomicRole.VOLUME_EXPOSURE) +
            mapping.get_columns_by_role(EconomicRole.ECONOMIC_RATIO)
        )

        for col in continuous_cols:
            if not np.issubdtype(df[col].dtype, np.number):
                continue

            s0 = grp0[col].dropna()
            s1 = grp1[col].dropna()
            if len(s0) < 3 or len(s1) < 3:
                continue

            stat, p_val = stats.mannwhitneyu(s0, s1, alternative="two-sided")
            m0 = float(np.median(s0))
            m1 = float(np.median(s1))
            delta_pct = float(((m1 - m0) / m0) * 100.0) if abs(m0) > 1e-9 else 0.0

            if lang == "en":
                direction = "increase" if m1 > m0 else ("decrease" if m1 < m0 else "unchanged")
            else:
                direction = "incremento" if m1 > m0 else ("decremento" if m1 < m0 else "invariato")

            c_delta = cliffs_delta(s0.values, s1.values)
            c_d = cohens_d(s0.values, s1.values)
            ci_low, ci_high = median_diff_ci(s0.values, s1.values)

            results.append(HypothesisTestResult(
                feature=col,
                target=target_col,
                test_name="Mann-Whitney U",
                statistic=float(stat),
                p_value=float(p_val),
                is_statistically_significant=bool(p_val < 0.05),
                group_0_median=round(m0, 2),
                group_1_median=round(m1, 2),
                delta_median_pct=round(delta_pct, 1),
                effect_direction=direction,
                cliffs_delta=round(c_delta, 4),
                cohens_d=round(c_d, 4),
                effect_magnitude=effect_magnitude(c_delta),
                ci95_delta_low=ci_low,
                ci95_delta_high=ci_high
            ))

        qs = benjamini_hochberg([r.p_value for r in results])
        for r, q in zip(results, qs):
            r.q_value_fdr = q
            r.fdr_significant = bool(q < 0.05)

        results.sort(key=lambda r: r.p_value)
        return results

    @staticmethod
    def _compute_multicollinearity(
        df: pd.DataFrame,
        mapping: EconomicSchemaMapping,
        threshold: float = 0.70,
        lang: str = "en"
    ) -> List[MulticollinearityPair]:
        continuous_cols = [
            c for c, a in mapping.assignments.items()
            if a.role in {EconomicRole.MONETARY_FLOW, EconomicRole.VOLUME_EXPOSURE, EconomicRole.ECONOMIC_RATIO}
            and np.issubdtype(df[c].dtype, np.number)
        ]

        if len(continuous_cols) < 2:
            return []

        corr_matrix = df[continuous_cols].corr(method="pearson")
        pairs = []

        for i in range(len(continuous_cols)):
            for j in range(i + 1, len(continuous_cols)):
                col_a = continuous_cols[i]
                col_b = continuous_cols[j]
                r_val = corr_matrix.loc[col_a, col_b]
                if not math.isnan(r_val) and abs(r_val) >= threshold:
                    if lang == "en":
                        status = "CRITICAL (|r| >= 0.85)" if abs(r_val) >= 0.85 else "HIGH (|r| >= 0.70)"
                    else:
                        status = "CRITICA (|r| >= 0.85)" if abs(r_val) >= 0.85 else "ELEVATA (|r| >= 0.70)"
                    pairs.append(MulticollinearityPair(
                        feature_a=col_a,
                        feature_b=col_b,
                        pearson_r=round(float(r_val), 3),
                        status=status
                    ))

        pairs.sort(key=lambda p: abs(p.pearson_r), reverse=True)
        return pairs

    @staticmethod
    def _build_dynamic_kpis(
        df: pd.DataFrame,
        mapping: EconomicSchemaMapping,
        archetype: str,
        univariate: Dict[str, UnivariateStatistic],
        concentration: Optional[ConcentrationMetrics],
        lang: str = "en"
    ) -> List[DynamicKPIItem]:
        kpis = []

        # 1. Dimensione / Record Censiti
        kpis.append(DynamicKPIItem(
            label="Audited Perimeter" if lang == "en" else "Campione Censito",
            sub="Observations in perimeter" if lang == "en" else "Osservazioni nel perimetro",
            value=f"{len(df):,}" if lang == "en" else f"{len(df):,}".replace(",", ".")
        ))

        # 2. Metrica Primaria di Valore o Volume
        monetary_col = mapping.primary_monetary_col
        if monetary_col and monetary_col in univariate:
            u = univariate[monetary_col]
            tot_sum = float(df[monetary_col].sum())
            lbl_monetary = humanize_label(monetary_col, lang=lang)
            kpis.append(DynamicKPIItem(
                label="Total Exposure" if lang == "en" else "Valore Totale",
                sub=f"Aggregated sum {lbl_monetary}" if lang == "en" else f"Somma aggregata {lbl_monetary.lower()}",
                value=format_euro_val(tot_sum, u.unit, lang=lang)
            ))
            median_val = f"{u.median:.1f} {u.unit}"
            if lang == "it":
                median_val = median_val.replace(".", ",")
            kpis.append(DynamicKPIItem(
                label=f"Median {lbl_monetary}" if lang == "en" else f"Mediana {lbl_monetary.lower()}",
                sub=f"Robust centroid (IQR: {u.iqr:.1f})" if lang == "en" else f"Centroide non distorto (IQR: {u.iqr:.1f})",
                value=median_val
            ))
        elif mapping.primary_volume_col and mapping.primary_volume_col in univariate:
            v_col = mapping.primary_volume_col
            u = univariate[v_col]
            lbl_vol = humanize_label(v_col, lang=lang)
            median_val = f"{u.median:.1f} {u.unit}"
            if lang == "it":
                median_val = median_val.replace(".", ",")
            kpis.append(DynamicKPIItem(
                label="Median Volume" if lang == "en" else "Volume Mediano",
                sub=f"P50 centroid {lbl_vol}" if lang == "en" else f"Distribuzione P50 {lbl_vol.lower()}",
                value=median_val
            ))
        elif univariate:
            first_col = list(univariate.keys())[0]
            u = univariate[first_col]
            lbl_first = humanize_label(first_col, lang=lang)
            median_val = f"{u.median:.1f} {u.unit}"
            if lang == "it":
                median_val = median_val.replace(".", ",")
            kpis.append(DynamicKPIItem(
                label=f"Median {lbl_first}" if lang == "en" else f"Mediana {lbl_first.lower()}",
                sub=f"P50 centroid {lbl_first}" if lang == "en" else f"Distribuzione P50 {lbl_first.lower()}",
                value=median_val
            ))

        # 3. Target di Rischio o Concentrazione
        target_col = mapping.target_col
        if target_col and df[target_col].nunique() == 2:
            valid_target = df[target_col].dropna()
            classes = sorted(valid_target.unique())
            rate = float((valid_target == classes[1]).mean() * 100.0)
            rate_val = f"{rate:.1f}%" if lang == "en" else f"{rate:.1f}%".replace(".", ",")
            kpis.append(DynamicKPIItem(
                label="Risk Incidence" if lang == "en" else "Incidenza Rischio",
                sub=f"Rate {target_col}={classes[1]}" if lang == "en" else f"Tasso {target_col}={classes[1]}",
                value=rate_val
            ))
        elif concentration:
            hhi_val = f"{concentration.hhi_index:,.0f} pt" if lang == "en" else f"{concentration.hhi_index:,.0f} pt".replace(",", ".")
            kpis.append(DynamicKPIItem(
                label="HHI Index" if lang == "en" else "Indice HHI",
                sub=concentration.hhi_qualification,
                value=hhi_val
            ))

        # 4. Outlier o Concentrazione Top Share
        if concentration:
            pareto_val = f"{concentration.top_20_pct_share_pareto:.1f}%" if lang == "en" else f"{concentration.top_20_pct_share_pareto:.1f}%".replace(".", ",")
            kpis.append(DynamicKPIItem(
                label="Top 20% Pareto" if lang == "en" else "Top 20% Pareto",
                sub=f"Share on {concentration.dimension_col}" if lang == "en" else f"Quota detenuta su {concentration.dimension_col}",
                value=pareto_val
            ))
        elif univariate:
            first_stat = list(univariate.values())[0]
            tukey_val = f"{first_stat.tukey_outliers_pct:.1f}%" if lang == "en" else f"{first_stat.tukey_outliers_pct:.1f}%".replace(".", ",")
            kpis.append(DynamicKPIItem(
                label="Tukey Outliers" if lang == "en" else "Code Estreme Tukey",
                sub=f"Outliers on {first_stat.column}" if lang == "en" else f"Outliers su {first_stat.column}",
                value=tukey_val
            ))

        # Garantisce esattamente da 4 a 5 KPI
        return kpis[:5]

    @staticmethod
    def _build_exhibit_plans(
        df: pd.DataFrame,
        mapping: EconomicSchemaMapping,
        archetype: str,
        univariate: Dict[str, UnivariateStatistic],
        hypothesis_tests: List[HypothesisTestResult],
        concentration: Optional[ConcentrationMetrics],
        lang: str = "en"
    ) -> List[EconometricExhibitPlan]:
        plans = []

        # EXHIBIT 1: Skewness o Serie Storica
        time_col = mapping.time_col
        monetary_col = mapping.primary_monetary_col
        volume_col = mapping.primary_volume_col

        if archetype == "macro_panel" and time_col and monetary_col:
            entity_col = mapping.entity_col or "entity"
            plans.append(EconometricExhibitPlan(
                type="time_series_line",
                title=f"Time Series Trajectory of {monetary_col} Across {time_col}" if lang == "en" else f"Evoluzione temporale di {monetary_col} lungo {time_col}",
                takeaway="Historical comparative trajectory across the audited perimeter." if lang == "en" else "Traiettoria storica comparativa lungo l'orizzonte analizzato.",
                primary_col=time_col,
                secondary_col=monetary_col,
                group_col=entity_col,
                unit=univariate.get(monetary_col, UnivariateStatistic(column=monetary_col, role=EconomicRole.MONETARY_FLOW, count=0, mean=0, std=0, median=0, q25=0, q75=0, iqr=0, min_val=0, max_val=0, skewness=0, tukey_outliers_pct=0, scale_divergence_ratio=1)).unit
            ))
        elif monetary_col and monetary_col in univariate:
            u = univariate[monetary_col]
            plans.append(EconometricExhibitPlan(
                type="skewness_distribution",
                title=f"Distributive Morphology and Skewness of {monetary_col}" if lang == "en" else f"Morfologia distributiva e asimmetria di {monetary_col}",
                takeaway=f"Divergence between mean ({u.mean:.1f}) and median ({u.median:.1f}), skewness = {u.skewness:.2f}." if lang == "en" else f"Divergenza tra media ({u.mean:.1f}) e mediana ({u.median:.1f}), skewness = {u.skewness:.2f}.",
                primary_col=monetary_col,
                unit=u.unit
            ))

        # EXHIBIT 2: Rischio o Concentrazione
        target_col = mapping.target_col
        if target_col and volume_col and mapping.get_columns_by_role(EconomicRole.CATEGORICAL_SEGMENT):
            cat_col = mapping.get_columns_by_role(EconomicRole.CATEGORICAL_SEGMENT)[0]
            plans.append(EconometricExhibitPlan(
                type="volume_vs_risk",
                title=f"Volumetric Exposure vs. Risk Rate for {cat_col}" if lang == "en" else f"Esposizione volumetrica vs tasso di rischio per {cat_col}",
                takeaway="Quadrant mapping between operating volumes and target incidence." if lang == "en" else "Mappatura a quadranti tra volumi operativi e incidenza del target.",
                primary_col=cat_col,
                secondary_col=volume_col,
                group_col=target_col
            ))
        elif concentration:
            plans.append(EconometricExhibitPlan(
                type="pareto_concentration",
                title=f"Cumulative Pareto Concentration Curve on {concentration.dimension_col}" if lang == "en" else f"Curva di concentrazione cumulativa (Pareto) su {concentration.dimension_col}",
                takeaway=f"Top 20% cohort controls {concentration.top_20_pct_share_pareto:.1f}% of total volume (HHI = {concentration.hhi_index:,.0f})." if lang == "en" else f"Il top 20% degli operatori controlla il {concentration.top_20_pct_share_pareto:.1f}% del totale (HHI = {concentration.hhi_index:,.0f}).",
                primary_col=concentration.dimension_col,
                secondary_col=concentration.metric_col,
                top_n=8
            ))

        # EXHIBIT 3: Boxplot Condizionato o Scatter Bivariato
        if target_col and monetary_col:
            plans.append(EconometricExhibitPlan(
                type="conditional_boxplot",
                title=f"Conditional Dispersion of {monetary_col} Across {target_col} Classes" if lang == "en" else f"Dispersione condizionata di {monetary_col} per classe di {target_col}",
                takeaway="Population comparison isolating statistically significant median divergence." if lang == "en" else "Confronto tra le popolazioni: divergenza mediana riscontrata.",
                primary_col=target_col,
                secondary_col=monetary_col,
                unit=univariate.get(monetary_col, UnivariateStatistic(column=monetary_col, role=EconomicRole.MONETARY_FLOW, count=0, mean=0, std=0, median=0, q25=0, q75=0, iqr=0, min_val=0, max_val=0, skewness=0, tukey_outliers_pct=0, scale_divergence_ratio=1)).unit
            ))
        elif len(univariate) >= 2:
            cols = list(univariate.keys())
            plans.append(EconometricExhibitPlan(
                type="bivariate_scatter",
                title=f"Bivariate Relationship and OLS Trendline: {cols[0]} vs {cols[1]}" if lang == "en" else f"Relazione bivariata con trendline OLS tra {cols[0]} e {cols[1]}",
                takeaway="Continuous linear regression analysis with 95% confidence interval." if lang == "en" else "Analisi di regressione lineare continua con intervallo di confidenza al 95%.",
                primary_col=cols[0],
                secondary_col=cols[1]
            ))

        # EXHIBIT 4: Ranking Orizzontale
        cat_cols = mapping.get_columns_by_role(EconomicRole.CATEGORICAL_SEGMENT) or mapping.get_columns_by_role(EconomicRole.ENTITY_ID)
        if cat_cols and monetary_col:
            plans.append(EconometricExhibitPlan(
                type="horizontal_ranking",
                title=f"Comparative Ranking for {cat_cols[0]} on {monetary_col}" if lang == "en" else f"Graduatoria comparativa per {cat_cols[0]} su {monetary_col}",
                takeaway="Distribution of dominant cohorts ordered by cumulative economic magnitude." if lang == "en" else "Ripartizione delle prime categorie ordinate per grandezza economica.",
                primary_col=cat_cols[0],
                secondary_col=monetary_col,
                top_n=6,
                unit=univariate.get(monetary_col, UnivariateStatistic(column=monetary_col, role=EconomicRole.MONETARY_FLOW, count=0, mean=0, std=0, median=0, q25=0, q75=0, iqr=0, min_val=0, max_val=0, skewness=0, tukey_outliers_pct=0, scale_divergence_ratio=1)).unit
            ))

        return plans[:4]

    @staticmethod
    def _generate_ground_truth_facts(
        df: pd.DataFrame,
        mapping: EconomicSchemaMapping,
        archetype: str,
        univariate: Dict[str, UnivariateStatistic],
        concentration: Optional[ConcentrationMetrics],
        hypothesis_tests: List[HypothesisTestResult],
        kpis: List[DynamicKPIItem],
        lang: str = "en"
    ) -> List[str]:
        arch_label = humanize_archetype(archetype, lang=lang)
        if lang == "en":
            facts = [
                f"Dataset comprises {len(df):,} observations and {len(df.columns)} audited columns.",
                f"Identified economic domain archetype: {arch_label}."
            ]

            for kpi in kpis:
                facts.append(f"{kpi.label}: {kpi.value} ({kpi.sub}).")

            for col, u in list(univariate.items())[:3]:
                facts.append(
                    f"Variable '{col}' has a mean of {u.mean:.2f} {u.unit} and a median of {u.median:.2f} {u.unit} "
                    f"(skewness = {u.skewness:.2f}, Tukey outliers = {u.tukey_outliers_pct:.1f}%)."
                )

            if concentration:
                facts.append(
                    f"Industrial concentration across {concentration.dimension_col}: HHI Index at {concentration.hhi_index:,.0f} ({concentration.hhi_qualification}). "
                    f"Top 20% controls {concentration.top_20_pct_share_pareto:.1f}% of total volume/value."
                )

            for ht in hypothesis_tests[:2]:
                sig_str = "statistically significant (p < 0.05)" if ht.is_statistically_significant else "not significant"
                facts.append(
                    f"Mann-Whitney U test on {ht.feature} against target {ht.target}: {ht.effect_direction} divergence "
                    f"of {ht.delta_median_pct:.1f}% (group 0 median = {ht.group_0_median:.2f} vs group 1 median = {ht.group_1_median:.2f}, "
                    f"p-value = {ht.p_value:.4e}, {sig_str})."
                )
        else:
            facts = [
                f"Dataset composto da {len(df):,} osservazioni e {len(df.columns)} colonne censite.",
                f"Archetipo economico rilevato: {arch_label}."
            ]

            for kpi in kpis:
                facts.append(f"{kpi.label}: {kpi.value} ({kpi.sub}).")

            for col, u in list(univariate.items())[:3]:
                facts.append(
                    f"La variabile {col} ha una media di {u.mean:.2f} {u.unit} e una mediana di {u.median:.2f} {u.unit} "
                    f"(skewness = {u.skewness:.2f}, outliers Tukey = {u.tukey_outliers_pct:.1f}%)."
                )

            if concentration:
                facts.append(
                    f"Concentrazione su {concentration.dimension_col}: Indice HHI pari a {concentration.hhi_index:,.0f} ({concentration.hhi_qualification}). "
                    f"Il top 20% controlla il {concentration.top_20_pct_share_pareto:.1f}% del volume/valore complessivo."
                )

            for ht in hypothesis_tests[:2]:
                sig_str = "statisticamente significativa (p < 0.05)" if ht.is_statistically_significant else "non significativa"
                facts.append(
                    f"Test di Mann-Whitney U su {ht.feature} rispetto al target {ht.target}: divergenza {ht.effect_direction} "
                    f"del {ht.delta_median_pct:.1f}% (mediana classe 0 = {ht.group_0_median:.2f} vs classe 1 = {ht.group_1_median:.2f}, "
                    f"p-value = {ht.p_value:.4e}, {sig_str})."
                )

        return facts

    @staticmethod
    def _make_text_humanizer(columns: List[str], lang: str = "it"):
        """Sostituisce nei testi i nomi colonna con etichette leggibili ed editoriali, preservando gli acronimi."""
        import re
        targets = sorted([str(c) for c in columns], key=len, reverse=True)

        def _label(col: str) -> str:
            lbl = humanize_label(col, lang=lang)
            return " ".join(t if t.isupper() else t.lower() for t in lbl.split())

        def _apply(text: str) -> str:
            for col in targets:
                text = re.sub(rf"(?<![\w]){re.escape(col)}(?![\w])", _label(col), text)
            return text

        return _apply

    @staticmethod
    def attach_quasi_experimental(
        dossier: EconometricDossier,
        df: pd.DataFrame,
        did: Optional[Dict[str, str]] = None,
        rdd: Optional[Dict[str, Any]] = None,
        ols: Optional[Dict[str, Any]] = None,
        lang: str = "it",
    ) -> EconometricDossier:
        """
        Stima su richiesta DiD, RDD, OLS robusto e curva delle specificazioni con limiti di Oster (2019).
        Applica i gate epistemici degradando automaticamente il regime a descrittivo se un'assunzione cade.
        """
        from worker.sensitivity import compute_specification_curve

        if ols:
            predictors = list(ols["predictors"])
            model = compute_ols_robust(df, ols["dependent"], predictors, ols.get("cluster_col"))
            if model:
                dossier.ols_models.append(model)
                diag = model.diagnostics
                if diag is not None:
                    if diag.linearity_passed is not None:
                        dossier.identification_diagnostics.append(
                            IdentificationGateDiagnostic(
                                estimator="ols_diagnostics",
                                assumption_name="functional_form_linearity",
                                passed=diag.linearity_passed,
                                diagnostic_stat=diag.reset_p_value,
                                threshold=0.05,
                                action_taken=(
                                    "linear_specification_supported"
                                    if diag.linearity_passed
                                    else "nonlinearity_detected_review_functional_form"
                                ),
                                rationale=(
                                    f"Ramsey RESET F = {diag.reset_f_stat:.3f} (p = {diag.reset_p_value:.4e})."
                                    if diag.reset_f_stat is not None and diag.reset_p_value is not None
                                    else "Ramsey RESET non applicabile."
                                ),
                            )
                        )
                    if diag.homoskedasticity_passed is not None:
                        min_het_p = min(
                            p for p in (diag.bp_p_value, diag.white_p_value) if p is not None
                        )
                        dossier.identification_diagnostics.append(
                            IdentificationGateDiagnostic(
                                estimator="ols_diagnostics",
                                assumption_name="homoskedasticity",
                                passed=diag.homoskedasticity_passed,
                                diagnostic_stat=min_het_p,
                                threshold=0.05,
                                action_taken=(
                                    "homoskedasticity_not_rejected"
                                    if diag.homoskedasticity_passed
                                    else f"robust_se_applied_{model.se_type}"
                                ),
                                rationale=(
                                    f"Breusch-Pagan p = {diag.bp_p_value:.4e}, White ({diag.white_variant}) p = {diag.white_p_value:.4e}."
                                ),
                            )
                        )
                    if diag.normality_passed is not None:
                        dossier.identification_diagnostics.append(
                            IdentificationGateDiagnostic(
                                estimator="ols_diagnostics",
                                assumption_name="residual_normality",
                                passed=diag.normality_passed,
                                diagnostic_stat=diag.jb_p_value,
                                threshold=0.05,
                                action_taken=(
                                    "residual_normality_not_rejected"
                                    if diag.normality_passed
                                    else "huber_rlm_comparison_attached"
                                ),
                                rationale=(
                                    f"Jarque-Bera p = {diag.jb_p_value:.4e}"
                                    + (
                                        f", Shapiro-Wilk p = {diag.shapiro_p_value:.4e}."
                                        if diag.shapiro_p_value is not None
                                        else "."
                                    )
                                ),
                            )
                        )
                    dossier.identification_diagnostics.append(
                        IdentificationGateDiagnostic(
                            estimator="ols_diagnostics",
                            assumption_name="no_dominant_influential_outliers",
                            passed=diag.influential_passed,
                            diagnostic_stat=diag.max_cooks_d,
                            threshold=1.0,
                            action_taken=(
                                "influence_within_bounds"
                                if diag.influential_passed
                                else "huber_rlm_remedial_estimated"
                            ),
                            rationale=(
                                f"Cook's D max = {diag.max_cooks_d}, osservazioni oltre 4/n = {diag.influential_obs_count} ({diag.influential_obs_pct:.1f}%)."
                            ),
                        )
                    )
            if predictors:
                if len(predictors) >= 2:
                    vifs = {v.feature: v.vif for v in compute_vif_table(df, predictors)}
                    treat_vif = vifs.get(predictors[0], 1.0)
                    vif_ok = bool(treat_vif < 10.0)
                    dossier.identification_diagnostics.append(
                        IdentificationGateDiagnostic(
                            estimator="ols_hc3",
                            assumption_name="no_severe_collinearity",
                            passed=vif_ok,
                            diagnostic_stat=treat_vif,
                            threshold=10.0,
                            action_taken="collinearity_within_bounds" if vif_ok else "collinearity_warning_flagged",
                            rationale=(
                                f"VIF sul regressore primario pari a {treat_vif:.2f} (soglia critica 10.0)."
                            ),
                        )
                    )
                spec_curve = compute_specification_curve(
                    df,
                    dependent_var=ols["dependent"],
                    treatment_var=predictors[0],
                    candidate_controls=predictors[1:],
                    forbidden_controls=ols.get("forbidden_controls"),
                    cluster_col=ols.get("cluster_col"),
                )
                if spec_curve is not None:
                    dossier.sensitivity_analysis = spec_curve
                    delta_txt = f"{spec_curve.oster_delta:.2f}" if spec_curve.oster_delta is not None else "N/A"
                    if lang == "en":
                        dossier.ground_truth_facts.append(
                            f"Specification curve across {spec_curve.n_specifications} models: median estimate "
                            f"{spec_curve.median_estimate:.4f}, sign stability {spec_curve.share_same_sign_pct:.1f}%, "
                            f"Oster delta = {delta_txt} ({spec_curve.robustness_verdict})."
                        )
                    else:
                        dossier.ground_truth_facts.append(
                            f"Curva delle specificazioni su {spec_curve.n_specifications} modelli: stima mediana "
                            f"{spec_curve.median_estimate:.4f}, concordanza di segno al {spec_curve.share_same_sign_pct:.1f}%, "
                            f"delta di Oster = {delta_txt} ({spec_curve.robustness_verdict})."
                        )

        if did:
            dossier.cohort_did = compute_cohort_did(
                df, did["outcome"], did["unit"], did["time"], did["treatment"]
            )
            if dossier.cohort_did is not None:
                pt_ok = dossier.cohort_did.parallel_trends_plausible
                pt_p = dossier.cohort_did.pre_trend_p_value
                pt_p_str = f"{pt_p:.4f}" if pt_p is not None else "N/D"
                dossier.identification_diagnostics.append(
                    IdentificationGateDiagnostic(
                        estimator="callaway_santanna_did",
                        assumption_name="parallel_pre_trends",
                        passed=pt_ok,
                        diagnostic_stat=pt_p,
                        threshold=0.05,
                        action_taken=(
                            "regime_elevated_to_quasi_experimental"
                            if pt_ok
                            else "degraded_to_descriptive_associative"
                        ),
                        rationale=(
                            "Trend pre-trattamento compatibili con l'assunzione di parallelismo."
                            if pt_ok
                            else f"Divergenza pre-trend rilevata (p = {pt_p_str}); attribuzione causale bloccata."
                        ),
                    )
                )

        if rdd:
            dossier.local_rdd = compute_local_rdd(
                df, rdd["outcome"], rdd["running"], float(rdd["cutoff"]), rdd.get("bandwidth")
            )
            if dossier.local_rdd is not None:
                rdd_ok = not dossier.local_rdd.manipulation_warning
                ratio = dossier.local_rdd.density_ratio_around_cutoff
                dossier.identification_diagnostics.append(
                    IdentificationGateDiagnostic(
                        estimator="local_rdd",
                        assumption_name="cutoff_density_continuity",
                        passed=rdd_ok,
                        diagnostic_stat=ratio,
                        threshold=1.5,
                        action_taken=(
                            "regime_elevated_to_quasi_experimental"
                            if rdd_ok
                            else "degraded_to_descriptive_associative"
                        ),
                        rationale=(
                            f"Rapporto di densita al cutoff pari a {ratio:.3f}, assenza di smistamento anomalo."
                            if rdd_ok
                            else f"Squilibrio di densita al cutoff ({ratio:.3f}); sospetta manipolazione della soglia."
                        ),
                    )
                )

        valid_did = dossier.cohort_did is not None and dossier.cohort_did.parallel_trends_plausible
        valid_rdd = dossier.local_rdd is not None and not dossier.local_rdd.manipulation_warning
        failed_causal = (
            (dossier.cohort_did is not None and not dossier.cohort_did.parallel_trends_plausible)
            or (dossier.local_rdd is not None and dossier.local_rdd.manipulation_warning)
        )
        if (valid_did or valid_rdd) and not failed_causal:
            dossier.identification_regime = IdentificationRegime.QUASI_EXPERIMENTAL
        else:
            dossier.identification_regime = IdentificationRegime.DESCRIPTIVE_ASSOCIATIVE
        return dossier

    @staticmethod
    def attach_modular_analytics(
        dossier: EconometricDossier,
        df: pd.DataFrame,
        module: str = "all",
        rfm: Optional[Dict[str, str]] = None,
        ts: Optional[Dict[str, str]] = None,
        unitecon: Optional[Dict[str, str]] = None,
        ml_cluster: Optional[Dict[str, Any]] = None,
        ml_propensity: Optional[Dict[str, Any]] = None,
        ml_sup_cluster: Optional[Dict[str, Any]] = None,
        panel: Optional[Dict[str, Any]] = None,
        lang: str = "it",
    ) -> EconometricDossier:
        """Innesca i moduli deterministici specialistici (RFM, Time Series, Unit Economics, ML, Panel) arricchendo il dossier."""
        from worker.analytics_modules import attach_modular_analytics as _attach
        return _attach(
            dossier, df, module=module, rfm_cfg=rfm, ts_cfg=ts, unitecon_cfg=unitecon,
            ml_cluster_cfg=ml_cluster, ml_propensity_cfg=ml_propensity, ml_sup_cluster_cfg=ml_sup_cluster,
            panel_cfg=panel, lang=lang
        )

    @staticmethod
    def _infer_unit(col_name: str, role: EconomicRole) -> str:
        cl = col_name.lower()
        if any(k in cl for k in ["debt", "debito"]) and any(k in cl for k in ["gdp", "pil"]):
            return "% PIL"
        if role == EconomicRole.ECONOMIC_RATIO or any(k in cl for k in ["rate", "tasso", "pct", "share", "quota", "margin", "spread", "cpi", "growth"]):
            return "%"
        if any(k in cl for k in ["capacity", "capacita", "potenza"]):
            return "MW"
        if any(k in cl for k in ["hour", "ore"]):
            return "h"
        if role == EconomicRole.MONETARY_FLOW or any(k in cl for k in ["revenue", "sales", "cost", "price", "spend", "ricav", "fatturato", "eur"]):
            return "€"
        return ""

    @staticmethod
    def build_facts_manifest(
        project_id: str,
        target_variable: str,
        treatment_variable: str,
        models: Dict[str, ModelFactSpec],
        data_hygiene_summary: Optional[Dict[str, Any]] = None,
    ) -> FactsManifest:
        """
        Costruisce e valida il FactsManifest gerarchico per caso d'uso,
        ancorando i risultati econometrici per l'iniezione nel prompt dell'LLM.
        """
        return FactsManifest(
            project_id=project_id,
            target_variable=target_variable,
            treatment_variable=treatment_variable,
            data_hygiene_summary=data_hygiene_summary or {},
            models=models,
        )
