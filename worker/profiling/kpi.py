"""
Profilazione dominio e calcolo 5 KPI dinamici (EDA 2) per Data Factory OS.
"""

from typing import List, Dict, Any
import pandas as pd

from worker.charts import to_euro_num, format_metric_val
from worker.profiling.hygiene import HygieneProfilerMixin
from worker.profiling.units import infer_unit, is_index_or_temporal_col


class KPIProfilerMixin:
    @staticmethod
    def detect_dataset_profile(df: pd.DataFrame) -> Dict[str, Any]:
        """Identifica dinamicamente metriche primarie, dimensioni e dominio del dataset con igiene econometrica."""
        cols = set(df.columns)
        roles = HygieneProfilerMixin.classify_columns(df)
        profile: Dict[str, Any] = {}

        year_col = next((c for c in df.columns if c.lower() in ["year", "anno"]), None)
        if not year_col:
            year_col = next((c for c in df.columns if any(k in c.lower() for k in ["date", "data"])), None)

        entity_col = next((c for c in df.columns if c.lower() in ["country", "paese", "stato", "entity", "company"]), None)
        profile["year_col"] = year_col
        profile["entity_col"] = entity_col

        # Separazione preliminare tra grandezze continue reali, classi discrete e indicatori binari
        # per impedire aggregazioni non conformi, quali medie aritmetiche su codici categorici o somme di tassi percentuali.
        num_cols = []
        multiclass_cols = []
        binary_cols = []

        for c in df.columns:
            if is_index_or_temporal_col(c):
                continue
            valid_vals = df[c].dropna()
            if len(valid_vals) < 0.4 * len(df):
                continue
            n_unq = valid_vals.nunique()
            if pd.api.types.is_bool_dtype(valid_vals):
                binary_cols.append(c)
                continue
            converted = pd.to_numeric(valid_vals, errors='coerce')
            conv_valid = converted.dropna()
            is_num = len(conv_valid) > 0.8 * len(valid_vals)
            has_decimals = is_num and not conv_valid.empty and not (conv_valid % 1 == 0).all()
            is_small_range = is_num and not conv_valid.empty and (conv_valid.max() - conv_valid.min() <= 15)
            is_financial_or_metric = any(k in c.lower() for k in ["revenue", "sales", "cost", "price", "amount", "volume", "capacity", "debt", "gdp", "growth", "rate", "wage", "hour", "spend", "income"])

            if n_unq == 2 and not has_decimals:
                binary_cols.append(c)
            elif 3 <= n_unq <= 10 and (pd.api.types.is_string_dtype(valid_vals.dtype) or pd.api.types.is_object_dtype(valid_vals.dtype) or (is_small_range and not is_financial_or_metric)):
                multiclass_cols.append(c)
            elif is_num:
                num_cols.append(c)

        # 1. Rilevamento natura DATA QUALITY / AUDIT LOG / EXCLUSION LOG
        cols_lower = [c.lower() for c in df.columns]
        is_audit_log = (
            len(num_cols) == 0
            and (
                any(k in cols_lower for k in ["problem_type", "severity", "error_code", "issue_type", "failure", "scarto", "exclusion", "variable", "note"])
                or any(k in str(df.columns).lower() for k in ["problem", "missing", "incomplete", "exclude"])
            )
        )

        if is_audit_log:
            profile["domain"] = "audit"
            profile["nature"] = "data_quality_audit"
            profile["is_panel"] = False
            profile["metric_col"] = None
            profile["metric_label"] = "Frequenza occorrenze"
            profile["metric_unit"] = ""
            profile["default_title"] = "Audit di integrità del dato e tracciamento delle esclusioni di campionamento"

            candidate_cats = []
            for c in df.columns:
                if is_index_or_temporal_col(c) or c == entity_col:
                    continue
                n_unq = df[c].nunique()
                if 1 < n_unq < len(df) * 0.9:
                    max_freq = df[c].value_counts().max()
                    if max_freq > 2:
                        candidate_cats.append((c, max_freq))
            candidate_cats.sort(key=lambda x: x[1], reverse=True)
            profile["group_col"] = candidate_cats[0][0] if candidate_cats else (entity_col or (df.columns[0] if len(df.columns) > 0 else None))
            return profile

        # 2. Domini speciali preconfigurati (Sales, Energy)
        if "revenue" in cols and "customer_segment" in cols:
            profile["domain"] = "sales"
            profile["nature"] = "continuous"
            profile["metric_col"] = "revenue"
            profile["metric_label"] = "Ricavo per transazione"
            profile["metric_unit"] = "€"
            profile["group_col"] = "customer_segment"
            profile["default_title"] = "L'inganno delle medie: concentrazione Enterprise e fragilità della politica prezzi"
            profile["is_panel"] = False
            return profile

        energy_metrics = [c for c in num_cols if any(k in c.lower() for k in ["capacity", "capacita", "energy", "energia", "generation", "potenza", "produzione", "mwh", "kwh"])]
        if "capacity" in cols or energy_metrics:
            chosen_e_metric = "capacity" if "capacity" in cols else energy_metrics[0]
            profile["domain"] = "energy"
            profile["nature"] = "continuous"
            profile["metric_col"] = chosen_e_metric
            profile["metric_label"] = chosen_e_metric.replace("_", " ").capitalize()
            profile["metric_unit"] = infer_unit(chosen_e_metric) or ("MW" if "capacity" in chosen_e_metric.lower() else "MWh")
            candidate_energy_groups = [c for c in df.columns if c != chosen_e_metric and 1 < df[c].nunique() <= 25 and not is_index_or_temporal_col(c)]
            strategic_energy_groups = [c for c in candidate_energy_groups if any(k in c.lower() for k in ["country", "paese", "technology", "tecnologia", "source", "tipo", "plant", "parco", "operator", "operatore"])]
            profile["group_col"] = strategic_energy_groups[0] if strategic_energy_groups else (candidate_energy_groups[0] if candidate_energy_groups else ("country" if "country" in cols else "energy_source"))
            profile["default_title"] = "La geografia dell'energia: asimmetrie di capacità e dinamiche distributive"
            profile["is_panel"] = False
            return profile

        # 3. Dominio PREDICTIVE RISK / SCORING CHURN
        prob_cols = [
            c for c in num_cols
            if any(k in c.lower() for k in ["predicted_prob", "churn_prob", "probability", "risk_prob", "risk_score"])
            and pd.to_numeric(df[c], errors='coerce').dropna().between(0, 1).mean() > 0.6
        ]
        class_cols = [
            c for c in binary_cols
            if any(k in c.lower() for k in ["predicted_class", "churn_class", "is_churn", "churn_pred", "target", "risk_class"])
        ]

        is_predictive_risk = (
            (len(prob_cols) > 0 or len(class_cols) > 0)
            and any(k in " ".join(cols_lower) for k in ["spend", "revenue", "ticket", "churn", "friction", "campaign"])
        )

        if is_predictive_risk:
            profile["domain"] = "predictive_risk"
            profile["nature"] = "predictive_risk"
            profile["is_panel"] = False

            target_risk_cols = roles.get("target_and_risk", [])
            financial_cols = roles.get("financial_value", [])
            friction_cols = roles.get("operational_friction", [])

            risk_metric = prob_cols[0] if prob_cols else (target_risk_cols[0] if target_risk_cols else None)
            risk_class = class_cols[0] if class_cols else next((c for c in target_risk_cols if any(k in c.lower() for k in ["class", "churn", "target"])), None)
            profile["risk_metric"] = risk_metric
            profile["risk_class"] = risk_class

            value_metric = next((c for c in financial_cols if any(k in c.lower() for k in ["spend", "revenue", "fatturato", "amount"])), (financial_cols[0] if financial_cols else None))
            profile["metric_col"] = value_metric or risk_metric
            profile["metric_label"] = profile["metric_col"].replace("_", " ").capitalize() if profile["metric_col"] else "Metrica"
            profile["metric_unit"] = infer_unit(profile["metric_col"]) or "€"

            friction_metric = next((c for c in friction_cols if any(k in c.lower() for k in ["ticket", "support", "complaint"])), (friction_cols[0] if friction_cols else None))
            profile["friction_metric"] = friction_metric

            candidate_groups = [c for c in df.columns if c not in [risk_metric, risk_class, value_metric] and 1 < df[c].nunique() <= 15]
            strategic_groups = [c for c in candidate_groups if any(k in c.lower() for k in ["campaign", "segment", "tier", "channel", "category", "region"])]
            profile["group_col"] = strategic_groups[0] if strategic_groups else (candidate_groups[0] if candidate_groups else (risk_class or "cluster"))
            profile["default_title"] = "Esposizione economica al churn: concentrazione del valore a rischio e leve di retention"
            return profile

        # 4. Selezione Natura Continua vs Multiclasse vs Binaria vs Metadati
        if len(num_cols) > 0:
            profile["is_panel"] = bool(year_col and entity_col)
            profile["domain"] = "macro" if profile["is_panel"] else "generic"
            profile["nature"] = "continuous"

            metric_priority = [
                "public_debt_gdp_canonical", "gdp_growth", "productivity_gdp_per_hour",
                "inflation_cpi", "revenue", "capacity", "monthly_spend", "spend", "income"
            ]
            non_demographic_num_cols = [c for c in num_cols if c.lower() not in ["age", "eta", "zip", "gender", "id"]]
            target_candidates = non_demographic_num_cols if non_demographic_num_cols else num_cols

            chosen_metric = next((mp for mp in metric_priority if mp in target_candidates), target_candidates[0])
            profile["metric_col"] = chosen_metric
            profile["metric_label"] = profile["metric_col"].replace("_", " ").capitalize()
            profile["metric_unit"] = infer_unit(profile["metric_col"])
            cat_cols = [c for c in df.columns if c not in num_cols and not is_index_or_temporal_col(c)]
            profile["group_col"] = entity_col if entity_col else (cat_cols[0] if cat_cols else (df.columns[0] if len(df.columns) > 0 else None))
            profile["default_title"] = "Diagnosi quantitativa di portafoglio ed evidenze di dispersione"

        elif len(multiclass_cols) > 0:
            profile["is_panel"] = False
            profile["domain"] = "multiclass"
            profile["nature"] = "multiclass"
            profile["metric_col"] = multiclass_cols[0]
            profile["group_col"] = multiclass_cols[0]
            profile["metric_label"] = "Distribuzione classi"
            profile["metric_unit"] = ""
            profile["default_title"] = f"Distribuzione delle classi e concentrazione empirica di {profile['metric_col'].replace('_', ' ')}"

        elif len(binary_cols) > 0:
            profile["is_panel"] = False
            profile["domain"] = "binary"
            profile["nature"] = "binary"
            profile["metric_col"] = binary_cols[0]
            profile["group_col"] = binary_cols[0]
            profile["metric_label"] = "Indicatore binario"
            profile["metric_unit"] = ""
            profile["default_title"] = f"Sbilanciamento delle classi e analisi empirica di {profile['metric_col'].replace('_', ' ')}"

        else:
            profile["is_panel"] = False
            profile["domain"] = "generic"
            profile["nature"] = "categorical_metadata"
            profile["metric_col"] = None
            profile["metric_label"] = "Frequenza"
            profile["metric_unit"] = ""
            cat_cols = [c for c in df.columns if not is_index_or_temporal_col(c)]
            profile["group_col"] = entity_col if entity_col else (cat_cols[0] if cat_cols else (df.columns[0] if len(df.columns) > 0 else None))
            profile["default_title"] = "Diagnosi strutturale dei metadati di campionamento"

        return profile

    @staticmethod
    def build_dynamic_kpis(df: pd.DataFrame, profile: Dict[str, Any]) -> List[Dict[str, str]]:
        """Costruisce i 5 KPI calibrati con igiene econometrica rigorosa per il dominio rilevato."""
        nature = profile.get("nature", "continuous")
        domain = profile.get("domain", "generic")
        m_col = profile.get("metric_col")
        unit = profile.get("metric_unit", "")
        is_panel = profile.get("is_panel", False)
        year_col = profile.get("year_col")
        entity_col = profile.get("entity_col") or profile.get("group_col")

        # 1. PREDICTIVE RISK / CHURN SCORING
        if domain == "predictive_risk":
            total_accounts = len(df)
            risk_class_col = profile.get("risk_class") or "predicted_class"
            risk_metric_col = profile.get("risk_metric") or "predicted_probability"
            spend_col = profile.get("metric_col") or "monthly_spend"
            friction_col = profile.get("friction_metric") or "support_tickets"

            if risk_class_col and risk_class_col in df.columns:
                at_risk_mask = (df[risk_class_col] == 1)
            elif risk_metric_col and risk_metric_col in df.columns:
                at_risk_mask = (pd.to_numeric(df[risk_metric_col], errors='coerce') >= 0.5)
            else:
                at_risk_mask = pd.Series(False, index=df.index)

            at_risk_count = int(at_risk_mask.sum())
            risk_rate = (at_risk_count / total_accounts * 100) if total_accounts > 0 else 0.0

            if spend_col and spend_col in df.columns:
                spend_series = pd.to_numeric(df[spend_col], errors='coerce').fillna(0)
                exposed_spend = float(spend_series[at_risk_mask].sum())
                avg_spend_risk = float(spend_series[at_risk_mask].mean()) if at_risk_count > 0 else 0.0
                avg_spend_safe = float(spend_series[~at_risk_mask].mean()) if (~at_risk_mask).sum() > 0 else 0.0
            else:
                exposed_spend = 0.0
                avg_spend_risk = 0.0
                avg_spend_safe = 0.0

            if friction_col and friction_col in df.columns:
                fric_series = pd.to_numeric(df[friction_col], errors='coerce')
                fric_at_risk = fric_series.loc[at_risk_mask].dropna()
                fric_risk = float(fric_at_risk.mean()) if not fric_at_risk.empty else 0.0
                friction_str = f"{to_euro_num(fric_risk, 1)} medi (attrito)"
            else:
                fric_risk = 0.0
                friction_str = "N/A"

            return [
                {
                    "label": "Account monitorati",
                    "val": f"{total_accounts:,}",
                    "main": f"{total_accounts:,}",
                    "sub": "clienti censiti"
                },
                {
                    "label": "Tasso di churn stimato",
                    "val": f"{to_euro_num(risk_rate, 1)}% ({at_risk_count:,} clienti)",
                    "main": f"{to_euro_num(risk_rate, 1)}%",
                    "sub": f"{at_risk_count:,} clienti esposti"
                },
                {
                    "label": "Spesa mensile a rischio",
                    "val": format_metric_val(exposed_spend, "€") + "/mese",
                    "main": format_metric_val(exposed_spend, "€"),
                    "sub": "al mese a rischio"
                },
                {
                    "label": "Spesa media account a rischio",
                    "val": f"{format_metric_val(avg_spend_risk, '€')} (vs {format_metric_val(avg_spend_safe, '€')})",
                    "main": format_metric_val(avg_spend_risk, "€"),
                    "sub": f"vs {format_metric_val(avg_spend_safe, '€')} stabili"
                },
                {
                    "label": f"Driver {friction_col.replace('_', ' ').lower()}" if friction_col else "Driver attrito",
                    "val": friction_str,
                    "main": f"{to_euro_num(fric_risk, 1)}" if friction_col and friction_col in df.columns else "N/A",
                    "sub": "ticket medi a rischio" if friction_col else "attrito"
                }
            ]

        # 2. DATA QUALITY & AUDIT LOGS
        if nature == "data_quality_audit":
            total_cases = len(df)
            entity_label = entity_col.replace('_', ' ').lower() if entity_col else "entità"
            unique_entities = f"{df[entity_col].nunique():,} {entity_label}" if entity_col and entity_col in df.columns else "N/A"

            if total_cases == 0:
                integrita_val = "0,0% completezza"
            elif "value" in df.columns:
                target_valid = df["value"].notna().sum()
                target_pct = (target_valid / total_cases) * 100
                integrita_val = f"{to_euro_num(target_pct, 1)}% ({total_cases - target_valid:,} missing)"
            else:
                missing_pct = df.isnull().mean().mean() * 100
                integrita_val = f"{to_euro_num(100 - missing_pct, 1)}% completezza"

            diag_col = profile.get("group_col")
            if diag_col and diag_col in df.columns and total_cases > 0:
                top_diag = df[diag_col].value_counts()
                if not top_diag.empty:
                    top_diag_name = str(top_diag.index[0])
                    top_diag_share = (top_diag.iloc[0] / total_cases) * 100
                    short_name = (top_diag_name[:28] + "...") if len(top_diag_name) > 28 else top_diag_name
                    causa_val = f"{short_name} ({to_euro_num(top_diag_share, 1)}%)"
                else:
                    causa_val = "Dispersione uniforme"
            else:
                causa_val = "Dispersione uniforme"

            temporal_split = "N/A"
            shock_candidates = [c for c in df.columns if any(k in c.lower() for k in ["shock", "baseline", "year", "anno"])]
            if shock_candidates and total_cases > 0:
                sc = shock_candidates[0]
                sc_counts = df[sc].value_counts()
                if len(sc_counts) == 2:
                    temporal_split = f"{sc_counts.index[0]} ({to_euro_num(sc_counts.iloc[0]/total_cases*100, 1)}%) vs {sc_counts.index[1]} ({to_euro_num(sc_counts.iloc[1]/total_cases*100, 1)}%)"
                elif len(sc_counts) > 2:
                    temporal_split = f"{len(sc_counts)} shock ({sc_counts.index.min()}–{sc_counts.index.max()})"

            return [
                {"label": "Casi censiti", "val": f"{total_cases:,} anomalie"},
                {"label": "Entità impattate", "val": unique_entities},
                {"label": "Integrità target", "val": integrita_val},
                {"label": "Anomalia primaria", "val": causa_val},
                {"label": "Ripartizione temporale", "val": temporal_split}
            ]

        # 3. VARIABILE A CLASSI MULTIPLE
        target_mc_col = None
        if nature == "multiclass":
            target_mc_col = m_col or profile.get("group_col")
        elif nature != "continuous" and m_col and m_col in df.columns:
            valid_m_raw = df[m_col].dropna()
            n_unq = valid_m_raw.nunique()
            converted = pd.to_numeric(valid_m_raw, errors='coerce')
            has_decimals = converted.notna().all() and not (converted % 1 == 0).all()
            if 3 <= n_unq <= 10 and (not has_decimals or valid_m_raw.dtype == 'object'):
                target_mc_col = m_col

        if target_mc_col:
            col_to_use = target_mc_col
            if col_to_use and col_to_use in df.columns:
                mc_series = df[col_to_use].dropna()
                vc = mc_series.value_counts(normalize=True)
                k_classes = len(vc)
                top_class = str(vc.index[0])
                top_pct = vc.iloc[0] * 100
                rare_class = str(vc.index[-1])
                rare_pct = vc.iloc[-1] * 100

                hhi = float((vc ** 2).sum())
                hhi_norm = (hhi - (1.0 / k_classes)) / (1.0 - (1.0 / k_classes)) if k_classes > 1 else 1.0
                if hhi_norm >= 0.30:
                    disp_desc = "Forte polarizzazione"
                elif hhi_norm >= 0.10:
                    disp_desc = "Moderata concentrazione"
                else:
                    disp_desc = "Distribuzione bilanciata"

                return [
                    {"label": "Campioni totali", "val": f"{len(df):,} record"},
                    {"label": "Classi censite", "val": f"{k_classes} categorie"},
                    {"label": "Classe modale", "val": f"{top_class[:20]} ({to_euro_num(top_pct, 1)}%)"},
                    {"label": "Classe minoritaria", "val": f"{rare_class[:20]} ({to_euro_num(rare_pct, 1)}%)"},
                    {"label": "Indice concentrazione (HHI)", "val": f"{to_euro_num(hhi_norm, 2)} ({disp_desc})"}
                ]

        # 4. VARIABILE BINARIA
        target_bin_col = None
        if nature == "binary":
            target_bin_col = m_col or profile.get("group_col")
        elif nature != "continuous" and m_col and m_col in df.columns and df[m_col].dropna().nunique() == 2:
            target_bin_col = m_col

        if target_bin_col:
            col_to_use = target_bin_col
            if col_to_use and col_to_use in df.columns:
                vc = df[col_to_use].dropna().value_counts(normalize=True) * 100
                val_top = str(vc.index[0])
                val_top_pct = vc.iloc[0]
                val_sec = str(vc.index[1]) if len(vc) > 1 else ""
                val_sec_pct = vc.iloc[1] if len(vc) > 1 else 0
                ratio_imb = val_top_pct / max(val_sec_pct, 0.01)
                return [
                    {"label": "Campioni totali", "val": f"{len(df):,}"},
                    {"label": f"Classe dominante ({val_top})", "val": f"{to_euro_num(val_top_pct, 1)}%"},
                    {"label": f"Classe minoritaria ({val_sec})", "val": f"{to_euro_num(val_sec_pct, 1)}%"},
                    {"label": "Sbilanciamento classi", "val": f"{to_euro_num(ratio_imb, 1)}x"},
                    {"label": "Tipologia variabile", "val": "Binaria (2 classi)"}
                ]

        # 5. METRICA CONTINUA VALIDA
        if m_col and m_col in df.columns:
            valid_m = pd.to_numeric(df[m_col], errors='coerce').dropna()
            if not valid_m.empty and valid_m.nunique() > 2:
                med_val = float(valid_m.median())
                mean_val = float(valid_m.mean())
                ratio = (mean_val / med_val) if med_val > 0 else 1.0

                if domain == "sales":
                    total_val = float(valid_m.sum())
                    churn_val = f"{to_euro_num(float(df['churn_risk'].mean() * 100), 1)}%" if "churn_risk" in df.columns else "N/A"
                    return [
                        {"label": "Transazioni", "val": f"{len(df):,}"},
                        {"label": "Fatturato totale", "val": format_metric_val(total_val, unit)},
                        {"label": "Ricavo mediano", "val": format_metric_val(med_val, unit)},
                        {"label": "Ricavo medio", "val": format_metric_val(mean_val, unit)},
                        {"label": "Tasso di churn", "val": churn_val}
                    ]
                elif domain == "energy":
                    total_val = float(valid_m.sum())
                    m_title = m_col.replace('_', ' ').capitalize()
                    return [
                        {"label": "Impianti / Asset censiti", "val": f"{len(df):,}", "main": f"{len(df):,}", "sub": "unità monitorate"},
                        {"label": f"{m_title} totale", "val": format_metric_val(total_val, unit), "main": format_metric_val(total_val, unit), "sub": "volume aggregato"},
                        {"label": f"{m_title} mediana", "val": format_metric_val(med_val, unit), "main": format_metric_val(med_val, unit), "sub": "valore tipico P50"},
                        {"label": f"{m_title} media", "val": format_metric_val(mean_val, unit), "main": format_metric_val(mean_val, unit), "sub": "media aritmetica"},
                        {"label": "Asimmetria media/mediana", "val": f"{to_euro_num(ratio, 1)}x", "main": f"{to_euro_num(ratio, 1)}x", "sub": "dispersione di scala"}
                    ]

                is_rate = any(k in m_col.lower() for k in ["rate", "pct", "ratio", "score", "share", "gdp", "cpi", "growth", "tasso", "quota", "debt"]) or unit in ["%", "% PIL", "pt"]

                if is_panel and year_col and year_col in df.columns:
                    valid_years = pd.to_numeric(df[year_col], errors='coerce').dropna()
                    if valid_years.empty:
                        valid_years = pd.to_datetime(df[year_col], errors='coerce').dt.year.dropna()

                    if not valid_years.empty:
                        year_min = int(valid_years.min())
                        year_max = int(valid_years.max())
                        horizon_val = f"{year_min}–{year_max}"
                    else:
                        horizon_val = "N/A"

                    entity_cnt = df[entity_col].nunique() if entity_col and entity_col in df.columns else len(df)
                    q25 = float(valid_m.quantile(0.25))
                    q75 = float(valid_m.quantile(0.75))
                    iqr = q75 - q25
                    ent_label = entity_col.replace('_', ' ').lower() if entity_col else "entità"
                    m_label = m_col.replace('_', ' ').capitalize()

                    return [
                        {"label": "Orizzonte storico", "val": horizon_val},
                        {"label": "Entità censite", "val": f"{entity_cnt:,} {ent_label}"},
                        {"label": f"{m_label} mediana", "val": format_metric_val(med_val, unit)},
                        {"label": "Media storica", "val": format_metric_val(mean_val, unit)},
                        {"label": "Dispersione (IQR)", "val": format_metric_val(iqr, unit)}
                    ]
                elif is_rate:
                    q25 = float(valid_m.quantile(0.25))
                    q75 = float(valid_m.quantile(0.75))
                    return [
                        {"label": "Campioni totali", "val": f"{len(df):,}"},
                        {"label": "Valore mediano", "val": format_metric_val(med_val, unit)},
                        {"label": "Valore medio", "val": format_metric_val(mean_val, unit)},
                        {"label": "Dispersione (IQR)", "val": format_metric_val(q75 - q25, unit)},
                        {"label": "Divergenza scala", "val": f"{to_euro_num(ratio, 1)}x"}
                    ]
                else:
                    total_val = float(valid_m.sum())
                    return [
                        {"label": "Campioni totali", "val": f"{len(df):,}"},
                        {"label": "Somma aggregata", "val": format_metric_val(total_val, unit)},
                        {"label": "Valore mediano", "val": format_metric_val(med_val, unit)},
                        {"label": "Valore medio", "val": format_metric_val(mean_val, unit)},
                        {"label": "Divergenza scala", "val": f"{to_euro_num(ratio, 1)}x"}
                    ]

        cat_col = profile.get("group_col")
        unique_cnt = f"{df[cat_col].nunique():,}" if cat_col and cat_col in df.columns else str(len(df))
        completeness = f"{(1 - df.isnull().mean().mean()):.1%}" if not df.empty else "100%"

        return [
            {"label": "Record censiti", "val": f"{len(df):,}"},
            {"label": "Dimensioni / Colonne", "val": str(len(df.columns))},
            {"label": "Entità primarie", "val": unique_cnt},
            {"label": "Completezza dati", "val": completeness},
            {"label": "Tipologia dataset", "val": "Metadati / Mapping"}
        ]
