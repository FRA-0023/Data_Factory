"""
Ispezione igiene campionaria e diagnostica EDA 1 per Data Factory OS.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import re
import numpy as np
import pandas as pd

from worker.charts import to_euro_num
from worker.reader import load_dataset_memory_safe
from worker.profiling.units import (
    is_index_or_temporal_col,
    load_csv_memory_safe,
    TARGET_RISK_KEYWORDS,
    FINANCIAL_VALUE_KEYWORDS,
    OPERATIONAL_FRICTION_KEYWORDS,
    DEMOGRAPHIC_KEYWORDS
)


class HygieneProfilerMixin:
    @staticmethod
    def inspect_hygiene(source: Union[pd.DataFrame, Path, str], sample_rows: int = 1000) -> Dict[str, Any]:
        """
        EDA 1: Ispezione diagnostica dell'igiene dei dati pre-pulizia.
        Rileva anomalie di tipo, formattazione, valori sentinella e categorizza le feature.
        """
        if isinstance(source, (str, Path)):
            p = Path(source).resolve()
            if not p.exists():
                raise FileNotFoundError(f"File non trovato: {p}")
            try:
                df, is_sampled, total_rows = load_dataset_memory_safe(p, sample_rows=sample_rows)
            except Exception as e:
                return {
                    "success": False,
                    "error": str(e),
                    "is_pre_cleaned": False,
                    "eda1_summary": f"Errore nell'ispezione preliminare: {e}"
                }
        else:
            df = source.head(sample_rows)
            total_rows = len(source)

        total_cols = len(df.columns)
        column_issues = []
        type_anomalies = []
        sentinel_issues = []

        # Ispezione preventiva dei nomi colonna per intercettare spazi occulti e simboli speciali
        for col in df.columns:
            if re.search(r"^\s|\s$", str(col)):
                column_issues.append(f"Spazi bianchi in testa/coda: '{col}'")
            if re.search(r"[^\w\s-]", str(col)):
                column_issues.append(f"Caratteri speciali nel nome: '{col}'")

        # Rilevamento dei valori sentinella mascherati da stringhe per prevenire distorsioni sistematiche nei calcoli numerici
        sentinel_patterns = {"-999", "-999.0", "n/a", "na", "null", "none", "?", ""}
        for col in df.columns:
            series = df[col]
            if series.dtype == "object":
                str_vals = series.dropna().astype(str).str.strip().str.lower()
                matched_sentinels = set(str_vals).intersection(sentinel_patterns)
                if matched_sentinels:
                    sentinel_issues.append(f"Colonna '{col}' contiene valori sentinella: {matched_sentinels}")

                sample_str = str_vals.head(50)
                date_matches = sample_str.str.match(r"^\d{4}[-/]\d{2}[-/]\d{2}") | sample_str.str.match(r"^\d{2}[-/]\d{2}[-/]\d{4}")
                if date_matches.mean() > 0.8:
                    type_anomalies.append(f"Colonna '{col}' salvata come stringa ma sembra una DATA.")

                num_matches = sample_str.str.match(r"^[€$£]?\s*[-+]?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?\s*[%€$£]?$")
                if num_matches.mean() > 0.8 and not date_matches.any():
                    type_anomalies.append(f"Colonna '{col}' salvata come stringa ma contiene NUMERI formattati.")

        roles = HygieneProfilerMixin.classify_columns(df)
        is_pre_cleaned = (len(column_issues) == 0 and len(type_anomalies) == 0 and len(sentinel_issues) == 0)

        summary_lines = [
            "### PROFILO DIAGNOSTICO IGIENE DATI (EDA 1: Pre-Pulizia)",
            f"- **Dimensioni stimate**: {total_rows:,} righe x {total_cols} colonne.",
            f"- **Stato Igiene**: {'VERIFICATO PULITO (procedere subito a EDA 2)' if is_pre_cleaned else 'ATTENZIONE: Anomalie rilevate (eseguire pulizia mirata al Turno 1)'}."
        ]
        if column_issues:
            summary_lines.append(f"- **Nomi colonna anomali**: {', '.join(column_issues[:3])}")
        if type_anomalies:
            summary_lines.append(f"- **Tipi incongruenti**: {'; '.join(type_anomalies[:3])}")
        if sentinel_issues:
            summary_lines.append(f"- **Valori sentinella**: {'; '.join(sentinel_issues[:3])}")

        summary_lines.append(
            f"- **Classificazione Ruoli Feature**:\n"
            f"  * Target & Rischio: {roles.get('target_and_risk') or 'Nessuna rilevata'}\n"
            f"  * Valore & Finanziarie: {roles.get('financial_value') or 'Nessuna'}\n"
            f"  * Driver Operativi & Attrito: {roles.get('operational_friction') or 'Nessuna'}\n"
            f"  * Popolazione & Demografia: {roles.get('demographic_population') or 'Nessuna'} "
            f"(AVVISO: non sprecare conclusioni primarie o grafici su queste se prive di legame causale col target!)"
        )

        return {
            "success": True,
            "total_rows": total_rows,
            "total_cols": total_cols,
            "columns": list(df.columns),
            "is_pre_cleaned": is_pre_cleaned,
            "column_issues": column_issues,
            "type_anomalies": type_anomalies,
            "sentinel_issues": sentinel_issues,
            "feature_roles": roles,
            "eda1_summary": "\n".join(summary_lines)
        }

    @staticmethod
    def classify_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
        """Classifica ogni colonna del dataset in un ruolo funzionale per prevenire l'Analyst Trap."""
        roles = {
            "target_and_risk": [],
            "financial_value": [],
            "operational_friction": [],
            "demographic_population": [],
            "temporal_and_index": [],
            "other": []
        }

        def _matches(cl: str, keywords: set) -> bool:
            if cl.startswith("problem") or cl == "problem_type":
                return False
            for kw in keywords:
                if len(kw) <= 2:
                    if cl == kw or cl.startswith(f"{kw}_") or cl.endswith(f"_{kw}"):
                        return True
                elif kw == "risk":
                    if any(t in cl for t in ["tier", "grade", "level", "cat"]):
                        return False
                    if cl == "risk" or cl.startswith("risk_") or cl.endswith("_risk"):
                        return True
                elif kw in cl:
                    return True
            return False

        for col in df.columns:
            cl = col.lower().strip()
            if is_index_or_temporal_col(col):
                roles["temporal_and_index"].append(col)
            elif _matches(cl, TARGET_RISK_KEYWORDS) or cl == "y":
                roles["target_and_risk"].append(col)
            elif _matches(cl, FINANCIAL_VALUE_KEYWORDS):
                roles["financial_value"].append(col)
            elif _matches(cl, OPERATIONAL_FRICTION_KEYWORDS):
                roles["operational_friction"].append(col)
            elif _matches(cl, DEMOGRAPHIC_KEYWORDS):
                roles["demographic_population"].append(col)
            else:
                roles["other"].append(col)
        return roles

    @staticmethod
    def build_full_eda1_dossier(source: Union[pd.DataFrame, Path, str]) -> Dict[str, Any]:
        """
        ARCHITETTURA: Dossier Tecnico Completo di Esplorazione Pre-Pulizia (EDA 1).
        Esegue un'indagine statistico-econometrica esaustiva su TUTTE le colonne del dataset:
        1. Inventario e profilazione metadati (tipo, completezza, cardinalità, ruolo funzionale).
        2. Tavola descrittiva univariata per tutte le variabili numeriche (mean, std, quartili, mediane, IQR, skewness, outlier).
        3. Matrice e graduatoria di correlazione bivariata con il target di rischio/business.
        4. Tavola comparativa a due popolazioni (Classe 1 Churn vs Classe 0 Stabili) con delta percentuali e divergenze mediane.
        5. Frequenze e incidenza di rischio per le variabili categoriche.
        6. Sintesi diagnostica di igiene e prescrizioni di pre-cleaning per il Data Engineer.
        """
        if isinstance(source, (str, Path)):
            p = Path(source).resolve()
            if not p.exists():
                raise FileNotFoundError(f"File non trovato: {p}")
            df, is_sampled, total_rows_est = load_csv_memory_safe(p)
            file_name = p.name
        else:
            df = source.copy()
            file_name = "dataset.csv"

        total_rows, total_cols = df.shape
        roles = HygieneProfilerMixin.classify_columns(df)
        hygiene = HygieneProfilerMixin.inspect_hygiene(df)

        # 1. INVENTARIO COMPLETO DELLE COLONNE
        column_inventory = []
        for col in df.columns:
            series = df[col]
            null_cnt = int(series.isna().sum())
            null_pct = (null_cnt / total_rows * 100) if total_rows > 0 else 0.0
            n_unq = int(series.nunique())

            if col in roles["target_and_risk"]:
                role_label = "Target / Rischio"
            elif col in roles["financial_value"]:
                role_label = "Finanziario / Valore"
            elif col in roles["operational_friction"]:
                role_label = "Attrito Operativo"
            elif col in roles["demographic_population"]:
                role_label = "Demografico / Popolazione"
            elif col in roles["temporal_and_index"]:
                role_label = "Temporale / ID"
            else:
                role_label = "Attributo / Descrittivo"

            valid_vals = series.dropna().unique()
            if len(valid_vals) == 0:
                sample_str = "Tutti nulli"
            elif n_unq <= 3:
                sample_str = ", ".join(str(v) for v in valid_vals[:3])
            elif pd.api.types.is_numeric_dtype(series):
                min_v = series.min()
                max_v = series.max()
                sample_str = f"[{to_euro_num(min_v, 1)} .. {to_euro_num(max_v, 1)}]"
            else:
                sample_str = ", ".join(str(v)[:15] for v in valid_vals[:2]) + "..."

            column_inventory.append({
                "name": col,
                "dtype": str(series.dtype),
                "non_null": total_rows - null_cnt,
                "null_count": null_cnt,
                "null_pct": round(null_pct, 2),
                "null_pct_str": f"{to_euro_num(null_pct, 1)}%",
                "nunique": n_unq,
                "role": role_label,
                "sample_values": sample_str
            })

        # 2. STATISTICHE DESCRITTIVE UNIVARIATE (TUTTE LE COLONNE NUMERICHE)
        numeric_cols = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
        univariate_stats = []
        for col in numeric_cols:
            s = pd.to_numeric(df[col], errors='coerce').dropna()
            if s.empty:
                continue
            cnt = len(s)
            mean_v = float(s.mean())
            std_v = float(s.std()) if cnt > 1 else 0.0
            min_v = float(s.min())
            q25_v = float(s.quantile(0.25))
            med_v = float(s.median())
            q75_v = float(s.quantile(0.75))
            max_v = float(s.max())
            iqr_v = q75_v - q25_v
            skew_v = float(s.skew()) if cnt > 2 else 0.0

            lower_fence = q25_v - 1.5 * iqr_v
            upper_fence = q75_v + 1.5 * iqr_v
            outliers = s[(s < lower_fence) | (s > upper_fence)]
            outliers_cnt = len(outliers)
            outliers_pct = (outliers_cnt / cnt * 100) if cnt > 0 else 0.0

            univariate_stats.append({
                "column": col,
                "count": cnt,
                "mean": round(mean_v, 2),
                "std": round(std_v, 2),
                "min": round(min_v, 2),
                "q25": round(q25_v, 2),
                "median": round(med_v, 2),
                "q75": round(q75_v, 2),
                "max": round(max_v, 2),
                "iqr": round(iqr_v, 2),
                "skewness": round(skew_v, 2),
                "outliers_count": outliers_cnt,
                "outliers_pct": round(outliers_pct, 1)
            })

        # 3. ANALISI CORRELAZIONE CON TARGET DI RISCHIO
        target_candidates = roles.get("target_and_risk", [])
        target_col = next((c for c in target_candidates if "prob" in c.lower() or "score" in c.lower()), None)
        if not target_col and target_candidates:
            target_col = target_candidates[0]

        target_correlations = []
        if target_col and target_col in df.columns and pd.api.types.is_numeric_dtype(df[target_col]):
            from scipy import stats
            t_clean = pd.to_numeric(df[target_col], errors='coerce')
            for col in numeric_cols:
                if col == target_col or is_index_or_temporal_col(col):
                    continue
                c_clean = pd.to_numeric(df[col], errors='coerce')
                valid_mask = t_clean.notna() & c_clean.notna()
                if valid_mask.sum() >= 3:
                    try:
                        p_r, _ = stats.pearsonr(c_clean[valid_mask], t_clean[valid_mask])
                        s_rho, _ = stats.spearmanr(c_clean[valid_mask], t_clean[valid_mask])
                        if not (np.isfinite(p_r) and np.isfinite(s_rho)):
                            continue
                        target_correlations.append({
                            "feature": col,
                            "pearson_r": round(float(p_r), 3),
                            "spearman_rho": round(float(s_rho), 3),
                            "abs_pearson": abs(float(p_r)),
                            "relationship": "Forte positiva" if p_r >= 0.5 else ("Forte negativa" if p_r <= -0.5 else ("Moderata" if abs(p_r) >= 0.2 else "Trascurabile / Rumore"))
                        })
                    except Exception:
                        pass
            target_correlations.sort(key=lambda x: x["abs_pearson"], reverse=True)

        # 4. CONFRONTO A DUE POPOLAZIONI (TARGET = 0 vs TARGET = 1)
        binary_target = next((c for c in target_candidates if df[c].dropna().nunique() == 2), None)
        if not binary_target:
            # In assenza di un target esplicito nel perimetro economico, ricerchiamo una variabile dicotomica (stato, failure, flag) per condurre il confronto a due popolazioni
            bin_cols = [c for c in df.columns if df[c].dropna().nunique() == 2 and not is_index_or_temporal_col(c)]
            if bin_cols:
                priority_bin = next((c for c in bin_cols if any(k in c.lower() for k in ["status", "target", "flag", "state", "class", "label", "fail", "error", "event"])), bin_cols[0])
                binary_target = priority_bin
        two_population_comparison = []
        cnt_0, cnt_1 = 0, 0
        if binary_target and binary_target in df.columns:
            b_series = pd.to_numeric(df[binary_target], errors='coerce')
            if b_series.notna().any() and set(b_series.dropna().unique()).issubset({0, 1, 0.0, 1.0}):
                mask_0 = (b_series == 0)
                mask_1 = (b_series == 1)
            else:
                b_vals = sorted(df[binary_target].dropna().unique(), key=str)
                mask_0 = df[binary_target] == b_vals[0]
                mask_1 = df[binary_target] == b_vals[-1] if len(b_vals) > 1 else pd.Series(False, index=df.index)
            cnt_0 = int(mask_0.sum())
            cnt_1 = int(mask_1.sum())

            for col in numeric_cols:
                if col == binary_target or is_index_or_temporal_col(col):
                    continue
                s_num = pd.to_numeric(df[col], errors='coerce')
                s0 = s_num[mask_0].dropna()
                s1 = s_num[mask_1].dropna()
                if len(s0) > 0 and len(s1) > 0:
                    m0 = float(s0.mean())
                    m1 = float(s1.mean())
                    delta_m = ((m1 - m0) / abs(m0) * 100) if m0 != 0 else 0.0
                    med0 = float(s0.median())
                    med1 = float(s1.median())
                    delta_med = ((med1 - med0) / abs(med0) * 100) if med0 != 0 else 0.0

                    # Test non parametrico di Mann-Whitney U per accertare se la divergenza distributiva
                    # è statisticamente significativa (p < 0.05) o semplice rumore di campionamento casuale.
                    p_val = 1.0
                    try:
                        from scipy import stats
                        _, p_val = stats.mannwhitneyu(s0, s1, alternative='two-sided')
                    except Exception:
                        pass
                    sig_str = "p < 0.001 (***)" if p_val < 0.001 else (f"p = {p_val:.3f} (**)" if p_val < 0.01 else (f"p = {p_val:.3f} (*)" if p_val < 0.05 else f"p = {p_val:.2f} (ns)"))

                    two_population_comparison.append({
                        "feature": col,
                        "class_0_mean": round(m0, 2),
                        "class_1_mean": round(m1, 2),
                        "delta_mean_pct": round(delta_m, 1),
                        "class_0_median": round(med0, 2),
                        "class_1_median": round(med1, 2),
                        "delta_median_pct": round(delta_med, 1),
                        "p_value": round(float(p_val), 4),
                        "significance": sig_str,
                        "divergence_flag": "CRITICA" if abs(delta_m) >= 30 and p_val < 0.05 else ("SIGNIFICATIVA" if abs(delta_m) >= 15 and p_val < 0.05 else ("NON SIGNIFICATIVA" if p_val >= 0.05 else "STABILE"))
                    })
            two_population_comparison.sort(key=lambda x: abs(x["delta_mean_pct"]), reverse=True)

        # 5. DISTRIBUZIONI CATEGORICHE & CROSS-TAB
        cat_cols = [c for c in df.columns if c not in numeric_cols and not is_index_or_temporal_col(c)]
        discrete_num_cols = [c for c in numeric_cols if df[c].nunique() <= 8 and not is_index_or_temporal_col(c) and c != binary_target]
        all_eval_cats = cat_cols + discrete_num_cols

        categorical_insights = []
        for col in all_eval_cats[:6]:
            s_cat = df[col]
            vc = s_cat.value_counts().head(6)
            dist_list = []
            for val, cnt in vc.items():
                pct = (cnt / total_rows * 100)
                churn_rate_str = ""
                if binary_target:
                    sub_mask = (s_cat == val)
                    if sub_mask.sum() > 0:
                        c_rate = (pd.to_numeric(df.loc[sub_mask, binary_target], errors='coerce') == 1).mean() * 100
                        tag_name = "Rischio" if "churn" in binary_target.lower() else f"{binary_target}=1"
                        churn_rate_str = f" | {tag_name}: {to_euro_num(c_rate, 1)}%"
                dist_list.append(f"{val}: {to_euro_num(pct, 1)}%{churn_rate_str}")
            categorical_insights.append({
                "column": col,
                "top_categories": "; ".join(dist_list)
            })

        # 6. PRESCRIZIONI DI PRE-CLEANING & IGIENE
        prescriptions = []
        if hygiene.get("column_issues"):
            prescriptions.append("Normalizzare i nomi delle feature: rimuovere spazi bianchi ed eliminare caratteri speciali per garantire compatibilità con parser SQL/Python.")
        if hygiene.get("sentinel_issues"):
            prescriptions.append("Imputare o filtrare i valori sentinella rilevati (-999, NA) per prevenire distorsioni nei calcoli parametrici di media e correlazione.")
        if hygiene.get("type_anomalies"):
            prescriptions.append("Convertire i tipi di dati incongruenti identificati in formato numerico nativo o timestamp ISO-8601.")

        for col in df.columns:
            if df[col].nunique() <= 1:
                prescriptions.append(f"Colonna a varianza nulla '{col}': rimuovere dalla pipeline modellistica.")
            elif df[col].nunique() == total_rows and not is_index_or_temporal_col(col):
                prescriptions.append(f"Colonna ad altissima cardinalità '{col}': verificare se trattasi di chiave surrogata da escludere.")

        if not prescriptions:
            prescriptions.append("Il dataset presenta eccellente igiene formale: nessuna evidenza di valori sentinella o disallineamenti di tipo. Procedere direttamente all'ingegnerizzazione delle feature.")

        # 7. MULTICOLLINEARITÀ & RECIPE DI HANDOFF PER MACHINE LEARNING
        modeling_recipe = HygieneProfilerMixin.generate_modeling_recipe(df, roles=roles)
        multicollinearity = modeling_recipe["multicollinear_pairs"]

        return {
            "file_name": file_name,
            "total_rows": total_rows,
            "total_cols": total_cols,
            "column_inventory": column_inventory,
            "univariate_stats": univariate_stats,
            "target_col": target_col,
            "target_correlations": target_correlations,
            "binary_target": binary_target,
            "class_0_count": cnt_0,
            "class_1_count": cnt_1,
            "two_population_comparison": two_population_comparison,
            "categorical_insights": categorical_insights,
            "multicollinearity": multicollinearity,
            "modeling_recipe": modeling_recipe,
            "hygiene_summary": hygiene,
            "prescriptions": prescriptions
        }

    @staticmethod
    def detect_multicollinearity(
        df: pd.DataFrame,
        threshold: float = 0.85,
        exclude_cols: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        STATISTICA & PREVENZIONE OVERFITTING:
        Identifica coppie di predittori numerici con elevata collinearità (|r| >= threshold).
        Fondamentale per avvertire l'agente di Machine Learning sul rischio di instabilità nei pesi.
        """
        excluded = set(exclude_cols or [])
        numeric_cols = [
            c for c in df.columns
            if c not in excluded
            and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and not is_index_or_temporal_col(c)
        ]
        if len(numeric_cols) < 2:
            return []

        corr_matrix = df[numeric_cols].corr()
        pairs = []
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                col_a = numeric_cols[i]
                col_b = numeric_cols[j]
                r = float(corr_matrix.loc[col_a, col_b])
                if not np.isnan(r) and abs(r) >= threshold:
                    pairs.append({
                        "feature_a": col_a,
                        "feature_b": col_b,
                        "pearson_r": round(r, 3),
                        "abs_r": abs(r),
                        "status": "CRITICA (|r| >= 0.85)" if abs(r) >= 0.85 else "ELEVATA (|r| >= 0.70)"
                    })
        pairs.sort(key=lambda x: x["abs_r"], reverse=True)
        return pairs

    @staticmethod
    def generate_modeling_recipe(df: pd.DataFrame, roles: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
        """
        ARCHITETTURA: Genera il contratto di handoff machine-to-machine per l'agente ML.
        Seleziona target, isola feature consigliate ed esclude quelle a varianza nulla o collineari.
        """
        roles = roles or HygieneProfilerMixin.classify_columns(df)
        target_candidates = roles.get("target_and_risk", [])
        target_col = target_candidates[0] if target_candidates else None

        if target_col and target_col in df.columns:
            n_unq = df[target_col].dropna().nunique()
            if n_unq == 2:
                problem_type = "binary_classification"
            elif 3 <= n_unq <= 15:
                problem_type = "multiclass_classification"
            else:
                problem_type = "regression"
        else:
            problem_type = "clustering / unsupervised"

        multicollinear = HygieneProfilerMixin.detect_multicollinearity(
            df,
            threshold=0.85,
            exclude_cols=[target_col] if target_col else None,
        )
        exclude_cols = list(roles.get("temporal_and_index", []))
        for pair in multicollinear:
            if pair["feature_b"] not in exclude_cols:
                exclude_cols.append(pair["feature_b"])

        numeric_cols = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
        recommended = [c for c in numeric_cols if c != target_col and c not in exclude_cols]

        return {
            "target_column": target_col,
            "problem_type": problem_type,
            "recommended_features": recommended,
            "features_to_exclude": exclude_cols,
            "multicollinear_pairs": multicollinear
        }
