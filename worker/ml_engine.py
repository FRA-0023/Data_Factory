"""
Motore Deterministico di Machine Learning e Segmentazione per Data Factory OS.
Supporta:
1. Clustering Non Supervisionato Continuo (K-Means con selezione ottima k via Silhouette Score).
2. Classificazione Predittiva di Propensione e Churn (HistGradientBoosting / Logistic Regression).
3. Clustering Supervisionato Guidato da Target (Alberi di Partizionamento Convesso dello Spazio Feature).
Tutti i calcoli avvengono in-memory con scikit-learn/numpy/pandas con random_state fisso per piena riproducibilità.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    roc_auc_score,
    silhouette_score,
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from worker.contracts import (
    ClusterFeatureProfile,
    ClusterSegmentMetric,
    SupervisedClassificationResult,
    SupervisedClusterPartition,
    SupervisedClusteringResult,
    UnsupervisedClusteringResult,
    humanize_label,
)


def _detect_candidate_features(
    df: pd.DataFrame,
    excluded_cols: Optional[List[str]] = None,
    min_unique: int = 3,
) -> List[str]:
    """Identifica le colonne numeriche a varianza positiva idonee alla modellazione."""
    excluded = set(excluded_cols or [])
    candidates: List[str] = []
    for col in df.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            clean = df[col].replace([np.inf, -np.inf], np.nan).dropna()
            if len(clean.unique()) >= min_unique and clean.std() > 1e-9:
                candidates.append(col)
    return candidates


def compute_unsupervised_clustering(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    k_range: Tuple[int, int] = (2, 6),
    algorithm: str = "kmeans",
    random_state: int = 42,
    lang: str = "it",
) -> UnsupervisedClusteringResult:
    """
    Esegue il clustering continuo selezionando deterministicamente il valore ottimo di k.
    Massimizza il Silhouette Score su intervallo ammissibile ed estrae i profili caratterizzanti.
    """
    if feature_cols:
        features = [
            c for c in feature_cols
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
    else:
        features = _detect_candidate_features(df)
    if len(features) < 2:
        raise ValueError("Sono necessarie almeno due feature numeriche per il clustering continuo.")

    sub = df[features].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n_samples = len(sub)
    if n_samples < 15:
        raise ValueError(f"Campione insufficiente ({n_samples} osservazioni) per il clustering.")

    # Standardizzazione tramite mediana e scarto interquartile (RobustScaler) per proteggere le distanze euclidee del K-Means da outlier e code asimmetriche tipiche di flussi monetari.
    scaler = RobustScaler()
    x_scaled = scaler.fit_transform(sub[features].values)

    min_k, max_k = k_range
    max_k = min(max_k, max(2, n_samples // 8))
    min_k = min(min_k, max_k)

    best_k = min_k
    best_score = -1.0
    best_labels = np.zeros(n_samples, dtype=int)
    sil_sample_size = 10_000 if n_samples > 10_000 else None

    for k in range(min_k, max_k + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(x_scaled)
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(x_scaled, labels, sample_size=sil_sample_size, random_state=random_state))
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = labels

    sub["_cluster"] = best_labels
    overall_means = sub[features].mean().to_dict()

    clusters_list: List[ClusterSegmentMetric] = []
    cluster_summaries: List[str] = []
    active_cluster_ids = sorted(int(c) for c in np.unique(best_labels))
    best_k = len(active_cluster_ids)

    for c_id in active_cluster_ids:
        c_mask = sub["_cluster"] == c_id
        c_size = int(c_mask.sum())
        c_share = (c_size / n_samples) * 100.0

        c_means = sub.loc[c_mask, features].mean().to_dict()
        profiles: List[ClusterFeatureProfile] = []
        salient_notes: List[str] = []

        for f in features:
            mu_c = float(c_means.get(f, 0.0))
            mu_all = float(overall_means.get(f, 0.0))
            if abs(mu_all) > 1e-9:
                rel_diff = ((mu_c - mu_all) / abs(mu_all)) * 100.0
            else:
                rel_diff = 0.0

            profiles.append(
                ClusterFeatureProfile(
                    feature_name=humanize_label(f),
                    cluster_mean=round(mu_c, 3),
                    overall_mean=round(mu_all, 3),
                    relative_difference_pct=round(rel_diff, 2),
                )
            )

            if abs(rel_diff) >= 20.0:
                direction = "sopra" if rel_diff > 0 else "sotto"
                salient_notes.append(f"{humanize_label(f)} ({abs(rel_diff):.1f}% {direction} media)")

        distinctive = ", ".join(salient_notes[:2]) if salient_notes else "profilo allineato ai valori medi"
        c_label = f"Cluster {c_id + 1}: {distinctive}"

        clusters_list.append(
            ClusterSegmentMetric(
                cluster_id=c_id + 1,
                cluster_label=c_label,
                sample_count=c_size,
                share_pct=round(c_share, 2),
                profiles=profiles,
                distinctive_summary=distinctive,
            )
        )
        cluster_summaries.append(f"Cluster {c_id + 1} ({c_share:.1f}%): {distinctive}")

    is_it = (lang == "it")
    if is_it:
        summary_text = (
            f"Segmentazione non supervisionata K-Means su {len(features)} feature: "
            f"individuati {best_k} cluster ottimali con Silhouette Score pari a {best_score:.3f}. "
            f"{'; '.join(cluster_summaries)}."
        )
    else:
        summary_text = (
            f"Unsupervised K-Means clustering on {len(features)} features: "
            f"identified {best_k} optimal clusters with Silhouette Score of {best_score:.3f}. "
            f"{'; '.join(cluster_summaries)}."
        )

    return UnsupervisedClusteringResult(
        algorithm=algorithm,
        features_used=[humanize_label(f) for f in features],
        total_samples=n_samples,
        optimal_k=best_k,
        silhouette_score=round(best_score, 3),
        clusters=clusters_list,
        summary_text=summary_text,
    )


def compute_supervised_classification(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Optional[List[str]] = None,
    random_state: int = 42,
    lang: str = "it",
) -> SupervisedClassificationResult:
    """
    Allena un modello predittivo supervisionato su target binario (propensione o abbandono).
    Calcola ROC-AUC e Brier Score con convalida Out-Of-Fold e stima l'importanza delle feature.
    """
    if target_col not in df.columns:
        raise ValueError(f"Colonna target {target_col} assente nel dataset.")

    if feature_cols:
        features = [
            c for c in feature_cols
            if c in df.columns and c != target_col and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
    else:
        features = _detect_candidate_features(df, excluded_cols=[target_col])
    if not features:
        raise ValueError("Nessuna variabile esplicativa idonea individuata per la classificazione.")

    sub = df[[target_col] + features].copy()
    sub[features] = sub[features].replace([np.inf, -np.inf], np.nan)
    sub = sub.dropna().copy()
    n_samples = len(sub)
    if n_samples < 30:
        raise ValueError(f"Campione troppo ridotto ({n_samples} osservazioni) per la classificazione probabilistica.")

    unique_vals = sorted(sub[target_col].unique(), key=str)
    if len(unique_vals) != 2:
        raise ValueError(f"Il target {target_col} deve presentare esattamente due classi (rilevate: {len(unique_vals)}).")

    pos_val = 1 if (1 in unique_vals and 0 in unique_vals) else unique_vals[-1]

    y = (sub[target_col] == pos_val).astype(int).values
    x = sub[features].values

    pos_rate = float(np.mean(y) * 100.0)

    # Campioni consistenti (N >= 80) supportano HistGradientBoosting per catturare non linearita; campioni ridotti ripiegano su LogisticRegression per preservare gradi di liberta ed evitare overfitting.
    if n_samples >= 80:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(random_state=random_state, max_iter=100)
        model_name = "HistGradientBoosting"
    else:
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(random_state=random_state, max_iter=1000)
        model_name = "LogisticRegression"

    minority_count = min(int(np.sum(y)), int(np.sum(1 - y)))
    cv_folds = min(5, minority_count)
    if cv_folds >= 2:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        oof_probs = cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1]
    else:
        clf.fit(x, y)
        oof_probs = clf.predict_proba(x)[:, 1]

    auc = float(roc_auc_score(y, oof_probs))
    brier = float(brier_score_loss(y, oof_probs))
    acc = float(accuracy_score(y, (oof_probs >= 0.5).astype(int)))

    # Calcolo delle Permutation Feature Importance rispetto a ROC-AUC sul campione completo per superare le distorsioni tipiche dell'impunity-based feature importance.
    clf.fit(x, y)
    perm = permutation_importance(clf, x, y, n_repeats=5, random_state=random_state, scoring="roc_auc")
    importances: Dict[str, float] = {}
    for idx, f in enumerate(features):
        importances[humanize_label(f)] = round(float(max(0.0, perm.importances_mean[idx])), 4)

    # Ordinamento decrescente delle importanze
    sorted_importances = dict(sorted(importances.items(), key=lambda item: item[1], reverse=True))

    high_risk_mask = oof_probs >= 0.5
    high_risk_count = int(np.sum(high_risk_mask))
    high_risk_share = float((high_risk_count / n_samples) * 100.0)

    top_drivers = list(sorted_importances.keys())[:2]
    drivers_str = ", ".join(top_drivers) if top_drivers else "nessun driver dominante"

    is_it = (lang == "it")
    if is_it:
        summary_text = (
            f"Modello di classificazione {model_name} sul target {humanize_label(target_col)}: "
            f"raggiunta metrica ROC-AUC pari a {auc:.3f} con Brier score pari a {brier:.3f}. "
            f"Il {high_risk_share:.1f}% della popolazione ({high_risk_count} osservazioni) "
            f"si colloca nella fascia di rischio elevato. Principali driver predittivi: {drivers_str}."
        )
    else:
        summary_text = (
            f"{model_name} classification model on target {humanize_label(target_col)}: "
            f"achieved ROC-AUC of {auc:.3f} with Brier score of {brier:.3f}. "
            f"{high_risk_share:.1f}% of population ({high_risk_count} observations) "
            f"falls into the high-risk bracket. Key predictive drivers: {drivers_str}."
        )

    return SupervisedClassificationResult(
        target_col=humanize_label(target_col),
        features_used=[humanize_label(f) for f in features],
        model_name=model_name,
        total_samples=n_samples,
        positive_rate_pct=round(pos_rate, 2),
        roc_auc=round(auc, 3),
        brier_score=round(brier, 3),
        accuracy=round(acc * 100.0, 2),
        feature_importances=sorted_importances,
        high_risk_threshold=0.5,
        high_risk_count=high_risk_count,
        high_risk_share_pct=round(high_risk_share, 2),
        summary_text=summary_text,
    )


def compute_supervised_clustering(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Optional[List[str]] = None,
    max_clusters: int = 4,
    random_state: int = 42,
    lang: str = "it",
) -> SupervisedClusteringResult:
    """
    Esegue il clustering supervisionato partizionando lo spazio delle feature
    in segmenti convessi e spiegabili che massimizzano la separazione sulla metrica target.
    """
    if target_col not in df.columns:
        raise ValueError(f"Colonna target {target_col} assente nel dataset.")

    if feature_cols:
        features = [
            c for c in feature_cols
            if c in df.columns and c != target_col and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
    else:
        features = _detect_candidate_features(df, excluded_cols=[target_col])
    if not features:
        raise ValueError("Nessuna feature numerica disponibile per il clustering guidato.")

    sub = df[[target_col] + features].copy()
    sub[features] = sub[features].replace([np.inf, -np.inf], np.nan)
    sub = sub.dropna().copy()
    n_samples = len(sub)
    if n_samples < 25:
        raise ValueError(f"Campione insufficiente ({n_samples} osservazioni) per segmentazione supervisionata.")

    raw_y = sub[target_col]
    unique_y = sorted(raw_y.unique(), key=str)
    is_binary = len(unique_y) == 2
    if is_binary:
        pos_val = 1 if (1 in unique_y and 0 in unique_y) else unique_y[-1]
        y_vals = (raw_y == pos_val).astype(int).values
    else:
        numeric_y = pd.to_numeric(raw_y, errors="coerce")
        sub = sub.assign(_y_num=numeric_y).dropna(subset=["_y_num"])
        if len(sub) < 25:
            raise ValueError(f"Campione insufficiente ({len(sub)} osservazioni) per segmentazione supervisionata.")
        y_vals = sub["_y_num"].values.astype(float)
    x_vals = sub[features].values
    target_overall_mean = float(np.mean(y_vals))

    min_leaf = max(5, n_samples // 30)

    if is_binary:
        tree = DecisionTreeClassifier(
            max_leaf_nodes=max_clusters,
            min_samples_leaf=min_leaf,
            random_state=random_state,
        )
        target_type = "binary"
    else:
        tree = DecisionTreeRegressor(
            max_leaf_nodes=max_clusters,
            min_samples_leaf=min_leaf,
            random_state=random_state,
        )
        target_type = "continuous"

    tree.fit(x_vals, y_vals)
    leaf_ids = tree.apply(x_vals)
    unique_leaves = list(np.unique(leaf_ids))

    # Quota di varianza target spiegata: R2 residuale per target continui, riduzione relativa del Brier score rispetto al prior naive per target binari.
    if not is_binary:
        preds = tree.predict(x_vals)
        total_ss = np.sum((y_vals - target_overall_mean) ** 2)
        res_ss = np.sum((y_vals - preds) ** 2)
        explained_pct = float(max(0.0, 1.0 - (res_ss / (total_ss + 1e-12)))) * 100.0
    else:
        brier_base = brier_score_loss(y_vals, np.full_like(y_vals, target_overall_mean, dtype=float))
        brier_tree = brier_score_loss(y_vals, tree.predict_proba(x_vals)[:, 1])
        explained_pct = float(max(0.0, (brier_base - brier_tree) / (brier_base + 1e-12))) * 100.0

    # Risalita bottom-up dall'ID foglia alla radice dell'albero per estrarre regole decisionali convesse e spiegabili.
    tree_obj = tree.tree_
    feature_names = features

    def get_rules_for_leaf(node_id: int) -> str:
        conditions: List[str] = []
        curr = node_id
        while curr != 0:
            parent = np.where(tree_obj.children_left == curr)[0]
            if len(parent) > 0:
                p_id = parent[0]
                feat = feature_names[tree_obj.feature[p_id]]
                thresh = tree_obj.threshold[p_id]
                conditions.append(f"{humanize_label(feat)} <= {thresh:.2f}")
                curr = p_id
            else:
                parent_r = np.where(tree_obj.children_right == curr)[0]
                if len(parent_r) > 0:
                    p_id = parent_r[0]
                    feat = feature_names[tree_obj.feature[p_id]]
                    thresh = tree_obj.threshold[p_id]
                    conditions.append(f"{humanize_label(feat)} > {thresh:.2f}")
                    curr = p_id
                else:
                    break
        conditions.reverse()
        return " e ".join(conditions) if conditions else "intero spazio campionario"

    segments: List[SupervisedClusterPartition] = []
    seg_summaries: List[str] = []

    for s_idx, l_id in enumerate(unique_leaves, 1):
        mask = leaf_ids == l_id
        s_count = int(np.sum(mask))
        s_share = (s_count / n_samples) * 100.0
        s_mean = float(np.mean(y_vals[mask]))
        lift = (s_mean / target_overall_mean) if abs(target_overall_mean) > 1e-9 else 1.0
        rule_desc = get_rules_for_leaf(l_id)

        segments.append(
            SupervisedClusterPartition(
                segment_id=s_idx,
                segment_rule=rule_desc,
                sample_count=s_count,
                share_pct=round(s_share, 2),
                target_mean=round(s_mean, 3),
                target_lift_ratio=round(lift, 2),
            )
        )
        seg_summaries.append(f"Segmento {s_idx} ({s_share:.1f}%, lift {lift:.2f}x): {rule_desc}")

    is_it = (lang == "it")
    if is_it:
        summary_text = (
            f"Clustering supervisionato guidato da {humanize_label(target_col)}: "
            f"lo spazio campionario e partizionato in {len(segments)} segmenti convessi ottimali "
            f"con varianza spiegata sul target pari al {explained_pct:.1f}%. "
            f"{'; '.join(seg_summaries)}."
        )
    else:
        summary_text = (
            f"Supervised target-guided clustering on {humanize_label(target_col)}: "
            f"sample space partitioned into {len(segments)} optimal convex segments "
            f"explaining {explained_pct:.1f}% of target variance. "
            f"{'; '.join(seg_summaries)}."
        )

    return SupervisedClusteringResult(
        target_col=humanize_label(target_col),
        target_type=target_type,
        features_used=[humanize_label(f) for f in features],
        total_samples=n_samples,
        num_segments=len(segments),
        variance_explained_or_gain_pct=round(explained_pct, 2),
        segments=segments,
        summary_text=summary_text,
    )
