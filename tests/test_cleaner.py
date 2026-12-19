"""
Unit Tests per DataCleaner e Contratti di Handoff — Data Factory OS
Verifica le direttive di advanced-data-cleaning:
1. Normalizzazione colonne snake_case.
2. Bonifica sentinelle (-999, 'N/A') in NaN.
3. Casting stringhe formattate (€ 1.200 -> float).
4. Creazione flag {col}_is_imputed.
5. Winsorization e clipping outlier.
6. Generazione ricetta per Machine Learning e rilevamento multicollinairita.
"""

import pytest
import pandas as pd
import numpy as np

from worker.cleaner import DataCleaner
from worker.contracts import CleaningDirectives, CleaningAudit
from worker.profiler import DataProfiler


@pytest.fixture
def dirty_dataset():
    """Genera un DataFrame con varie anomalie reali da bonificare."""
    return pd.DataFrame({
        " Client ID ": ["C01", "C02", "C03", "C04", "C05"],
        "Revenue (€)": ["€ 1.200,50", "€ 450,00", "-999", "€ 3.100,00", "N/A"],
        "Age": [25, 40, -999, 35, np.nan],
        "Constant_Col": [1, 1, 1, 1, 1],
        "Unnamed: 0": [0, 1, 2, 3, 4],
        "Extreme_Value": [10.0, 12.0, 11.0, 10.5, 1000.0]  # Outlier evidente
    })


def test_cleaner_normalizes_and_fixes_sentinels(dirty_dataset, tmp_path):
    cleaner = DataCleaner()
    clean_df, audit = cleaner.clean(dirty_dataset)

    # Verifica snake_case e spazi rimossi
    assert "client_id" in clean_df.columns
    assert "revenue" in clean_df.columns
    assert "age" in clean_df.columns

    # Verifica rimozione colonna costante e indice surrogato
    assert "constant_col" not in clean_df.columns
    assert "unnamed_0" not in clean_df.columns

    # Verifica casting numerico da stringa euro
    assert pd.api.types.is_numeric_dtype(clean_df["revenue"])
    assert clean_df["revenue"].iloc[0] == pytest.approx(1200.50, 0.01)

    # Verifica tracking imputazioni con flag
    assert "age_is_imputed" in clean_df.columns
    assert clean_df["age_is_imputed"].sum() == 2  # -999 e np.nan

    # Verifica audit Pydantic
    assert isinstance(audit, CleaningAudit)
    assert audit.raw_rows == 5
    assert audit.raw_cols == 6
    assert len(audit.dropped_columns) >= 2


def test_cleaner_winsorization_clips_outliers(dirty_dataset):
    directives = CleaningDirectives(clip_outliers=True)
    cleaner = DataCleaner(directives=directives)
    clean_df, audit = cleaner.clean(dirty_dataset)

    # Il valore estremo 1000.0 deve essere stato tagliato dal 99 percentile
    assert clean_df["extreme_value"].max() < 1000.0
    assert "extreme_value" in audit.outliers_clipped_columns


def test_profiler_multicollinearity_detection():
    # Due colonne perfettamente correlate
    x = np.linspace(1, 100, 50)
    df = pd.DataFrame({
        "feature_1": x,
        "feature_2": x * 2.0 + np.random.normal(0, 0.1, 50),
        "feature_3": np.random.uniform(0, 10, 50)
    })

    pairs = DataProfiler.detect_multicollinearity(df, threshold=0.85)
    assert len(pairs) == 1
    assert pairs[0]["feature_a"] == "feature_1"
    assert pairs[0]["feature_b"] == "feature_2"
    assert pairs[0]["abs_r"] > 0.95


def test_profiler_modeling_recipe():
    df = pd.DataFrame({
        "target": [0, 1, 0, 1, 0, 1, 0, 1],
        "feature_a": [1, 2, 3, 4, 5, 6, 7, 8],
        "feature_b": [2, 4, 6, 8, 10, 12, 14, 16],  # Collineare con feature_a
        "feature_c": [5, 4, 3, 2, 1, 0, 5, 4]
    })

    recipe = DataProfiler.generate_modeling_recipe(df)
    assert recipe["problem_type"] == "binary_classification"
    assert recipe["target_column"] == "target"
    # feature_b deve essere esclusa perché collineare con feature_a
    assert "feature_b" in recipe["features_to_exclude"]
    assert "feature_a" in recipe["recommended_features"]
