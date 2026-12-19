"""
Unit Tests per Hardening Scientifico di AutonomousAnalyst ed ExecutiveReporter — Data Factory OS
Verifica il protocollo ReAct/Reflexion, il provider agnostico, la pre-pulizia automatica e l'anti-clipping dei KPI.
"""

import os
import unittest
import pandas as pd
from pathlib import Path
from unittest.mock import patch

from worker.autonomous_analyst import AutonomousAnalyst
from worker.reporter import ExecutiveReporter


class TestAnalystHardening(unittest.TestCase):

    def setUp(self):
        self.reporter = ExecutiveReporter()

    def test_provider_agnostic_env_resolution(self):
        # Verifica risoluzione gerarchica di LLM_API_KEY, LLM_MODEL, LLM_BASE_URL
        with patch.dict(os.environ, {
            "LLM_API_KEY": "test-key-generic",
            "LLM_MODEL": "qwen2.5-coder:32b",
            "LLM_BASE_URL": "http://my-vllm-host:8000/v1"
        }, clear=True):
            analyst = AutonomousAnalyst()
            self.assertEqual(analyst.api_key, "test-key-generic")
            self.assertEqual(analyst.model, "qwen2.5-coder:32b")
            self.assertEqual(analyst.base_url, "http://my-vllm-host:8000/v1")

    def test_gemini_provider_auto_resolution(self):
        # Verifica auto-routing su endpoint Google Gemini se è presente GEMINI_API_KEY
        with patch.dict(os.environ, {
            "GEMINI_API_KEY": "AIzaSyFakeGeminiKey123"
        }, clear=True):
            analyst = AutonomousAnalyst()
            self.assertEqual(analyst.api_key, "AIzaSyFakeGeminiKey123")
            self.assertEqual(analyst.model, "gemini-2.5-flash")
            self.assertEqual(analyst.base_url, "https://generativelanguage.googleapis.com/v1beta/openai")

    def test_local_provider_without_api_key(self):
        # Endpoint locale (Ollama / localhost) non deve richiedere obbligatoriamente API key
        with patch.dict(os.environ, {
            "LLM_BASE_URL": "http://localhost:11434/v1",
            "LLM_MODEL": "mistral"
        }, clear=True):
            analyst = AutonomousAnalyst()
            self.assertEqual(analyst.api_key, "local-provider")
            self.assertEqual(analyst.base_url, "http://localhost:11434/v1")

    def test_missing_api_key_raises_informative_value_error(self):
        with patch.dict(os.environ, {}, clear=True):
            analyst = AutonomousAnalyst()
            dummy_csv = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"
            with self.assertRaises(ValueError) as ctx:
                analyst.analyze_dataset(dummy_csv, objective="Test")
            self.assertIn("Nessuna chiave API trovata", str(ctx.exception))

    def test_auto_clean_triggers_on_dirty_dataset(self):
        # Crea un dataset sporco con spazi e sentinelle
        dirty_csv = Path(__file__).resolve().parent / "temp_dirty_test.csv"
        df_dirty = pd.DataFrame({
            " Customer Name ": ["Alpha", "Beta", "Gamma"],
            "Monthly Spend": ["€ 100", "€ 200", "-999"],
            "churn_flag": [0, 1, 0]
        })
        df_dirty.to_csv(dirty_csv, index=False)

        try:
            analyst = AutonomousAnalyst(api_key="mock-key", base_url="http://localhost:11434/v1")

            # Mock del loop LLM per verificare solo la fase di pre-cleaning preliminare
            with patch.object(analyst, "_call_llm") as mock_llm:
                mock_llm.return_value = {
                    "choices": [{
                        "message": {
                            "content": "# TITOLO: Analisi preliminare\n\n## 1. Sintesi Esecutiva\nContenuto test."
                        }
                    }]
                }
                res = analyst.analyze_dataset(dirty_csv, objective="Verifica pre-clean", auto_clean=True)
                self.assertTrue(res["success"])

                # Verifica che nei messaggi inviati all'LLM sia stata iniettata la nota di pre-bonifica DataCleaner (IT o EN)
                user_content = mock_llm.call_args[0][0][1]["content"]
                self.assertTrue(any(k in user_content for k in [
                    "PRE-PULIZIA DETERMINISTICA AUTOMATICA APPLICATA (DataCleaner)",
                    "AUTOMATIC DETERMINISTIC PRE-CLEANING APPLIED (DataCleaner)"
                ]))
        finally:
            if dirty_csv.exists():
                try:
                    dirty_csv.unlink()
                except OSError:
                    pass

    def test_kpi_anti_clipping_font_scaling(self):
        # Valore KPI corto standard
        kpi_short = {"label": "Fatturato", "val": "€ 1.200"}
        html_short = self.reporter._format_kpi_box_html(kpi_short)
        self.assertNotIn("style=\"font-size:", html_short)

        # Valore KPI medio (12-15 caratteri)
        kpi_medium = {"label": "Cassa a Rischio", "val": "€ 142.500.000"}
        html_medium = self.reporter._format_kpi_box_html(kpi_medium)
        self.assertIn("style=\"font-size: 14.5px;\"", html_medium)

        # Valore KPI molto lungo (> 15 caratteri)
        kpi_long = {"label": "Capacità Totale Installata", "val": "1.250.000,50 MW/h"}
        html_long = self.reporter._format_kpi_box_html(kpi_long)
        self.assertIn("style=\"font-size: 13px;\"", html_long)

    def test_label_map_propagation_in_reporter_charts(self):
        # Verifica che il parser dei grafici propaghi correttamente label_map a plot_conditional_boxplot
        df = pd.DataFrame({
            "segment": ["A", "B", "A", "B", "A"],
            "revenue": [100.0, 200.0, 150.0, 300.0, 250.0]
        })
        profile = {"group_col": "segment", "metric_col": "revenue", "metric_unit": "€"}
        specs = [{
            "type": "conditional_boxplot",
            "cat_col": "segment",
            "metric_col": "revenue",
            "label_map": {"A": "Segmento Premium", "B": "Segmento Base"},
            "title": "Figura 1: Boxplot con etichette semantiche",
            "takeaway": "Takeaway di prova"
        }]
        exhibits = self.reporter._parse_and_generate_charts(specs, df, profile)
        self.assertEqual(len(exhibits), 1)
        self.assertIn("chart", exhibits[0])


if __name__ == "__main__":
    unittest.main()
