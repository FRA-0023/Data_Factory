"""
Unit tests per la libreria ChartToolkit.
Verifica che ogni funzione grafica generi stringhe Base64 PNG valide e gestisca input mancanti in modo sicuro.
"""

import unittest
import base64
import pandas as pd
from worker.charts import ChartToolkit


class TestChartToolkit(unittest.TestCase):

    def setUp(self):
        self.toolkit = ChartToolkit()
        self.df_sales = pd.DataFrame({
            "revenue": [1000, 1500, 2000, 2500, 12000, 15000, 800, 950, 1100],
            "customer_segment": ["SMB", "SMB", "Consumer", "Consumer", "Enterprise", "Enterprise", "Consumer", "SMB", "Consumer"],
            "churn_risk": [0, 1, 0, 1, 0, 0, 1, 0, 1],
            "discount_rate": [0.10, 0.15, 0.25, 0.30, 0.05, 0.08, 0.22, 0.12, 0.28]
        })
        self.df_energy = pd.DataFrame({
            "capacity": [2.5, 3.1, 10.0, 50.0, 120.0, 450.0, 1.2, 0.8, 15.0],
            "country": ["NO", "NO", "ES", "ES", "CH", "CH", "IT", "FR", "DE"],
            "company": ["Statkraft", "Statkraft", "Iberdrola", "Iberdrola", "Alpiq", "Axpo", "Enel", "EDF", "RWE"],
            "technology": ["Run-of-river", "Run-of-river", "Reservoir", "Pumped storage", "Reservoir", "Reservoir", "Run-of-river", "Run-of-river", "Biomass"]
        })

    def test_plot_skewness_distribution(self):
        res = self.toolkit.plot_skewness_distribution(self.df_sales, metric_col="revenue", unit="€")
        self.assertIn("chart", res)
        self.assertIn("title", res)
        self.assertIn("takeaway", res)
        self.assertTrue(len(res["chart"]) > 100)
        # Verify base64 decode
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_category_ranking(self):
        res = self.toolkit.plot_category_ranking(self.df_energy, cat_col="country", metric_col="capacity", top_n=5, unit="MW")
        self.assertIn("chart", res)
        self.assertTrue(len(res["chart"]) > 100)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_horizontal_ranking(self):
        res = self.toolkit.plot_horizontal_ranking(self.df_energy, cat_col="company", metric_col="capacity", top_n=5, unit="MW")
        self.assertIn("chart", res)
        self.assertTrue(len(res["chart"]) > 100)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_pareto_concentration(self):
        res = self.toolkit.plot_pareto_concentration(self.df_energy, cat_col="company", metric_col="capacity", top_n=5)
        self.assertIn("chart", res)
        self.assertTrue(len(res["chart"]) > 100)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_volume_vs_risk(self):
        res = self.toolkit.plot_volume_vs_risk(self.df_sales, cat_col="customer_segment", volume_col="revenue", risk_col="churn_risk")
        self.assertIn("chart", res)
        self.assertTrue(len(res["chart"]) > 100)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_discontinuity_threshold(self):
        res = self.toolkit.plot_discontinuity_threshold(self.df_sales, metric_col="discount_rate", threshold=0.20, risk_col="churn_risk")
        self.assertIn("chart", res)
        self.assertTrue(len(res["chart"]) > 100)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_missing_column_returns_empty(self):
        res = self.toolkit.plot_skewness_distribution(self.df_sales, metric_col="non_existent_column")
        self.assertEqual(res, {})

    def test_plot_conditional_boxplot(self):
        res = self.toolkit.plot_conditional_boxplot(self.df_sales, cat_col="customer_segment", metric_col="revenue", unit="€")
        self.assertIn("chart", res)
        self.assertIn("title", res)
        self.assertIn("takeaway", res)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_violin_distribution(self):
        res = self.toolkit.plot_violin_distribution(self.df_sales, cat_col="customer_segment", metric_col="revenue", unit="€")
        self.assertIn("chart", res)
        self.assertIn("title", res)
        self.assertIn("takeaway", res)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_bivariate_scatter_regression(self):
        res = self.toolkit.plot_bivariate_scatter_regression(self.df_sales, x_col="revenue", y_col="discount_rate", unit_x="€", unit_y="%")
        self.assertIn("chart", res)
        self.assertIn("title", res)
        self.assertIn("takeaway", res)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_joint_distribution(self):
        res = self.toolkit.plot_joint_distribution(self.df_sales, x_col="revenue", y_col="discount_rate", unit_x="€", unit_y="%")
        self.assertIn("chart", res)
        self.assertIn("title", res)
        self.assertIn("takeaway", res)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_correlation_matrix(self):
        res = self.toolkit.plot_correlation_matrix(self.df_sales, method="spearman")
        self.assertIn("chart", res)
        self.assertIn("title", res)
        self.assertIn("takeaway", res)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_time_series_trend_single(self):
        df_ts = pd.DataFrame({
            "year": [2018, 2019, 2020, 2021, 2022],
            "revenue": [1000, 1200, 1150, 1400, 1650]
        })
        res = self.toolkit.plot_time_series_trend(df_ts, time_col="year", metric_col="revenue", unit="€")
        self.assertIn("chart", res)
        self.assertIn("title", res)
        self.assertIn("takeaway", res)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_time_series_trend_panel(self):
        df_panel = pd.DataFrame({
            "country": ["Italy", "Italy", "Italy", "Germany", "Germany", "Germany"],
            "year": [2010, 2015, 2020, 2010, 2015, 2020],
            "debt": [119.2, 135.3, 154.9, 82.4, 72.1, 68.7]
        })
        res = self.toolkit.plot_time_series_trend(df_panel, time_col="year", metric_col="debt", entity_col="country", unit="% PIL")
        self.assertIn("chart", res)
        self.assertIn("title", res)
        self.assertIn("takeaway", res)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))


    def test_plot_volume_vs_risk_dynamic_scaling(self):
        # Grandezze monetarie elevate (Milioni) e rischio percentuale (0..100)
        df_millions = pd.DataFrame({
            "segment": ["Enterprise", "MidMarket", "SMB", "Consumer"],
            "volume": [25_000_000, 12_000_000, 5_500_000, 800_000],
            "risk": [12.5, 24.0, 35.2, 58.0]
        })
        res = self.toolkit.plot_volume_vs_risk(df_millions, cat_col="segment", volume_col="volume", risk_col="risk")
        self.assertIn("chart", res)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))

    def test_plot_volume_vs_risk_more_than_four_categories_palette(self):
        # Più di 4 categorie per verificare il ciclo corretto dei colori
        df_many = pd.DataFrame({
            "category": [f"Cat_{i}" for i in range(8)],
            "volume": [100 + i * 50 for i in range(8)],
            "risk": [0.1 * (i % 5) for i in range(8)]
        })
        res = self.toolkit.plot_volume_vs_risk(df_many, cat_col="category", volume_col="volume", risk_col="risk")
        self.assertIn("chart", res)
        decoded = base64.b64decode(res["chart"])
        self.assertTrue(decoded.startswith(b'\x89PNG'))


if __name__ == "__main__":
    unittest.main()

