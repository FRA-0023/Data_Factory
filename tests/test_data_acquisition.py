import pytest
import pandas as pd

from worker.data_acquisition import WebDataAcquisition, _compute_sha256
from worker import factory_cli


@pytest.fixture
def sample_table_html(tmp_path):
    html_content = """
    <!DOCTYPE html>
    <html>
    <head><title>Test Market Quotes</title></head>
    <body>
        <h1>Financial Summary Table</h1>
        <table id="quotes-table">
            <thead>
                <tr>
                    <th>Date</th>
                    <th>Ticker</th>
                    <th>Close Price</th>
                    <th>Volume Traded</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>2026-01-15</td>
                    <td>ASML</td>
                    <td>850.50</td>
                    <td>125000</td>
                </tr>
                <tr>
                    <td>2026-01-16</td>
                    <td>ASML</td>
                    <td>862.00</td>
                    <td>143000</td>
                </tr>
                <tr>
                    <td>2026-01-17</td>
                    <td>ASML</td>
                    <td>858.20</td>
                    <td>98000</td>
                </tr>
            </tbody>
        </table>
    </body>
    </html>
    """
    file_path = tmp_path / "test_quotes.html"
    file_path.write_text(html_content, encoding="utf-8")
    return file_path


def test_save_acquired_data_parquet_and_sha256(tmp_path):
    df = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02"],
        "close": [100.5, 102.0],
        "volume": [1000, 1500]
    })
    acq = WebDataAcquisition(headless=True)
    out_parquet = tmp_path / "saved.parquet"
    res = acq.save_acquired_data(df, out_parquet, source_label="unit_test")

    assert res["status"] == "ok"
    assert res["rows"] == 2
    assert res["cols"] == 3
    assert out_parquet.exists()
    assert len(res["sha256"]) == 64
    assert res["sha256"] == _compute_sha256(out_parquet)


def test_scrape_tables_from_local_html(sample_table_html, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_FACTORY_ALLOWED_DATA_DIRS", str(tmp_path))
    acq = WebDataAcquisition(headless=True)
    url = sample_table_html.as_uri()

    df = acq.scrape_tables(url, wait_selector="#quotes-table")
    assert len(df) == 3
    assert "close_price" in df.columns
    assert "volume_traded" in df.columns
    assert df["ticker"].iloc[0] == "ASML"


def test_cli_acquire_command(sample_table_html, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_FACTORY_ALLOWED_DATA_DIRS", str(tmp_path))
    out_file = tmp_path / "cli_acquired.csv"
    ret = factory_cli.main([
        "acquire",
        sample_table_html.as_uri(),
        "--mode", "table",
        "--out", str(out_file)
    ])
    assert ret == 0
    assert out_file.exists()
    df_read = pd.read_csv(out_file)
    assert len(df_read) == 3
    assert "close_price" in df_read.columns
