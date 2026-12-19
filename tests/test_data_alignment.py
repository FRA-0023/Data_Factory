import pytest
import pandas as pd

from worker.data_alignment import DataAlignmentEngine
from worker import factory_cli


@pytest.fixture
def mock_sales_events_df():
    dates = pd.date_range("2025-03-01", "2025-09-01", freq="D")
    return pd.DataFrame({
        "event_date": dates,
        "ticker": ["AAG.V"] * len(dates),
        "return": [0.01] * len(dates)
    })


def test_extract_temporal_span(mock_sales_events_df):
    engine = DataAlignmentEngine()
    span = engine.extract_temporal_span(mock_sales_events_df, time_col="event_date")
    assert span.start_date == "2025-03-01"
    assert span.end_date == "2025-09-01"
    assert span.total_calendar_days == 185
    assert span.observed_periods == 185


def test_audit_alignment_gap_detection(mock_sales_events_df, tmp_path):
    # Setup storage_dir with a file that is too short
    short_df = pd.DataFrame({
        "date": pd.date_range("2025-05-01", "2025-08-01", freq="D"),
        "adj_close": [2000.0] * 93
    })
    short_path = tmp_path / "gold_futures.parquet"
    short_df.to_parquet(short_path)

    engine = DataAlignmentEngine(storage_dir=tmp_path)
    report = engine.audit_alignment(
        mock_sales_events_df,
        context="mining",
        estimation_buffer_days=180,
        post_event_buffer_days=15,
        time_col="event_date"
    )

    # 2025-03-01 minus 180 days is ~2024-09-02
    assert report.effective_required_span.start_date == "2024-09-02"
    assert report.effective_required_span.end_date == "2025-09-16"
    assert report.fully_aligned is False

    gold_req = next(r for r in report.requirements if r.ticker == "GC=F")
    assert gold_req.has_local_file is True
    assert gold_req.is_fully_covered is False
    assert "manca storico" in gold_req.gap_description.lower()


def test_audit_alignment_full_coverage(mock_sales_events_df, tmp_path):
    # Setup storage_dir with full coverage files from 2024-01-01 to 2026-01-01
    full_df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", "2026-01-01", freq="D"),
        "adj_close": [100.0] * 732
    })
    for f in ["gold_futures.parquet", "tsx_composite.parquet", "sp500.parquet", "silver_futures.parquet"]:
        full_df.to_parquet(tmp_path / f)

    engine = DataAlignmentEngine(storage_dir=tmp_path)
    report = engine.audit_alignment(
        mock_sales_events_df,
        context="mining",
        estimation_buffer_days=180,
        post_event_buffer_days=15,
        time_col="event_date"
    )

    assert report.fully_aligned is True
    assert all(r.is_fully_covered for r in report.requirements)
    assert "pienamente allineato" in report.summary_text


def test_cli_align_command(mock_sales_events_df, tmp_path):
    events_file = tmp_path / "events.parquet"
    mock_sales_events_df.to_parquet(events_file)
    out_audit = tmp_path / "audit.json"

    # Full files in tmp_path storage
    full_df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", "2026-01-01", freq="D"),
        "adj_close": [100.0] * 732
    })
    for f in ["gold_futures.parquet", "tsx_composite.parquet", "sp500.parquet", "silver_futures.parquet"]:
        full_df.to_parquet(tmp_path / f)

    ret = factory_cli.main([
        "align",
        str(events_file),
        "--context", "mining",
        "--storage-dir", str(tmp_path),
        "--out", str(out_audit)
    ])
    assert ret == 0
    assert out_audit.exists()
