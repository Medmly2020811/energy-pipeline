from datetime import UTC, datetime

import pandas as pd

from energy_pipeline.monitoring import completeness, failed_checks, freshness


def hourly(start: str, hours: int) -> pd.DataFrame:
    return pd.DataFrame({"timestamp": pd.date_range(start, periods=hours, freq="1h", tz="UTC")})


def test_freshness_ok_when_recent():
    table = hourly("2026-01-01", 24)  # last row: 1 January, 23:00
    result = freshness(table, now=datetime(2026, 1, 2, 11, 0, tzinfo=UTC))
    assert result["age_hours"] == 12.0
    assert result["ok"]


def test_freshness_fails_when_nine_days_old():
    table = hourly("2026-01-01", 24)  # last row: 1 January, 23:00
    result = freshness(table, now=datetime(2026, 1, 10, 23, 0, tzinfo=UTC))
    assert result["age_hours"] == 216.0  # 9 days
    assert not result["ok"]


def test_completeness_reports_48_missing_hours():
    table = hourly("2026-01-01", 40 * 24)  # 40 days, hourly
    gap_start = table["timestamp"].max() - pd.Timedelta(days=5)
    gap_end = gap_start + pd.Timedelta(hours=47)  # 48 hours removed
    table = table[~table["timestamp"].between(gap_start, gap_end)]
    result = completeness(table)
    assert result["missing_hours"] == 48
    assert not result["ok"]  # 48 / 720 = 6.7 % > 2 %


def test_failed_checks_freshness_only_and_drift_only():
    only_stale = {
        "freshness": {"ok": False, "age_hours": 100.0},
        "completeness": {"ok": True, "missing_hours": 0},
        "drift": {"temperature_c": {"drifted": False}},
    }
    only_drift = {
        "freshness": {"ok": True, "age_hours": 5.0},
        "completeness": {"ok": True, "missing_hours": 0},
        "drift": {"temperature_c": {"drifted": True}},
    }
    problems = failed_checks(only_stale)
    assert len(problems) == 1
    assert problems[0].startswith("data is stale")
    assert failed_checks(only_drift) == []
