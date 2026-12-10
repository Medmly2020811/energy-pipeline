import datetime as dt

import pandas as pd
import pytest

from energy_pipeline.features import build_daily_features, make_target, time_split


def daily_table(days: int = 30) -> pd.DataFrame:
    """Invented daily table: consumption rises by 10 MW per day from 3000."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=days, freq="D").date,
            "mean_mw": [3000.0 + 10 * i for i in range(days)],
            "mean_temperature_c": 10.0,
        }
    )


def test_lags_use_previous_days():
    first = build_daily_features(daily_table()).iloc[0]
    assert first["date"] == dt.date(2025, 1, 8)
    assert first["mean_mw_lag1"] == 3060.0  # 7 January
    assert first["mean_mw_lag7"] == 3000.0  # 1 January


def test_time_split_trains_on_the_past_only():
    # Shuffle the rows first, so the test also checks that time_split sorts them.
    table = build_daily_features(daily_table()).sample(frac=1, random_state=0)
    train, test = time_split(table, test_days=5)
    assert len(test) == 5
    assert train["date"].max() < test["date"].min()


def test_make_target_rejects_one_class_test_period():
    # Consumption only rises, so all 5 test days are above the training threshold.
    train, test = time_split(build_daily_features(daily_table()), test_days=5)
    with pytest.raises(ValueError, match="only one class"):
        make_target(train, test)
