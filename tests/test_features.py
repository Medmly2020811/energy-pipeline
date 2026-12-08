import pandas as pd
import pytest

from energy_pipeline.features import (
    build_daily_features,
    make_target,
    time_split,
)


def sample_daily_table():
    dates = pd.date_range("2025-01-01", periods=30, freq="D")

    return pd.DataFrame(
        {
            "date": dates,
            "mean_temperature_c": [10.0] * 30,
            "mean_mw": [3000 + 10 * i for i in range(30)],
        }
    )


def test_build_daily_features_lags():
    daily = sample_daily_table()
    features = build_daily_features(daily)

    first = features.iloc[0]

    assert pd.Timestamp(first["date"]) == pd.Timestamp("2025-01-08")
    assert first["mean_mw_lag1"] == 3060
    assert first["mean_mw_lag7"] == 3000


def test_time_split_keeps_chronological_order():
    daily = sample_daily_table()
    features = build_daily_features(daily)

    train, test = time_split(features, test_days=5)

    assert train["date"].max() < test["date"].min()


def test_make_target_raises_when_test_has_one_class():
    train = pd.DataFrame({"mean_mw": [3000, 3100, 3200, 3300, 3400]})

    test = pd.DataFrame({"mean_mw": [3500, 3600, 3700, 3800, 3900]})

    with pytest.raises(ValueError, match="only one class"):
        make_target(train, test)
