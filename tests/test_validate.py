import pandas as pd
import pandera.errors
import pytest

from energy_pipeline.validate import validate_hourly


def make_valid_hourly_table():
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01 00:00",
                periods=3,
                freq="h",
                tz="UTC",
            ),
            "consumption_mw": [3000.0, 3200.0, 3100.0],
            "solar_mw": [100.0, 200.0, 150.0],
            "wind_mw": [500.0, 600.0, 550.0],
            "thermal_mw": [800.0, 850.0, 820.0],
            "hydro_mw": [400.0, 420.0, 410.0],
            "temperature_c": [12.0, 13.0, 14.0],
            "wind_kmh": [15.0, 18.0, 16.0],
            "humidity_pct": [65.0, 60.0, 62.0],
        }
    )


def test_validate_hourly_accepts_valid_data():
    df = make_valid_hourly_table()

    result = validate_hourly(df)

    assert len(result) == 3
    assert result["timestamp"].is_unique


def test_validate_hourly_rejects_negative_consumption():
    df = make_valid_hourly_table()

    df.loc[1, "consumption_mw"] = -100.0

    with pytest.raises(pandera.errors.SchemaErrors):
        validate_hourly(df)
