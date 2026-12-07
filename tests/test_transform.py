import pandas as pd

from energy_pipeline.transform import clean_consumption, clean_weather


def raw_consumption(rows):
    """rows: list of (date_heure, nature, consommation)."""

    df = pd.DataFrame(rows, columns=["date_heure", "nature", "consommation"])

    for column in ["thermique", "eolien", "solaire", "hydraulique"]:
        df[column] = 10

    return df


def test_clean_consumption_averages_within_the_hour():
    raw = raw_consumption(
        [
            ("2025-01-01T00:00:00+00:00", "Données définitives", 3000),
            ("2025-01-01T00:30:00+00:00", "Données définitives", 4000),
        ]
    )

    assert clean_consumption(raw).loc[0, "consumption_mw"] == 3500.0


def test_clean_consumption_prefers_consolidated():
    raw = raw_consumption(
        [
            ("2025-01-01T00:00:00+00:00", "Données temps réel", 9999),
            ("2025-01-01T00:00:00+00:00", "Données consolidées", 3000),
        ]
    )

    result = clean_consumption(raw)

    assert len(result) == 1
    assert result.loc[0, "consumption_mw"] == 3000.0


def test_clean_consumption_converts_text_numbers():
    raw = raw_consumption(
        [
            ("2025-01-01T00:00:00+00:00", "Données définitives", "3000"),
        ]
    )

    result = clean_consumption(raw)

    assert result.loc[0, "consumption_mw"] == 3000.0


def test_clean_weather_drops_negative_wind():
    raw = pd.DataFrame(
        {
            "time": [
                "2025-01-01T00:00:00",
                "2025-01-01T01:00:00",
                "2025-01-01T02:00:00",
            ],
            "temperature_c": [15, 20, 25],
            "wind_kmh": [5.0, -2.0, 10.0],
            "humidity_pct": [60, 70, 80],
        }
    )

    result = clean_weather(raw)

    assert len(result) == 2
    assert (result["wind_kmh"] >= 0).all()
