"""Key indicators computed from the hourly table. Each KPI is a function with a test."""

import numpy as np
import pandas as pd

LOCAL_TIMEZONE = "Europe/Paris"
RENEWABLE_COLUMNS = ["solar_mw", "wind_mw", "hydro_mw"]
HEATING_THRESHOLD_C = 15.0  # below this daily mean temperature, heating drives consumption
MIN_HOURS_PER_DAY = 20  # a day with fewer hours is incomplete and is left out


def daily_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per local calendar day.

    Columns: date, hours, mean_mw, peak_mw, peak_hour, energy_gwh, mean_temperature_c,
    renewable_share (regional solar + wind + hydro production divided by consumption).
    """
    df = hourly.copy()
    local = df["timestamp"].dt.tz_convert(LOCAL_TIMEZONE)
    df["date"] = local.dt.date
    df["hour"] = local.dt.hour
    df["renewable_mw"] = df[RENEWABLE_COLUMNS].sum(axis=1)

    grouped = df.groupby("date")
    daily = pd.DataFrame(
        {
            "hours": grouped["consumption_mw"].size(),
            "mean_mw": grouped["consumption_mw"].mean(),
            "peak_mw": grouped["consumption_mw"].max(),
            "peak_hour": df.loc[grouped["consumption_mw"].idxmax(), ["date", "hour"]].set_index(
                "date"
            )["hour"],
            # each row is one hour, so MW summed over hours gives MWh
            "energy_gwh": grouped["consumption_mw"].sum() / 1000,
            "mean_temperature_c": grouped["temperature_c"].mean(),
            "renewable_share": grouped["renewable_mw"].sum() / grouped["consumption_mw"].sum(),
        }
    )
    daily = daily[daily["hours"] >= MIN_HOURS_PER_DAY]
    return daily.reset_index()





def high_demand_threshold(daily: pd.DataFrame, quantile: float = 0.85) -> float:
    """Daily mean consumption (MW) above which a day counts as a high-demand day."""
    return float(daily["mean_mw"].quantile(quantile))


def weekend_weekday_ratio(df: pd.DataFrame) -> float:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("Europe/Paris")

    weekend_mean = df.loc[df["timestamp"].dt.dayofweek >= 5, "consumption_mw"].mean()

    weekday_mean = df.loc[df["timestamp"].dt.dayofweek < 5, "consumption_mw"].mean()

    return weekend_mean / weekday_mean
