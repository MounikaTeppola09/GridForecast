import numpy as np
import pandas as pd

REGIONS = ["ERCO", "PJM", "CISO", "MISO", "NYIS", "ISNE", "SWPP", "BPAT"]

DEMAND_VERSION = {"ERCO": "v3", "PJM": "v1", "CISO": "v1", "MISO": "v1",
                  "NYIS": "v1", "ISNE": "v1", "SWPP": "v3", "BPAT": "v3"}

CAL = ["hour", "day_of_week", "month", "day_of_year", "is_weekend", "is_holiday",
       "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
WEATHER = ["temperature_2m", "temp_hottest_city", "temp_coldest_city", "cdh", "hdh",
           "temp_lag_1", "temp_lag_3", "temp_mean_24h",
           "relative_humidity_2m", "dew_point_2m", "apparent_temperature", "precipitation",
           "cloud_cover", "wind_speed_10m", "wind_speed_100m", "shortwave_radiation"]
LEVEL = ["demand_lag_24", "demand_lag_48", "demand_lag_168", "demand_mean_prev_day", "demand_max_prev_day"]

DEMAND_FEATURES = {
    "v1": CAL + LEVEL + ["years_since_2019"] + WEATHER,               # predicts demand in MWh
    "v3": CAL + [f"{c}_rel" for c in LEVEL] + WEATHER,                # predicts demand / 365-day average
}

REN_CAL = ["hour", "day_of_week", "month", "day_of_year", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
REN_WEATHER = {"solar": ["shortwave_radiation", "cloud_cover", "temperature_2m", "precipitation", "relative_humidity_2m"],
               "wind": ["wind_speed_100m", "wind_speed_10m", "temperature_2m", "precipitation"]}
REN_FEATURES = {s: REN_CAL + REN_WEATHER[s] + [f"{s}_cf_lag24", f"{s}_cf_prevday"] for s in ("solar", "wind")}


def add_demand_anchor(df: pd.DataFrame) -> pd.DataFrame:
    """Trailing 365-day average demand (ending 24h earlier) and v3 relative features."""
    df = df.sort_values(["region", "ts_utc"]).copy()
    g = df.groupby("region")
    df["anchor"] = g.demand_mwh.transform(lambda s: s.shift(24).rolling(24 * 365, min_periods=24 * 300).mean())
    for c in LEVEL:
        df[f"{c}_rel"] = df[c] / df.anchor
    return df


def recompute_temperature_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rebuild temperature-derived features after temperatures change (used by what-if scenarios)."""
    df = df.sort_values(["region", "ts_utc"]).copy()
    g = df.groupby("region").temperature_2m
    df["cdh"] = (df.temperature_2m - 65).clip(lower=0)
    df["hdh"] = (65 - df.temperature_2m).clip(lower=0)
    df["temp_lag_1"] = g.shift(1)
    df["temp_lag_3"] = g.shift(3)
    df["temp_mean_24h"] = g.transform(lambda s: s.rolling(24, min_periods=1).mean())
    return df


def add_renewable_features(df: pd.DataFrame) -> pd.DataFrame:
    """Capacity estimate (60-day max, ending 2 days earlier), capacity factor and its lags."""
    df = df.sort_values(["region", "ts_utc"]).copy()
    g = df.groupby("region")
    for src in ("solar", "wind"):
        col = f"gen_{src}_mwh"
        df[f"{src}_cap"] = g[col].transform(lambda s: s.shift(48).rolling(24 * 60, min_periods=24 * 20).max())
        df[f"{src}_cf"] = (df[col] / df[f"{src}_cap"]).replace([np.inf, -np.inf], np.nan)
    g = df.groupby("region")
    for src in ("solar", "wind"):
        df[f"{src}_cf_lag24"] = g[f"{src}_cf"].shift(24)
        df[f"{src}_cf_prevday"] = g[f"{src}_cf"].transform(lambda s: s.shift(24).rolling(24, min_periods=18).mean())
    return df


def as_model_input(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Select model columns with consistent types (region as text, everything else as float)."""
    out = df[["region"] + [c for c in columns if c != "region"]].copy()
    for c in out.columns:
        if c != "region":
            out[c] = out[c].astype("float64")
    return out