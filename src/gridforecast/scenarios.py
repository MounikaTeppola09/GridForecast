"""What-if scenario engine for GridForecast.

Re-runs the forecasting chain (demand -> solar/wind -> net load -> stress score)
for a real historical window with modified inputs, and compares it with a
baseline produced by the same models with no changes.
"""
import numpy as np
import pandas as pd
from . import features as gf

DEMAND_INPUT_COLS = list(dict.fromkeys(["anchor"] + gf.DEMAND_FEATURES["v1"] + gf.DEMAND_FEATURES["v3"]))
REN_INPUT_COLS = list(dict.fromkeys(["solar_cap", "wind_cap"] + gf.REN_FEATURES["solar"] + gf.REN_FEATURES["wind"]))
TEMP_COLS = ["temperature_2m", "temp_hottest_city", "temp_coldest_city", "apparent_temperature"]


def lin(x, x0, x1, pts):
    return np.clip((x - x0) / (x1 - x0), 0, 1) * pts


def label(score):
    return np.select([score >= 80, score >= 60, score >= 40], ["Critical", "High", "Elevated"], "Normal")


def load_frame(spark, region, start, end, history_days=400):
    """Features + generation for one region: the scenario window plus enough history for lags and anchors."""
    t0 = pd.Timestamp(start) - pd.Timedelta(days=history_days)
    cols = list(dict.fromkeys(["region", "ts_utc", "ts_local", "demand_mwh"] + gf.CAL + gf.LEVEL
                              + ["years_since_2019"] + gf.WEATHER))
    sdf = (spark.table("workspace.gridforecast_gold.features_hourly").select(*cols)
             .where(f"region = '{region}' AND ts_utc >= '{t0}' AND ts_utc < '{pd.Timestamp(end)}'")
             .join(spark.table("workspace.gridforecast_silver.fuel_hourly")
                        .select("region", "ts_utc", "gen_solar_mwh", "gen_wind_mwh"), ["region", "ts_utc"], "left"))
    df = gf.add_demand_anchor(sdf.toPandas())
    df = gf.add_renewable_features(df)
    return df.sort_values("ts_utc").reset_index(drop=True)


def _demand_lags(dem):
    prev = dem.shift(24).rolling(24, min_periods=18)
    return pd.DataFrame({"demand_lag_24": dem.shift(24), "demand_lag_48": dem.shift(48),
                         "demand_lag_168": dem.shift(168),
                         "demand_mean_prev_day": prev.mean(), "demand_max_prev_day": prev.max()})


def run_scenario(frame, start, end, demand_model, ren_model,
                 temp_delta=0.0, extra_load_mw=0.0, solar_factor=1.0, wind_factor=1.0):
    """Simulate [start, end) day by day. Demand inside the window is always simulated, never copied from actuals."""
    df = frame.copy()
    win = ((df.ts_utc >= pd.Timestamp(start)) & (df.ts_utc < pd.Timestamp(end))).values
    for c in TEMP_COLS:
        df.loc[win, c] = df.loc[win, c] + temp_delta
    df = gf.recompute_temperature_features(df).reset_index(drop=True)      # same path for baseline and scenario
    win = ((df.ts_utc >= pd.Timestamp(start)) & (df.ts_utc < pd.Timestamp(end))).values

    dem = df.demand_mwh.copy()
    dem[win] = np.nan
    pred = pd.Series(np.nan, index=df.index)
    idx = np.where(win)[0]
    for i in range(0, len(idx), 24):                                       # one day at a time
        block = idx[i:i + 24]
        X = df.loc[block].copy()
        X[gf.LEVEL] = _demand_lags(dem).loc[block, gf.LEVEL].values
        for c in gf.LEVEL:
            X[f"{c}_rel"] = X[c] / X["anchor"]
        p = np.asarray(demand_model.predict(gf.as_model_input(X, DEMAND_INPUT_COLS)))
        pred[block] = p
        dem[block] = p                                                     # tomorrow's "yesterday"

    R = df[win]
    rp = ren_model.predict(gf.as_model_input(R, REN_INPUT_COLS))
    res = pd.DataFrame({"ts_utc": R.ts_utc.values, "ts_local": R.ts_local.values,
                        "temperature_f": R.temperature_2m.values, "demand_actual": R.demand_mwh.values,
                        "demand_model": pred[win].values,
                        "solar": rp["solar_mwh"].values * solar_factor,
                        "wind": rp["wind_mwh"].values * wind_factor})
    res["demand"] = res.demand_model + extra_load_mw
    res["net_load"] = res.demand - res.solar - res.wind
    return res


def add_stress(res, refs):
    """Stress score (level + ramp, 0-100) using the Stage 6 reference levels for the same dates."""
    r = res.copy()
    r["date"] = pd.to_datetime(r.ts_local).dt.normalize()
    r = r.merge(refs[["date", "ref_level", "ref_ramp"]], on="date", how="left")
    r["ramp3"] = r.net_load - r.net_load.shift(3)
    r["score"] = (lin(r.net_load / r.ref_level, 0.80, 1.10, 60)
                  + lin(r.ramp3 / r.ref_ramp, 0.50, 1.10, 25)) * 100 / 85
    r["label"] = label(r.score.fillna(0))
    return r

def estimate_heat_sensitivity(spark, region, years=2):
    """MW of extra daily peak demand per extra °F, measured on hot weekdays in the last `years` years.
    Returns (slope_mw_per_f, hottest_temperature_in_training_data, number_of_days_used)."""
    d = spark.sql(f"""
        SELECT date_local, MAX(demand_mwh) AS peak, MAX(temperature_2m) AS tmax,
               MAX(is_weekend) AS weekend, MAX(is_holiday) AS holiday
        FROM workspace.gridforecast_gold.features_hourly
        WHERE region = '{region}' AND target_ok AND ts_utc >= add_months(current_date(), -{12 * years})
        GROUP BY date_local""").toPandas().dropna()
    d = d[(d.weekend == 0) & (d.holiday == 0)]
    hot = d[d.tmax >= d.tmax.quantile(0.85)]
    slope = float(np.polyfit(hot.tmax, hot.peak, 1)[0])
    tmax_train = float(spark.sql(f"""SELECT MAX(temperature_2m) FROM workspace.gridforecast_gold.features_hourly
                                     WHERE region = '{region}'""").first()[0])
    return slope, tmax_train, len(hot)


def run_scenario(frame, start, end, demand_model, ren_model,
                 temp_delta=0.0, extra_load_mw=0.0, solar_factor=1.0, wind_factor=1.0,
                 heat_slope_mw_per_f=None, train_max_temp=None):
    """Simulate [start, end) day by day. Demand inside the window is always simulated, never copied from actuals.
    If heat_slope_mw_per_f and train_max_temp are given, heat beyond the training range is added with that slope."""
    df = frame.copy()
    win = ((df.ts_utc >= pd.Timestamp(start)) & (df.ts_utc < pd.Timestamp(end))).values
    t_base = df.loc[win, "temperature_2m"].values.copy()
    for c in TEMP_COLS:
        df.loc[win, c] = df.loc[win, c] + temp_delta
    df = gf.recompute_temperature_features(df).reset_index(drop=True)      # same path for baseline and scenario
    win = ((df.ts_utc >= pd.Timestamp(start)) & (df.ts_utc < pd.Timestamp(end))).values
    t_scen = df.loc[win, "temperature_2m"].values

    dem = df.demand_mwh.copy()
    dem[win] = np.nan
    pred = pd.Series(np.nan, index=df.index)
    idx = np.where(win)[0]
    for i in range(0, len(idx), 24):                                       # one day at a time
        block = idx[i:i + 24]
        X = df.loc[block].copy()
        X[gf.LEVEL] = _demand_lags(dem).loc[block, gf.LEVEL].values
        for c in gf.LEVEL:
            X[f"{c}_rel"] = X[c] / X["anchor"]
        p = np.asarray(demand_model.predict(gf.as_model_input(X, DEMAND_INPUT_COLS)))
        pred[block] = p
        dem[block] = p                                                     # tomorrow's "yesterday"

    if heat_slope_mw_per_f is not None and train_max_temp is not None:
        heat_adj = heat_slope_mw_per_f * (np.maximum(t_scen, train_max_temp) - np.maximum(t_base, train_max_temp))
    else:
        heat_adj = np.zeros(len(t_scen))

    R = df[win]
    rp = ren_model.predict(gf.as_model_input(R, REN_INPUT_COLS))
    res = pd.DataFrame({"ts_utc": R.ts_utc.values, "ts_local": R.ts_local.values,
                        "temperature_f": t_scen, "demand_actual": R.demand_mwh.values,
                        "demand_model": pred[win].values, "heat_adjustment": heat_adj,
                        "solar": rp["solar_mwh"].values * solar_factor,
                        "wind": rp["wind_mwh"].values * wind_factor})
    res["demand"] = res.demand_model + res.heat_adjustment + extra_load_mw
    res["net_load"] = res.demand - res.solar - res.wind
    return res


def summarize(r):
    top = r.loc[r.score.idxmax()]
    return {"peak_demand_gw": r.demand.max() / 1000, "peak_net_load_gw": r.net_load.max() / 1000,
            "max_stress": top.score, "max_label": top.label,
            "hours_high_or_worse": int((r.score >= 60).sum())}