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
    
def current_grid_state(spark, region):
    """Today's grid: average demand over the last 365 days, the latest trend value, and solar/wind capacity
    (highest hourly output in the last 365 days)."""
    d = spark.sql(f"""
        SELECT AVG(demand_mwh) AS level, MAX(years_since_2019) AS yrs
        FROM workspace.gridforecast_gold.features_hourly
        WHERE region = '{region}' AND target_ok AND ts_utc >= (
            SELECT MAX(ts_utc) - INTERVAL 365 DAYS FROM workspace.gridforecast_gold.features_hourly
            WHERE region = '{region}' AND target_ok)""").first()
    g = spark.sql(f"""
        SELECT MAX(gen_solar_mwh) AS solar_cap, MAX(gen_wind_mwh) AS wind_cap
        FROM workspace.gridforecast_silver.fuel_hourly
        WHERE region = '{region}' AND ts_utc >= (
            SELECT MAX(ts_utc) - INTERVAL 365 DAYS FROM workspace.gridforecast_silver.fuel_hourly
            WHERE region = '{region}')""").first()
    return {"level": float(d.level), "years_since_2019": float(d.yrs),
            "solar_cap": float(g.solar_cap or 0), "wind_cap": float(g.wind_cap or 0)}


def weather_year_frame(spark, region, year, state, first_month=6, last_month=8):
    """A past summer's weather and calendar, placed on today's grid (demand level and solar/wind capacity)."""
    start = pd.Timestamp(f"{year}-{first_month:02d}-01")
    end = pd.Timestamp(f"{year}-{last_month:02d}-01") + pd.offsets.MonthBegin(1)
    f = load_frame(spark, region, start, end)
    win = (f.ts_utc >= start) & (f.ts_utc < end)
    prev_year = f[(f.ts_utc < start) & (f.ts_utc >= start - pd.Timedelta(days=365))]

    ratio = state["level"] / prev_year.demand_mwh.mean()
    f.loc[~win, "demand_mwh"] = f.loc[~win, "demand_mwh"] * ratio        # history at today's level (feeds the lags)
    f["anchor"] = state["level"]                                          # v3 regions: today's 365-day average
    f.loc[win, "years_since_2019"] = state["years_since_2019"]            # v1 regions: today's trend value
    for src in ("solar", "wind"):
        old = prev_year[f"gen_{src}_mwh"].max()
        if old and old > 0 and state[f"{src}_cap"] > 0:
            f.loc[win, f"{src}_cap"] = f.loc[win, f"{src}_cap"] * state[f"{src}_cap"] / old
    f = f[f.ts_utc >= start - pd.Timedelta(days=70)].reset_index(drop=True)
    return f, start, end

def run_many(jobs, demand_model, ren_model):
    """Simulate many windows together (no input changes), with ONE demand-model call per day-step for all
    of them. jobs: list of (key, frame, start, end). Returns {key: results DataFrame}."""
    prep = []
    for key, frame, start, end in jobs:
        df = gf.recompute_temperature_features(frame.copy()).reset_index(drop=True)
        win = ((df.ts_utc >= pd.Timestamp(start)) & (df.ts_utc < pd.Timestamp(end))).values
        dem = df.demand_mwh.copy()
        dem[win] = np.nan
        prep.append({"key": key, "df": df, "win": win, "idx": np.where(win)[0], "dem": dem,
                     "pred": pd.Series(np.nan, index=df.index)})

    n_steps = max(int(np.ceil(len(p["idx"]) / 24)) for p in prep)
    for step in range(n_steps):                                            # one day at a time, all jobs together
        Xs, owners = [], []
        for j, p in enumerate(prep):
            block = p["idx"][step * 24:(step + 1) * 24]
            if len(block) == 0:
                continue
            X = p["df"].loc[block].copy()
            X[gf.LEVEL] = _demand_lags(p["dem"]).loc[block, gf.LEVEL].values
            for c in gf.LEVEL:
                X[f"{c}_rel"] = X[c] / X["anchor"]
            Xs.append(X)
            owners.append((j, block))
        preds = np.asarray(demand_model.predict(gf.as_model_input(pd.concat(Xs), DEMAND_INPUT_COLS)))
        pos = 0
        for j, block in owners:
            p = preds[pos:pos + len(block)]
            pos += len(block)
            prep[j]["pred"][block] = p
            prep[j]["dem"][block] = p

    windows = [p["df"][p["win"]] for p in prep]                             # renewables: one call for everything
    rp = ren_model.predict(gf.as_model_input(pd.concat(windows), REN_INPUT_COLS))
    out, pos = {}, 0
    for p, R in zip(prep, windows):
        n = len(R)
        res = pd.DataFrame({"ts_utc": R.ts_utc.values, "ts_local": R.ts_local.values,
                            "temperature_f": R.temperature_2m.values, "demand_actual": R.demand_mwh.values,
                            "demand_model": p["pred"][p["win"]].values, "heat_adjustment": 0.0,
                            "solar": rp["solar_mwh"].values[pos:pos + n], "wind": rp["wind_mwh"].values[pos:pos + n]})
        res["demand"] = res.demand_model
        res["net_load"] = res.demand - res.solar - res.wind
        out[p["key"]] = res
        pos += n
    return out