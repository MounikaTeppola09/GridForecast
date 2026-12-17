"""Tools for the GridForecast AI agents.

Every tool reads data through run_sql(query) -> pandas DataFrame.
In notebooks run_sql uses Spark; in the Databricks App it uses a SQL warehouse.
"""
import re
import numpy as np
import pandas as pd
from langchain_core.tools import tool

MAX_ROWS = 200
G = "workspace.gridforecast_gold"
S = "workspace.gridforecast_silver"

REGION_NAMES = {
    "ERCO": "ERCOT (Texas)",
    "PJM": "PJM (Mid-Atlantic and parts of the Midwest)",
    "CISO": "CAISO (California)",
    "MISO": "MISO (Midcontinent)",
    "NYIS": "NYISO (New York)",
    "ISNE": "ISO New England",
    "SWPP": "SPP (Southwest Power Pool, central plains)",
    "BPAT": "Bonneville Power Administration (Pacific Northwest)",
}
ALIASES = {"ERCOT": "ERCO", "TEXAS": "ERCO", "CAISO": "CISO", "CALIFORNIA": "CISO", "NYISO": "NYIS",
           "NEW YORK": "NYIS", "ISO-NE": "ISNE", "ISONE": "ISNE", "NEW ENGLAND": "ISNE", "SPP": "SWPP",
           "BPA": "BPAT", "BONNEVILLE": "BPAT", "PACIFIC NORTHWEST": "BPAT", "MIDCONTINENT": "MISO"}

TABLE_GUIDE = {
    f"{G}.forecast_daily_latest": "Tomorrow's outlook, one row per region (latest daily run): peak demand GW, "
        "90% range, official peak (only when the operator has published at least 20 hours), peak net load GW, "
        "max stress score 0-100 and label, stressiest local hour and its main driver (level, ramp or unc).",
    f"{G}.forecast_latest": "Hourly forecast from the latest run, from the last known hour to the end of tomorrow. "
        "Demand values are MWh per hour (equal to average MW). pred_final is the forecast, lower_X/upper_X are "
        "X% ranges, solar/wind are expected output, net_pred = demand minus solar and wind, stress_score 0-100.",
    f"{G}.forecast_log": "Every hourly forecast from every daily run (run_at = when it was made).",
    f"{G}.forecast_errors": "Past forecasts scored against actual demand (earliest run per hour). "
        "Use only rows where target_ok is true for accuracy.",
    f"{G}.monitoring_report": "Accuracy over the last 7 and 30 days per region: MAPE of ours vs official, "
        "bias and range coverage. Column names contain %, so quote them with backticks, e.g. `ours_mape_%`.",
    f"{G}.monitoring_health": "Data freshness per region: hours of delay for demand, fuel mix and observed "
        "weather, and missing demand hours in the last 7 days.",
    f"{S}.grid_hourly": "RAW hourly actual demand (demand_mwh) and the operator's official day-ahead forecast "
        "(forecast_mwh) per region since 2019. Contains a few known bad data points: do not use it for demand "
        "records, peaks or trends.",
    f"{G}.demand_hourly_clean": "CLEANED hourly actual demand per region (region, ts_utc, ts_local, demand_mwh) "
        "with bad data and single-hour spikes removed. Use this for demand records, peaks, averages and trends.",
    f"{G}.features_hourly": "Model input table: hourly demand with ts_local, calendar and weather features per region.",
    f"{S}.fuel_hourly": "Hourly generation by fuel per region (gen_solar_mwh, gen_wind_mwh, ...), UTC.",
    f"{S}.weather_region_hourly": "Hourly observed weather averaged over each region's cities, UTC.",
    f"{G}.grid_stress_daily_history": "Historical daily grid stress scores per region (used to find past stress events).",
    f"{G}.scenario_results": "Saved what-if scenario results from Stage 7.",
    f"{G}.summer_outlook_summary": "Summer 2027 outlook per region from 40+ weather years: expected High-stress "
        "days and chance of a Critical day.",
}

BACKTEST = ("Historical honest test (2025-26, reliable regions, day-ahead weather forecasts as input): "
            "GridForecast MAPE 2.43% vs official operator forecast 2.56%; 90% ranges covered 89.7-92.2% of hours. "
            "Operators are better on daily peaks (1.96% vs 2.32%). PJM: 2.56% vs 3.48%, MISO: 2.02% vs 2.42%.")


def _fmt(df, max_rows=MAX_ROWS):
    if df is None or df.empty:
        return "No rows."
    note = ""
    if len(df) > max_rows:
        note = f"\n(showing first {max_rows} of {len(df)} rows)"
        df = df.head(max_rows)
    return df.to_csv(index=False, float_format="%.2f") + note


def norm_region(r):
    r = (r or "").strip().upper()
    r = ALIASES.get(r, r)
    if r not in REGION_NAMES:
        raise ValueError(f"Unknown region '{r}'. Use one of: {', '.join(REGION_NAMES)}")
    return r


def make_tools(run_sql):
    cache = {}

    @tool
    def describe_tables() -> str:
        """List the GridForecast tables, what each contains, and their columns, plus the region codes.
        Call this before writing SQL with query_data."""
        if "guide" not in cache:
            parts = ["Regions: " + "; ".join(f"{k} = {v}" for k, v in REGION_NAMES.items()),
                     "All ts_utc columns are UTC; ts_local is the region's local time."]
            for t, desc in TABLE_GUIDE.items():
                try:
                    cols = ", ".join(run_sql(f"SELECT * FROM {t} LIMIT 0").columns)
                except Exception:
                    cols = "(table not available)"
                parts.append(f"{t}\n  {desc}\n  columns: {cols}")
            cache["guide"] = "\n\n".join(parts)
        return cache["guide"]

    @tool
    def query_data(sql: str) -> str:
        """Run ONE read-only Databricks SQL SELECT on the GridForecast tables and get CSV back (max 200 rows).
        Use full table names like workspace.gridforecast_gold.forecast_latest. Aggregate in SQL when possible."""
        s = sql.strip().rstrip(";").strip()
        if ";" in s:
            return "Error: only one statement is allowed."
        if not re.match(r"(?is)^(select|with)\b", s):
            return "Error: only SELECT (or WITH ... SELECT) queries are allowed."
        if re.search(r"(?i)\b(insert|update|delete|merge|drop|create|alter|truncate|grant|revoke|copy)\b", s):
            return "Error: the query must be read-only."
        ctes = {c.lower() for c in re.findall(r"(?i)\b(\w+)\s+as\s*\(", s)}
        for t in re.findall(r"(?i)\b(?:from|join)\s+([\w.`]+)", s):
            name = t.replace("`", "").lower()
            if name not in ctes and not name.startswith("workspace.gridforecast_"):
                return f"Error: table '{t}' is not allowed. Use workspace.gridforecast_* tables only."
        if not re.search(r"(?i)\blimit\s+\d+\s*$", s):
            s = f"{s}\nLIMIT {MAX_ROWS + 1}"
        try:
            return _fmt(run_sql(s))
        except Exception as e:
            return f"SQL error: {str(e)[:600]}"

    @tool
    def get_tomorrow_outlook(region: str = "all") -> str:
        """Tomorrow's outlook per region: peak demand with 90% range, official peak, peak net load,
        max stress score and label, stressiest hour and driver. region: a code like ERCO or 'all'."""
        try:
            where = "" if region.lower() == "all" else f"WHERE region = '{norm_region(region)}'"
            df = run_sql(f"SELECT * FROM {G}.forecast_daily_latest {where} ORDER BY region")
            run = run_sql(f"SELECT MAX(run_at) AS run_at FROM {G}.forecast_latest").iloc[0, 0]
            df.insert(1, "region_name", df.region.map(REGION_NAMES))
            return f"Forecast run at {run} UTC. Stress labels: <40 Normal, 40-59 Elevated, 60-79 High, 80+ Critical.\n" \
                   + _fmt(df)
        except Exception as e:
            return f"Error: {e}"

    @tool
    def get_hourly_forecast(region: str, hours: int = 36) -> str:
        """Hourly forecast for one region from the latest run: local time, forecast demand (MW) with 90% range,
        official forecast, solar, wind, net load and stress. hours: how many hours ahead (max 60)."""
        try:
            r = norm_region(region)
            df = run_sql(f"""SELECT ts_local, ROUND(pred_final) AS demand_mw, ROUND(lower_90) AS low90_mw,
                                    ROUND(upper_90) AS high90_mw, ROUND(official_forecast_mwh) AS official_mw,
                                    ROUND(solar) AS solar_mw, ROUND(wind) AS wind_mw, ROUND(net_pred) AS net_load_mw,
                                    ROUND(stress_score) AS stress, stress_label, main_driver
                             FROM {G}.forecast_latest WHERE region = '{r}'
                             ORDER BY ts_utc LIMIT {min(int(hours), 60)}""")
            return f"{REGION_NAMES[r]}, local time:\n" + _fmt(df)
        except Exception as e:
            return f"Error: {e}"

    @tool
    def get_accuracy(region: str = "all") -> str:
        """How accurate GridForecast has been: live accuracy over the last 7 and 30 days (ours vs official,
        bias, range coverage) plus the historical backtest result. region: a code like PJM or 'all'."""
        try:
            where = "" if region.lower() == "all" else f"WHERE region = '{norm_region(region)}'"
            df = run_sql(f"SELECT * FROM {G}.monitoring_report {where} ORDER BY window_days, region")
        except Exception:
            df = pd.DataFrame()
        if df.empty:
            live = "No live scored hours yet."
        elif df.hours.max() < 72:
            live = (f"Live monitoring started recently: at most {int(df.hours.max())} scored hours per region, "
                    "too few to judge accuracy. Do not quote these live numbers; use the backtest instead.")
        else:
            df["enough_data"] = df.hours >= 72
            live = "Rows with enough_data = False have too few hours to judge.\n" + _fmt(df)
        return f"Live monitoring:\n{live}\n\n{BACKTEST}"

    @tool
    def get_data_health() -> str:
        """Data freshness and gaps: delay in hours for demand, fuel mix and observed weather per region,
        missing demand hours in the last 7 days, and when the last check ran."""
        try:
            return _fmt(run_sql(f"SELECT * FROM {G}.monitoring_health ORDER BY region"))
        except Exception as e:
            return f"Error: {e}"

    @tool
    def find_peak_weeks(region: str, season: str = "summer", year: int = 0) -> str:
        """Find the highest-demand 7-day periods for a region in a season (summer, winter, spring or fall)
        of a given year (0 = most recent season with complete data; winter 2026 = Dec 2025 to Feb 2026).
        Use it to pick a real period to replay in run_what_if. Returns the top 3 non-overlapping weeks
        with their local start date, average daily peak and highest peak in GW."""
        try:
            r = norm_region(region)
            months = {"summer": (6, 7, 8), "winter": (12, 1, 2), "spring": (3, 4, 5), "fall": (9, 10, 11)}[season.lower()]
            d = run_sql(f"""SELECT DATE(ts_local) AS day, MAX(demand_mwh) / 1000 AS peak_gw
                            FROM {G}.demand_hourly_clean
                            WHERE region = '{r}' AND MONTH(ts_local) IN {months}
                            GROUP BY DATE(ts_local)""")
            d["day"] = pd.to_datetime(d.day)
            d["season_year"] = d.day.dt.year + ((season.lower() == "winter") & (d.day.dt.month == 12)).astype(int)
            counts = d.groupby("season_year").size()
            year = int(counts[counts >= 80].index.max()) if int(year) == 0 else int(year)
            d = d[d.season_year == year].set_index("day").sort_index()[["peak_gw"]].asfreq("D")
            roll = d.peak_gw.rolling(7, min_periods=6).mean().dropna()
            picks = []
            while len(picks) < 3 and not roll.empty:
                end = roll.idxmax()
                start = end - pd.Timedelta(days=6)
                picks.append({"start_date": start.date(), "avg_daily_peak_gw": roll.max(),
                              "highest_peak_gw": d.peak_gw[start:end].max()})
                roll = roll[(roll.index < start - pd.Timedelta(days=6)) | (roll.index > end + pd.Timedelta(days=6))]
            return f"{REGION_NAMES[r]}, {season} {year}:\n" + _fmt(pd.DataFrame(picks))
        except Exception as e:
            return f"Error: {str(e)[:600]}"

    return [describe_tables, query_data, get_tomorrow_outlook, get_hourly_forecast, get_accuracy,
            get_data_health, find_peak_weeks]


# ---------------- What-if scenarios ----------------

REGION_TZ = {"ERCO": "America/Chicago", "PJM": "America/New_York", "CISO": "America/Los_Angeles",
             "MISO": "America/Chicago", "NYIS": "America/New_York", "ISNE": "America/New_York",
             "SWPP": "America/Chicago", "BPAT": "America/Los_Angeles"}
HEAT_SLOPE_GW_PER_F = {"ERCO": 1.04, "PJM": 2.26, "CISO": 0.91, "MISO": 1.73,
                       "NYIS": 0.58, "ISNE": 0.46, "SWPP": 0.69, "BPAT": 0.10}     # Stage 7 estimates
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}


def stress_label(x):
    return "Critical" if x >= 80 else "High" if x >= 60 else "Elevated" if x >= 40 else "Normal"


def make_whatif_tool(run_sql, sc, load_frame_fn, demand_model, ren_model):
    ctx = {}

    def context(r):
        if r not in ctx:
            refs = run_sql(f"""SELECT season, ref_level, ref_ramp, date FROM {G}.stress_reference_levels
                               WHERE region = '{r}' AND ref_level IS NOT NULL AND ref_ramp IS NOT NULL""")
            refs = refs.sort_values("date").groupby("season")[["ref_level", "ref_ramp"]].last()
            width = run_sql(f"""SELECT PERCENTILE_APPROX((upper_90 - lower_90) / pred_C, 0.5) AS w
                                FROM {G}.forecast_final WHERE region = '{r}' AND YEAR(ts_utc) = 2025""").iloc[0, 0]
            tmax = run_sql(f"SELECT MAX(temperature_2m) AS t FROM {G}.features_hourly WHERE region = '{r}'").iloc[0, 0]
            last_wx = run_sql(f"SELECT MAX(ts_utc) AS t FROM {S}.weather_region_hourly WHERE region = '{r}'").iloc[0, 0]
            ctx[r] = (refs, float(width), float(tmax), pd.Timestamp(last_wx))
        return ctx[r]

    def add_stress(res, refs, width):
        d = res.copy()
        d["season"] = pd.to_datetime(d.ts_local).dt.month.map(SEASON)
        d = d.join(refs, on="season")
        net_upper = d.net_load + d.demand * width / 2
        ramp3 = d.net_load - d.net_load.shift(3)
        level = pd.Series(np.asarray(sc.lin(net_upper / d.ref_level, 0.80, 1.10, 60), dtype=float), index=d.index)
        ramp = pd.Series(np.asarray(sc.lin(ramp3 / d.ref_ramp, 0.50, 1.10, 25), dtype=float), index=d.index)
        d["stress"] = level.fillna(0) + ramp.fillna(0)
        d["date"] = pd.to_datetime(d.ts_local).dt.date
        return d

    def summary(d):
        return {"peak demand (GW)": d.demand.max() / 1000,
                "peak net load (GW)": d.net_load.max() / 1000,
                "max stress": d.stress.max(),
                "max stress label": stress_label(d.stress.max()),
                "hours High or worse": int((d.stress >= 60).sum()),
                "hours Critical": int((d.stress >= 80).sum())}

    @tool
    def run_what_if(region: str, start_date: str, days: int = 7, temp_change_f: float = 0.0,
                    extra_load_gw: float = 0.0, solar_factor: float = 1.0, wind_factor: float = 1.0) -> str:
        """Simulate a what-if scenario by replaying a real past period with changes, compared with the unchanged
        baseline. temp_change_f: degrees F added to every hour (e.g. 5 = hotter, -8 = colder).
        extra_load_gw: constant extra demand such as new data centers. solar_factor / wind_factor: 1.0 = unchanged,
        0.5 = half the output, 0.3 = a 70% drop. start_date: YYYY-MM-DD (local date) between 2020-01-01 and about
        3 days ago. days: 1 to 14. Returns peak demand, peak net load and grid stress, baseline vs scenario."""
        try:
            r = norm_region(region)
            days = int(min(max(int(days), 1), 14))
            temp_change_f = float(min(max(temp_change_f, -20), 20))
            extra_load_gw = float(min(max(extra_load_gw, 0), 50))
            solar_factor = float(min(max(solar_factor, 0), 3))
            wind_factor = float(min(max(wind_factor, 0), 3))
            refs, width, tmax, last_wx = context(r)
            start = pd.Timestamp(start_date).tz_localize(REGION_TZ[r]).tz_convert("UTC").tz_localize(None)
            end = start + pd.Timedelta(days=days)
            if start < pd.Timestamp("2020-01-01") or end > last_wx:
                return f"Error: the period must be between 2020-01-01 and {last_wx.date()} (observed weather needed)."

            frame = load_frame_fn(r, start, end)
            heat = dict(heat_slope_mw_per_f=HEAT_SLOPE_GW_PER_F[r] * 1000, train_max_temp=tmax)
            base = sc.run_scenario(frame.copy(), start, end, demand_model, ren_model, **heat)
            scen = sc.run_scenario(frame.copy(), start, end, demand_model, ren_model,
                                   temp_delta=temp_change_f, extra_load_mw=extra_load_gw * 1000,
                                   solar_factor=solar_factor, wind_factor=wind_factor, **heat)
            b, s = add_stress(base, refs, width), add_stress(scen, refs, width)

            comp = pd.DataFrame({"baseline": summary(b), "scenario": summary(s)})
            daily = pd.DataFrame({
                "peak_demand_base_gw": b.groupby("date").demand.max() / 1000,
                "peak_demand_scen_gw": s.groupby("date").demand.max() / 1000,
                "max_stress_base": b.groupby("date").stress.max().round(),
                "max_stress_scen": s.groupby("date").stress.max().round()}).reset_index()
            actual = base.demand_actual.max() / 1000 if "demand_actual" in base else float("nan")

            return (f"What-if for {REGION_NAMES[r]}, {start_date} for {days} days. Changes: temperature "
                    f"{temp_change_f:+.0f} F, extra load {extra_load_gw:.1f} GW, solar x{solar_factor:.2f}, "
                    f"wind x{wind_factor:.2f}.\nActual peak demand in that period: {actual:.1f} GW.\n\n"
                    f"{comp.to_string(float_format=lambda v: f'{v:.1f}')}\n\nBy day:\n{_fmt(daily)}\n"
                    f"Notes: stress labels <40 Normal, 40-59 Elevated, 60-79 High, 80+ Critical. Heat above the "
                    f"hottest recorded temperature ({tmax:.0f} F) adds {HEAT_SLOPE_GW_PER_F[r]} GW per F. "
                    f"PJM and MISO peaks may be understated in extreme heat (model limitation).")
        except Exception as e:
            return f"Error: {str(e)[:600]}"

    return run_what_if