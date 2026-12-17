import re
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
    f"{S}.grid_hourly": "Hourly actual demand (demand_mwh) and the operator's official day-ahead forecast "
        "(forecast_mwh) per region since 2019, timestamps in UTC.",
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
            live = _fmt(df) if not df.empty else "No live scored hours yet."
        except Exception:
            live = "No live scored hours yet."
        return f"Live monitoring:\n{live}\n\n{BACKTEST}"

    @tool
    def get_data_health() -> str:
        """Data freshness and gaps: delay in hours for demand, fuel mix and observed weather per region,
        missing demand hours in the last 7 days, and when the last check ran."""
        try:
            return _fmt(run_sql(f"SELECT * FROM {G}.monitoring_health ORDER BY region"))
        except Exception as e:
            return f"Error: {e}"

    return [describe_tables, query_data, get_tomorrow_outlook, get_hourly_forecast, get_accuracy, get_data_health]