"""Data access without Spark (for the Databricks App): SQL warehouse queries and the what-if input frame."""
import os
import pandas as pd
from databricks import sql
from databricks.sdk.core import Config

from . import features as gf

G = "workspace.gridforecast_gold"
S = "workspace.gridforecast_silver"


def warehouse_id():
    """Warehouse from the app's environment, otherwise the first warehouse in the workspace."""
    wid = os.getenv("DATABRICKS_WAREHOUSE_ID")
    if wid:
        return wid
    from databricks.sdk import WorkspaceClient
    return list(WorkspaceClient().warehouses.list())[0].id


def make_run_sql(wid=None):
    """Return run_sql(query) -> pandas DataFrame using a SQL warehouse (reconnects once on failure)."""
    cfg = Config()
    wid = wid or warehouse_id()
    state = {}

    def connect():
        return sql.connect(server_hostname=cfg.host.replace("https://", ""),
                           http_path=f"/sql/1.0/warehouses/{wid}",
                           credentials_provider=lambda: cfg.authenticate)

    def run_sql(query):
        for attempt in range(2):
            try:
                if "conn" not in state:
                    state["conn"] = connect()
                with state["conn"].cursor() as cur:
                    cur.execute(query)
                    df = cur.fetchall_arrow().to_pandas()
                break
            except Exception:
                state.pop("conn", None)
                if attempt:
                    raise
        for c in df.columns:                       # timestamps as naive UTC, same as Spark in our notebooks
            if isinstance(df[c].dtype, pd.DatetimeTZDtype):
                df[c] = df[c].dt.tz_convert("UTC").dt.tz_localize(None)
        return df

    return run_sql


def load_frame_sql(run_sql, region, start, end, history_days=400):
    """Same output as scenarios.load_frame, built through run_sql instead of Spark."""
    lo = pd.Timestamp(start) - pd.Timedelta(days=history_days)
    df = run_sql(f"""SELECT f.*, u.gen_solar_mwh, u.gen_wind_mwh
                     FROM {G}.features_hourly f
                     LEFT JOIN {S}.fuel_hourly u ON u.region = f.region AND u.ts_utc = f.ts_utc
                     WHERE f.region = '{region}' AND f.ts_utc >= '{lo}' AND f.ts_utc < '{pd.Timestamp(end)}'
                     ORDER BY f.ts_utc""")
    df = gf.add_demand_anchor(df)
    df = gf.add_renewable_features(df)
    return df.sort_values("ts_utc").reset_index(drop=True)