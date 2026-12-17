"""GridForecast app: connection check (replaced by the full app in the next step)."""
import os
import sys
import time

import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from gridforecast import sqlio

st.set_page_config(page_title="GridForecast", layout="wide")
st.title("GridForecast: connection check")


@st.cache_resource
def get_run_sql():
    return sqlio.make_run_sql()


try:
    t0 = time.time()
    df = get_run_sql()("SELECT * FROM workspace.gridforecast_gold.forecast_daily_latest ORDER BY region")
    st.success(f"1. SQL warehouse OK ({time.time() - t0:.1f}s)")
    st.dataframe(df)
except Exception as e:
    st.error(f"1. SQL warehouse failed: {e}")

if st.button("2. Load champion models"):
    try:
        import mlflow
        mlflow.set_registry_uri("databricks-uc")
        t0 = time.time()
        mlflow.pyfunc.load_model("models:/workspace.gridforecast_models.demand@champion")
        mlflow.pyfunc.load_model("models:/workspace.gridforecast_models.renewables@champion")
        st.success(f"2. Models OK ({time.time() - t0:.1f}s)")
    except Exception as e:
        st.error(f"2. Models failed: {e}")

if st.button("3. Ask the LLM"):
    try:
        from databricks_langchain import ChatDatabricks
        llm = ChatDatabricks(endpoint=os.getenv("LLM_ENDPOINT", "databricks-gpt-oss-120b"), max_tokens=300)
        reply = llm.invoke("In one sentence, what is net load on a power grid?")
        st.success(f"3. LLM OK: {str(reply.content)[:400]}")
    except Exception as e:
        st.error(f"3. LLM failed: {e}")