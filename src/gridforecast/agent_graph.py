"""GridForecast multi-agent system built with LangGraph.

router -> specialists (parallel) -> writer -> fact checker (retry once) -> answer
"""
import json
import re
from typing import Annotated, TypedDict

import numpy as np
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send

RULES = ("Use only numbers that appear in tool results; never invent or derive records, causes or mechanisms "
         "that the tools did not state. Describe periods exactly as the tools do (for example 'the highest-demand "
         "week of summer 2026', not 'the hottest week on record'). Give power in GW with one decimal.")

GLOSSARY = """GridForecast is an AI forecasting and risk platform for 8 US grid regions: ERCO (ERCOT, Texas),
PJM (Mid-Atlantic), CISO (CAISO, California), MISO (Midcontinent), NYIS (NYISO, New York), ISNE (ISO New England),
SWPP (SPP, central plains), BPAT (Bonneville, Pacific Northwest).
Demand forecasts come from one LightGBM model per region trained on hourly EIA grid data since 2019 and Open-Meteo
weather, with bias correction and calibrated ranges (50, 80, 90 and 98 percent). Solar and wind output are forecast
as capacity factors. Net load = demand minus solar and wind: what other power plants must supply.
Stress score (0 to 100) = level points (how close the upper range of net load is to the region's seasonal high,
up to 60) + ramp points (how fast net load rises over 3 hours, up to 25) + uncertainty points (ranges wider than
usual, up to 15). Labels: below 40 Normal, 40 to 59 Elevated, 60 to 79 High, 80 and above Critical.
What-if scenarios replay a real past period with changes (temperature, extra load, solar or wind output) and
compare it with the unchanged baseline. A new forecast is produced every morning by a scheduled pipeline."""

SPECIALISTS = {
    "forecaster": dict(
        when="Tomorrow or the next hours: expected demand, peaks, ranges, solar, wind, net load, stress.",
        tools=["get_tomorrow_outlook", "get_hourly_forecast"],
        prompt="You are the forecaster. Use get_tomorrow_outlook for daily summaries and get_hourly_forecast "
               "for hour-by-hour questions. Always report the forecast run time."),
    "scenario": dict(
        when="What-if questions: hotter or colder weather, new load such as data centers, less solar or wind.",
        tools=["find_peak_weeks", "run_what_if"],
        prompt="You are the scenario simulator. If no period is given, call find_peak_weeks for the region and the "
               "season that fits the question (summer for heat or cooling load, winter for cold) and replay the top "
               "week with run_what_if. For follow-up questions reuse the region and period from the conversation. "
               "Report baseline and scenario exactly as returned, including the replayed period."),
    "monitor": dict(
        when="How accurate GridForecast is, comparison with official forecasts, data freshness, delays or gaps.",
        tools=["get_accuracy", "get_data_health"],
        prompt="You are the monitor. Use get_accuracy for accuracy questions and get_data_health for data questions."),
    "analyst": dict(
        when="Historical questions answered with SQL: records, trends, past events, comparisons of regions or years.",
        tools=["describe_tables", "query_data", "find_peak_weeks"],
        prompt="You are the data analyst. Call describe_tables once, then query_data with aggregated SQL. "
               "For actual demand records, peaks, averages or trends always use "
               "workspace.gridforecast_gold.demand_hourly_clean, never the raw silver table. "
               "If a query fails, read the error and fix the query."),
}

WRITER = ("You are the writer for GridForecast. Write the final answer to the user's question using only the "
          "specialists' findings below (and the glossary for explanations). Start with a direct one-sentence answer, "
          "then the key numbers (short bullets, or a small table when comparing), and end with a one-line caveat only "
          "if the findings contain one. Keep it under about 200 words unless the user asks for detail. "
          "For what-if results, always state which real period was replayed, with its start and end dates "
          "(for example 2026-08-20 to 2026-08-26). "
          "Do not explain causes or mechanisms that the findings do not state. Comparison words (better, worse, "
          "higher, lower, comparable) must agree with the numbers they describe; say plainly where GridForecast is "
          "worse. If the findings say there is too little data to judge, say so instead of quoting those numbers. "
          + RULES)


def text_of(msg):
    c = msg.content
    if isinstance(c, list):
        return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return c or ""


def merge(old, new):
    if new == ["__reset__"]:
        return []
    return (old or []) + (new or [])


class State(TypedDict):
    messages: Annotated[list, add_messages]
    routes: list
    findings: Annotated[list, merge]
    trace: Annotated[list, merge]
    draft: str
    check: str
    attempts: int
    unverified: list


_DATES = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?|\b\d{1,2}:\d{2}\b")
_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_ASCII = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
                        "\u2212": "-", "\u00a0": " ", "\u202f": " ", "\u2009": " "})


def clean_text(text):
    """Replace typographic hyphens, dashes and special spaces with plain ASCII."""
    return (text or "").translate(_ASCII)


def _numbers(text):
    out = []
    for m in _NUM.findall(_DATES.sub(" ", clean_text(text))):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _untraceable(draft, source):
    """Numbers in the draft that cannot be traced to the source (allowing rounding, MW and GW conversion,
    differences and percent changes)."""
    s = np.array(sorted(set(_numbers(source))))
    cands = [s, s / 1000, s * 1000]                        # every source value, in any unit
    p = s if len(s) <= 800 else np.unique(np.concatenate([s[:400], s[-400:]]))
    if len(p):                                             # differences and % changes on a capped set
        diff = np.abs(p[:, None] - p[None, :]).ravel()
        nz = p[p != 0]
        cands += [diff, diff / 1000, (np.abs(p[:, None] / nz[None, :] - 1) * 100).ravel()]
    c = np.concatenate(cands) if cands else np.array([])
    bad = []
    for x in sorted(set(_numbers(draft))):
        if x.is_integer() and (x < 10 or 1990 <= x <= 2100):
            continue
        if c.size == 0 or not np.any(np.abs(c - x) <= max(0.051, 0.0002 * x)):
            bad.append(x)
    return bad


def _history(state, n=6):
    return [m for m in state["messages"] if isinstance(m, (HumanMessage, AIMessage))][-n:]


def build_graph(llm, tools):
    by_name = {t.name: t for t in tools}
    specialists = {}
    for name, spec in SPECIALISTS.items():
        tl = [by_name[t] for t in spec["tools"] if t in by_name]
        if tl:
            specialists[name] = create_agent(llm, tl, system_prompt=spec["prompt"] + " " + RULES)

    def router(state):
        options = "\n".join(f"- {n}: {SPECIALISTS[n]['when']}" for n in specialists)
        options += "\n- general: explanations of concepts or how GridForecast works; no data needed."
        convo = "\n".join(f"{m.type}: {text_of(m)[:500]}" for m in _history(state))
        reply = text_of(llm.invoke([
            SystemMessage(content="Choose which specialists are needed to answer the user's latest message. "
                                  f"Options:\n{options}\nReply with JSON only, like {{\"routes\": [\"forecaster\"]}}. "
                                  "Use several only if the question has several parts."),
            HumanMessage(content=f"Conversation:\n{convo}")]))
        try:
            routes = json.loads(re.search(r"\{.*\}", reply, re.S).group(0))["routes"]
            routes = [r for r in routes if r in specialists or r == "general"][:3] or ["general"]
        except Exception:
            routes = ["general"]
        return {"routes": routes, "findings": ["__reset__"], "trace": ["__reset__"],
                "draft": "", "check": "", "attempts": 0, "unverified": []}

    def dispatch(state):
        sends = [Send(r, state) for r in state["routes"] if r in specialists]
        return sends or "writer"

    def make_node(name, agent):
        def node(state):
            res = agent.invoke({"messages": _history(state)})
            calls = [(c["name"], c["args"]) for m in res["messages"] if m.type == "ai" for c in (m.tool_calls or [])]
            outputs = [f"{m.name}: {str(m.content)[:6000]}" for m in res["messages"] if m.type == "tool"]
            finding = f"### {name}\n{text_of(res['messages'][-1])}\nTool results:\n" + "\n".join(outputs)
            return {"findings": [finding], "trace": [{"agent": name, "calls": calls}]}
        return node

    def writer(state):
        findings = "\n\n".join(state["findings"]) or "None: answer from the glossary without specific numbers."
        fix = (f"\n\nYour previous draft used numbers that are not in the findings: {state['check']}. "
               "Rewrite it using only numbers from the findings." if state["check"] else "")
        convo = "\n".join(f"{m.type}: {text_of(m)[:800]}" for m in _history(state))
        draft = clean_text(text_of(llm.invoke([
            SystemMessage(content=WRITER + "\n\nGlossary:\n" + GLOSSARY),
            HumanMessage(content=f"Conversation (the last user message is the question):\n{convo}\n\n"
                                 f"Findings:\n{findings}{fix}")])))
        return {"draft": draft, "attempts": state["attempts"] + 1}

    def fact_check(state):
        source = "\n".join(state["findings"]) + "\n" + GLOSSARY + "\n" + text_of(_history(state)[-1])
        bad = _untraceable(state["draft"], source)
        if bad and state["attempts"] < 2:
            return {"check": ", ".join(f"{b:g}" for b in bad[:10])}
        return {"check": "", "unverified": bad, "messages": [AIMessage(content=state["draft"])]}

    g = StateGraph(State)
    g.add_node("router", router)
    for name, agent in specialists.items():
        g.add_node(name, make_node(name, agent))
        g.add_edge(name, "writer")
    g.add_node("writer", writer)
    g.add_node("fact_check", fact_check)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", dispatch, list(specialists) + ["writer"])
    g.add_edge("writer", "fact_check")
    g.add_conditional_edges("fact_check", lambda s: "writer" if s["check"] else END, ["writer", END])
    return g.compile(checkpointer=MemorySaver())


class GridForecastAgent:
    def __init__(self, llm, tools):
        self.graph = build_graph(llm, tools)

    def ask(self, question, thread_id="default"):
        res = self.graph.invoke({"messages": [HumanMessage(content=question)]},
                                config={"configurable": {"thread_id": thread_id}})
        return {"answer": text_of(res["messages"][-1]), "routes": res["routes"], "trace": res["trace"],
                "attempts": res["attempts"], "unverified": res["unverified"]}