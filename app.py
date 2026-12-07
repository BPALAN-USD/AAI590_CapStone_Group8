"""ChargeCast assistant: chat with a local LLM that calls the trained site-demand LSTM.

Run from the project folder:  streamlit run app.py
Requires Ollama running locally with a tool-capable model, e.g. `ollama pull llama3.1:8b`.
"""
import json
import os
import sys
from pathlib import Path

import ollama
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from chargecast import db, forecast as fc  # noqa: E402

MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
RESULTS = db.RESULTS_DIR / "lstm_results.csv"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

QUICK_QUESTIONS = [
    "What does a typical Monday look like at jpl in 2027?",
    "What does a typical Saturday look like at caltech in 2027?",
    "What does a typical Wednesday look like at caltech in 2027?",
    "How accurate is the recent model?",
    "Which sites do you have data for?",
]

SITE_WARNINGS = {
    "caltech": "The model under-predicts Caltech. In the recent test period its average daily forecast was about 36 kWh against 193 kWh recorded.",
    "office001": "The model under-predicts office001. In the recent test period its average daily forecast was about 4.5 kWh against 24 kWh recorded.",
}


SYSTEM = """You are the ChargeCast assistant. You answer questions about EV charging demand at three sites.
Rules:
- Get every number from a tool result. Never invent or estimate values yourself.
- Do not write accuracy numbers or daily totals yourself. The app adds them under your answer, so describe the shape only (peak hour, busy hours).
- Summarize the 24 hourly values in a few words instead of listing all of them.
- Say clearly that the model forecast uses recorded weather for that day, not a weather forecast.
- Only mention sites that list_sites returns. Never invent site names.
- For a date within the site's data range, use forecast_site_demand. Say it is a back-test on past data, not a live forecast.
- For a date after the data ends (for example any date in 2027), forecast_site_demand returns an error. Then call typical_day_profile with the weekday of that date and explain that this is an average of past days of that weekday, not a model forecast, and that the model cannot run that far ahead because it needs recent sessions and weather.
- Use plain, friendly language and keep answers short.
- This app forecasts energy only. It has no occupancy, capacity or stay-time forecast. If asked about those, say so plainly and point to the session-model results in the project report. Do not guess."""

TOOLS = [
    {"type": "function", "function": {
        "name": "list_sites",
        "description": "List the charging sites and the date range that has data for each.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "forecast_site_demand",
        "description": "Model forecast of kWh for each hour of the 24 hours starting at midnight on a date, for one site. Only works for dates inside the site's data range.",
        "parameters": {"type": "object", "properties": {
            "site": {"type": "string", "description": "Site id, e.g. caltech, jpl or office001"},
            "date": {"type": "string", "description": "Date as YYYY-MM-DD"},
            "split": {"type": "string", "enum": ["recent", "precovid"],
                      "description": "Which trained model to use. Default recent."}},
            "required": ["site", "date"]}}},
    {"type": "function", "function": {
        "name": "typical_day_profile",
        "description": "Average kWh per hour on past days of one weekday (Monday to Sunday) for one site. Use for dates after the data ends. This is an average, not a model forecast.",
        "parameters": {"type": "object", "properties": {
            "site": {"type": "string", "description": "Site id"},
            "weekday": {"type": "string", "enum": WEEKDAYS}},
            "required": ["site", "weekday"]}}},
    {"type": "function", "function": {
        "name": "get_lstm_accuracy",
        "description": "Test-set accuracy of the site demand LSTM only (hourly_MAE_kwh, daily_MAE_kwh, hourly_R2, daily_R2) for one split.",
        "parameters": {"type": "object", "properties": {
            "split": {"type": "string", "enum": ["recent", "precovid"]}},
            "required": ["split"]}}},
    {"type": "function", "function": {
        "name": "get_model_results",
        "description": "Test-set accuracy (MAE, RMSE, R2) of the demand LSTM and its baselines for one split.",
        "parameters": {"type": "object", "properties": {
            "split": {"type": "string", "enum": ["recent", "precovid"]}},
            "required": ["split"]}}},
]


def tool_list_sites():
    out = {}
    for site in fc.site_list():
        start, end = fc.date_range(site)
        out[site] = {"first_date": str(start), "last_date": str(end)}
    return out


def tool_forecast_site_demand(site, date, split="recent"):
    f = fc.forecast(site, date, split)
    return {
        "site": site,
        "date": date,
        "model_split": split,
        "hourly": f.to_dict(orient="records"),
        "predicted_daily_total_kwh": round(float(f["predicted_kwh"].sum()), 1),
        "actual_daily_total_kwh": round(float(f["actual_kwh"].sum()), 1),
        "peak_hour": f.loc[f["predicted_kwh"].idxmax(), "hour"],
    }


def tool_typical_day_profile(site, weekday):
    dow = WEEKDAYS.index(weekday)
    p = fc.typical_day(site, dow)
    return {
        "site": site,
        "weekday": weekday,
        "is_model_forecast": False,
        "hourly": p.to_dict(orient="records"),
        "typical_daily_total_kwh": round(float(p["typical_kwh"].sum()), 1),
        "peak_hour": p.loc[p["typical_kwh"].idxmax(), "hour"],
    }


def tool_get_lstm_accuracy(split):
    row = pd.read_csv(RESULTS)
    row = row[(row["split"] == split) & (row["model"] == "lstm")].iloc[0]
    return {
        "split": split,
        "hourly_MAE_kwh": float(row["hourly_MAE"]),
        "daily_MAE_kwh": float(row["daily_MAE"]),
        "hourly_R2": float(row["hourly_R2"]),
        "daily_R2": float(row["daily_R2"]),
        "test_site_days": int(row["n_site_days"]),
    }


def tool_get_model_results(split):
    df = pd.read_csv(RESULTS)
    rows = df[df["split"] == split].drop(columns=["split"])
    return rows.to_dict(orient="records")


def dispatch(name, args):
    try:
        if name == "list_sites":
            result = tool_list_sites()
        elif name == "forecast_site_demand":
            result = tool_forecast_site_demand(**args)
        elif name == "typical_day_profile":
            result = tool_typical_day_profile(**args)
        elif name == "get_lstm_accuracy":
            result = tool_get_lstm_accuracy(**args)
        elif name == "get_model_results":
            result = tool_get_model_results(**args)
        else:
            result = {"error": f"Unknown tool {name}"}
    except Exception as e:  # return the problem to the model so it can explain it
        result = {"error": str(e)}
    return json.dumps(result, default=str)


def footer(kind, data, split):
    if kind == "typical":
        return (f"\n**Not a model forecast.** This is the average kWh per hour on past "
                f"{data['weekday']}s before COVID (2018-2020). "
                f"Typical daily total: about {data['typical_daily_total_kwh']:.1f} kWh.")
    acc = tool_get_lstm_accuracy(split)
    lines = [
        "",
        f"**Back-test on past data** (a date inside the model's test period, so the recorded total is the real outcome).",
        f"**Model accuracy on test days ({split} split, {acc['test_site_days']} site-days):** "
        f"hourly error about {acc['hourly_MAE_kwh']:.1f} kWh, daily-total error about {acc['daily_MAE_kwh']:.1f} kWh.",
        f"**Forecast daily total:** {data['predicted_daily_total_kwh']:.1f} kWh. "
        f"**Recorded total that day:** {data['actual_daily_total_kwh']:.1f} kWh.",
    ]
    if data["site"] in SITE_WARNINGS:
        lines.append(f"**Warning:** {SITE_WARNINGS[data['site']]}")
    return "\n".join(lines)


def run_chat(history):
    msgs = [{"role": "system", "content": SYSTEM}, *history]
    kind, data, split = None, None, "recent"
    for _ in range(6):
        resp = ollama.chat(model=MODEL, messages=msgs, tools=TOOLS, options={"temperature": 0})
        msg = resp.message
        msgs.append(msg)
        if not msg.tool_calls:
            if kind is not None:
                return msg.content + "\n" + footer(kind, data, split)
            return msg.content
        for call in msg.tool_calls:
            args = dict(call.function.arguments)
            out = dispatch(call.function.name, args)
            parsed = json.loads(out)
            if "error" not in parsed:
                if call.function.name == "forecast_site_demand":
                    kind, data, split = "forecast", parsed, args.get("split", "recent")
                elif call.function.name == "typical_day_profile":
                    kind, data = "typical", parsed
            msgs.append({"role": "tool", "content": out, "name": call.function.name})
    return "I could not finish answering that. Please try a simpler question."


st.set_page_config(page_title="ChargeCast assistant")
st.title("ChargeCast assistant")
st.caption(f"Local model: {MODEL}. Forecasts come from the trained site-demand LSTM. "
           "Dates after the data ends get an average of past weekdays instead.")

if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.shown = []

for role, text in st.session_state.shown:
    with st.chat_message(role):
        st.markdown(text)

st.sidebar.markdown("**Quick questions**")
clicked = None
for i, question in enumerate(QUICK_QUESTIONS):
    if st.sidebar.button(question, key=f"q{i}", use_container_width=True):
        clicked = question

typed = st.chat_input("Ask about a site or a date, e.g. 'What will caltech use on 2021-06-15?'")
prompt = typed or clicked
if prompt:
    st.session_state.shown.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                st.session_state.history.append({"role": "user", "content": prompt})
                answer = run_chat(st.session_state.history)
                st.session_state.history.append({"role": "assistant", "content": answer})
        except ConnectionError:
            answer = (f"Could not reach Ollama. Start it, then run `ollama pull {MODEL}` "
                      "once. Make sure Ollama is running on this machine.")
        except Exception as e:
            answer = f"Something went wrong: {e}"
        st.markdown(answer)
    st.session_state.shown.append(("assistant", answer))
