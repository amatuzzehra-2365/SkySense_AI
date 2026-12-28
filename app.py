import base64
import html
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="SkySense AI — Islamabad", page_icon="🌤️", layout="wide")

ROOT = Path(__file__).parent
LOGS = ROOT / "data/logs"
FEATURES = ROOT / "data/processed/features.parquet"
METRICS = ROOT / "models/registry/model_metrics.json"
SHAP_DIR = ROOT / "reports/shap"
PKT = timezone(timedelta(hours=5))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_jsonl(path):
    if not path.exists():
        return pd.DataFrame()
    lines = path.read_text(encoding="utf-8").splitlines()
    return pd.DataFrame([json.loads(x) for x in lines if x.strip()])


def background():
    for stem in ("masjid", "faisal_mosque", "islamabad"):
        for ext in ("jpg", "jpeg", "png", "webp"):
            p = ROOT / "assets" / f"{stem}.{ext}"
            if p.exists():
                mime = "jpeg" if ext == "jpg" else ext
                data = base64.b64encode(p.read_bytes()).decode()
                return (f'linear-gradient(rgba(8,18,40,.25), rgba(8,18,40,.78)), '
                        f'url("data:image/{mime};base64,{data}")')
    return "linear-gradient(160deg, #35527a, #0b1426)"


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value, digits=0):
    n = num(value)
    return "--" if n is None else f"{n:.{digits}f}"


def chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(10,22,44,.72)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, use_container_width=True)


def failed_calls(df):
    bad = pd.Series(False, index=df.index)
    if "status" in df:
        bad |= df["status"].astype(str).str.lower().isin(["failed", "fail", "error", "timeout"])
    if "success" in df:
        bad |= df["success"].astype(str).str.lower().eq("false")
    if "error" in df:
        bad |= df["error"].notna() & df["error"].astype(str).str.strip().ne("")
    return df[bad]


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Figtree:wght@400;600;700&display=swap');
.stApp { background: __BG__ center/cover fixed; font-family: 'Figtree', sans-serif; }
header[data-testid="stHeader"] { visibility: hidden; }
.block-container { max-width: 1150px !important; padding-top: 2rem !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label { color: #fff; }
[data-testid="stSelectbox"] p { color: #fff; }
[role="tablist"] { justify-content: center; gap: 10px; border: 0 !important; }
[role="tab"] { height: 46px; padding: 0 18px; border-radius: 999px; background: rgba(10,22,44,.65); }
[role="tab"][aria-selected="true"] { background: #2f6fdb; box-shadow: 0 0 20px rgba(96,165,250,.7); }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
.hero { text-align: center; padding: 48px 0 70px; text-shadow: 0 4px 22px rgba(0,0,0,.75); }
.city { font-family: 'Fraunces', serif; font-size: clamp(2.8rem, 8vw, 5.2rem); line-height: 1.05; }
.big { font-size: 3.2rem; font-weight: 700; }
.grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
.card { padding: 18px 22px; border-radius: 22px; background: rgba(12,28,54,.55);
  border: 1px solid rgba(255,255,255,.28); backdrop-filter: blur(14px); box-shadow: 0 14px 30px rgba(0,0,0,.3); }
.card b { display: block; font-size: 2rem; }
.news { margin-top: 22px; padding: 24px 30px; border-radius: 22px; background: rgba(255,251,242,.95); color: #17233a; line-height: 1.7; }
.news h3 { font-family: 'Fraunces', serif; color: #17233a !important; border-bottom: 2px solid #17233a; }
@media (max-width: 700px) { .grid { grid-template-columns: 1fr 1fr; } }
"""
st.markdown(f"<style>{CSS.replace('__BG__', background())}</style>", unsafe_allow_html=True)

state = load_json(LOGS / "latest_agent_state.json")
calls = load_jsonl(LOGS / "agent_call_log.jsonl")
drift = load_jsonl(LOGS / "drift_log.jsonl")
fc = state.get("forecasts", {})
hazards = state.get("hazards", [])

tabs = st.tabs(["🕌 Forecast", "🤖 Agent activity", "📊 EDA", "🔍 SHAP / LIME", "🚨 Drift & failures"])

with tabs[0]:
    if not state:
        st.warning("No forecast yet. Run the agent pipeline first.")
    else:
        try:
            ts = datetime.fromisoformat(str(state["run_timestamp"]).replace("Z", "+00:00"))
            ts = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
            updated = ts.astimezone(PKT).strftime("%d %b, %I:%M %p PKT")
        except (KeyError, ValueError):
            updated = "time unknown"
        st.markdown(f'<div class="hero"><div class="city">Islamabad</div>'
                    f'<div class="big">{fmt(fc.get("temperature"))}°C</div>'
                    f'<div>24-hour forecast, updated {updated}</div></div>', unsafe_allow_html=True)
        items = [("🌡️ Temperature", "temperature", "°C", 1), ("😷 Air quality (AQI)", "aqi", "", 0),
                 ("🌧️ Precipitation", "precipitation_mm", " mm", 1), ("💧 Humidity", "humidity", "%", 0),
                 ("☀️ UV index", "uv_index", "", 1), ("💨 Wind", "wind_speed", " m/s", 1)]
        cards = "".join(f'<div class="card">{label}<b>{fmt(fc.get(key), d)}{unit}</b></div>'
                        for label, key, unit, d in items)
        report = html.escape(str(state.get("weather_report", "No report yet."))).replace("\n", "<br>")
        st.markdown(f'<div class="grid">{cards}</div>'
                    f'<div class="news"><h3>📰 The SkySense Daily</h3>{report}</div>', unsafe_allow_html=True)

with tabs[1]:
    st.subheader("Alerts")
    if not hazards:
        st.success("No hazards forecast.")
    for h in hazards:
        st.warning(f"**{h.get('level', '')}**: {h.get('label', '')} ({h.get('value', '')})")
    alert = state.get("alerts", {}).get("combined_llm_alert")
    if alert:
        st.info(alert)
    st.subheader("Recent agent calls")
    if calls.empty:
        st.info("No agent calls logged yet.")
    else:
        st.dataframe(calls.tail(20).iloc[::-1], use_container_width=True)

with tabs[2]:
    if not FEATURES.exists():
        st.info("features.parquet not found.")
    else:
        df = pd.read_parquet(FEATURES)
        cols = [c for c in ["temperature", "aqi", "rain_mm", "humidity", "uv_index", "wind_speed"] if c in df]
        metric = st.selectbox("Metric", cols)
        df["time"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        df = df.sort_values("time")
        chart(px.area(df.tail(336), x="time", y=metric, title="Last 336 records"))
        left, right = st.columns(2)
        with left:
            chart(px.histogram(df, x=metric, title="Distribution"))
        with right:
            hourly = df.groupby(df["time"].dt.tz_convert(PKT).dt.hour)[metric].mean().reset_index()
            chart(px.bar(hourly, x="time", y=metric, title="Average by hour (PKT)"))
        chart(px.imshow(df[cols].corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Correlation"))

with tabs[3]:
    images = sorted(SHAP_DIR.glob("*.png")) if SHAP_DIR.exists() else []
    if not images:
        st.info("No explanation plots yet. Save SHAP or LIME plots as PNG files in reports/shap/.")
    else:
        pick = st.selectbox("Explanation", images, format_func=lambda p: p.stem.replace("_", " "))
        st.image(str(pick), use_container_width=True)
        st.caption("Features with larger SHAP values moved the model's prediction more.")

with tabs[4]:
    failures = failed_calls(calls)
    a, b, c = st.columns(3)
    a.metric("Drift log entries", len(drift))
    b.metric("Agent calls", len(calls))
    c.metric("Failed calls", len(failures))
    st.subheader("Drift events")
    if drift.empty:
        st.info("No drift events logged yet.")
    else:
        st.dataframe(drift.tail(30).iloc[::-1], use_container_width=True)
    st.subheader("Failed agent calls")
    if failures.empty:
        st.success("No failed calls found in the log.")
    else:
        st.dataframe(failures.iloc[::-1], use_container_width=True)
    st.subheader("Model metrics")
    rows = [{"target": t, "model": i.get("best_model"), **i.get("best_metrics", {})}
            for t, i in load_json(METRICS).get("targets", {}).items()]
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)