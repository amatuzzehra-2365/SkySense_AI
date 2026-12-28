"""SkySense AI — Islamabad weather dashboard (Streamlit).

The interface follows the supplied reference: a full-bleed miniature city backdrop,
a top bar with the city name, glass pill navigation and a status orb, a weather card,
an "explore map" card, icon-tile rows for the six metrics, and a glass platform of
status pills at the bottom. All five required panels are kept.

Expected project layout (unchanged from the pipeline):
  data/logs/latest_agent_state.json, agent_call_log.jsonl, drift_log.jsonl
  data/processed/features.parquet, models/registry/model_metrics.json, reports/shap/*.png
  assets/islamabad_bg.png, assets/map_tile.png   (backdrop + map tile; a photo named
  assets/masjid.* / faisal_mosque.* / islamabad.* replaces the backdrop automatically)
"""
import base64
import html
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="SkySense AI — Islamabad", page_icon="🌤️", layout="wide",
                   initial_sidebar_state="collapsed")

ROOT = Path(__file__).parent
LOGS = ROOT / "data/logs"
FEATURES = ROOT / "data/processed/features.parquet"
METRICS = ROOT / "models/registry/model_metrics.json"
SHAP_DIR = ROOT / "reports/shap"
ASSETS = ROOT / "assets"
PKT = timezone(timedelta(hours=5))
CITY, COUNTRY, LANDMARK = "Islamabad", "Pakistan", "Faisal Mosque"

# icon, label, forecast key, unit, decimals, column in features.parquet
METRIC_DEFS = [
    ("🌡️", "Temperature", "temperature", "°C", 1, "temperature"),
    ("😷", "Air quality (AQI)", "aqi", "", 0, "aqi"),
    ("🌧️", "Precipitation", "precipitation_mm", " mm", 1, "rain_mm"),
    ("💧", "Humidity", "humidity", "%", 0, "humidity"),
    ("☀️", "UV index", "uv_index", "", 1, "uv_index"),
    ("💨", "Wind speed", "wind_speed", " m/s", 1, "wind_speed"),
]
PAGES = ["☀️ Forecast", "🤖 Agent activity", "📊 EDA", "🔍 SHAP / LIME", "🚨 Drift & failures"]

# Streamlit >= 1.49 spells full width as width="stretch"; older releases use use_container_width.
def _version(text):
    out = []
    for part in str(text).split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


WIDE = {"width": "stretch"} if _version(st.__version__) >= (1, 49) else {"use_container_width": True}


# ----------------------------------------------------------------------------- data helpers
def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_jsonl(path):
    if not path.exists():
        return pd.DataFrame()
    lines = path.read_text(encoding="utf-8").splitlines()
    return pd.DataFrame([json.loads(x) for x in lines if x.strip()])


@st.cache_data(show_spinner=False, ttl=300)
def load_features():
    return pd.read_parquet(FEATURES) if FEATURES.exists() else pd.DataFrame()


def num(value):
    try:
        f = float(value)
        return f if f == f else None  # NaN -> None
    except (TypeError, ValueError):
        return None


def fmt(value, digits=0):
    n = num(value)
    return "--" if n is None else f"{n:.{digits}f}"


def esc(value):
    return html.escape(str(value))


def b64_uri(path):
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def backdrop():
    """CSS background for the app. A user photo in assets/ wins over the bundled backdrop."""
    for stem in ("masjid", "faisal_mosque", "islamabad", "islamabad_bg"):
        for ext in ("jpg", "jpeg", "png", "webp"):
            p = ASSETS / f"{stem}.{ext}"
            if p.exists():
                mime = "jpeg" if ext in ("jpg", "jpeg") else ext
                uri = f"data:image/{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"
                return f'linear-gradient(180deg, rgba(6,12,30,.24) 0%, rgba(6,12,30,.06) 38%, rgba(6,12,30,.58) 100%), url("{uri}") center/cover fixed', p.name
    return "linear-gradient(160deg, #35527a, #0b1426)", ""


def run_time(state):
    raw = state.get("run_timestamp")
    try:
        if isinstance(raw, (int, float)):
            return datetime.fromtimestamp(raw, tz=timezone.utc)
        ts = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def failed_calls(df):
    bad = pd.Series(False, index=df.index)
    if "status" in df:
        bad |= df["status"].astype(str).str.lower().isin(["failed", "fail", "error", "timeout"])
    if "success" in df:
        bad |= df["success"].astype(str).str.lower().eq("false")
    if "error" in df:
        bad |= df["error"].notna() & df["error"].astype(str).str.strip().ne("")
    return df[bad]


def condition(state, fc):
    """A short weather headline: taken from the state file when present, otherwise summarised."""
    for container in (fc, state):
        if isinstance(container, dict):
            for key in ("condition", "summary"):
                value = container.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip(), "⛅"
    rain, aqi, uv = num(fc.get("precipitation_mm")), num(fc.get("aqi")), num(fc.get("uv_index"))
    if rain is not None and rain >= 4:
        return "Rain expected", "🌧️"
    if rain is not None and rain >= 0.3:
        return "Light rain", "🌦️"
    if aqi is not None and aqi >= 150:
        return "Smoggy skies", "😷"
    if uv is not None and uv >= 7:
        return "Clear, high UV", "☀️"
    return "Clear skies", "🌤️"


def last_24h(features, column):
    """Last 24 hourly observations of one metric (used for the sparklines)."""
    if features is None or features.empty or column not in features or "timestamp_utc" not in features:
        return []
    times = pd.to_datetime(features["timestamp_utc"], utc=True, errors="coerce")
    return features.assign(t=times).dropna(subset=["t"]).sort_values("t").tail(24)[column].tolist()


def sparkline(values, w=96, h=28):
    vals = [num(v) for v in values]
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return '<svg class="spark" viewBox="0 0 %d %d" width="%d" height="%d"></svg>' % (w, h, w, h)
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    pts = [(1 + i * (w - 2) / (len(vals) - 1), h - 2 - (v - lo) / rng * (h - 4)) for i, v in enumerate(vals)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"1,{h - 1} " + line + f" {w - 1},{h - 1}"
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
            f'<polygon points="{area}" fill="rgba(147,197,253,.22)"/>'
            f'<polyline points="{line}" fill="none" stroke="rgba(219,234,254,.95)" stroke-width="1.6" '
            f'stroke-linejoin="round" stroke-linecap="round"/></svg>')


def md(markup):
    st.markdown(markup, unsafe_allow_html=True)


def cols(spec, **kwargs):
    try:
        return st.columns(spec, **kwargs)
    except TypeError:  # older Streamlit without the newer keyword arguments
        return st.columns(spec)


# ----------------------------------------------------------------------------- building blocks
def alert(kind, title, body=""):
    icon = {"warn": "⚠️", "danger": "🚨", "info": "ℹ️", "ok": "✅"}.get(kind, "ℹ️")
    text = f'<div class="body">{esc(body)}</div>' if body != "" else ""
    return f'<div class="alert {kind}"><div class="ico">{icon}</div><div><b>{esc(title)}</b>{text}</div></div>'


def level_kind(level):
    words = str(level).lower()
    if any(w in words for w in ("high", "severe", "critical", "danger", "extreme")):
        return "danger"
    if any(w in words for w in ("moderate", "medium", "warn", "advisory")):
        return "warn"
    return "info"


def tile(icon, value, label, sub=""):
    sub_html = f'<div class="s">{esc(sub)}</div>' if sub else ""
    return (f'<div class="tile glass"><div class="ico">{icon}</div><div><div class="v">{esc(value)}</div>'
            f'<div class="l">{esc(label)}</div>{sub_html}</div></div>')


def tiles(items):
    return '<div class="tiles">' + "".join(items) + "</div>"


def section(title, note=""):
    note_html = f"<span>{esc(note)}</span>" if note else ""
    return f'<div class="section-label">{title}{note_html}</div>'


def cell_text(value):
    if value is None or (isinstance(value, float) and value != value):
        return "--"
    if isinstance(value, (dict, list)):
        return json.dumps(value)[:300]
    if isinstance(value, (float,)):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def glass_table(df, rows=30, height=380):
    """Scrollable, theme-independent table rendered as HTML so it keeps the glass look."""
    if df is None or df.empty:
        return '<div class="glass empty">Nothing logged yet.</div>'
    view = df.tail(rows).iloc[::-1]
    head = "".join(f"<th>{esc(c)}</th>" for c in view.columns)
    body = []
    for _, row in view.iterrows():
        cells = []
        for col in view.columns:
            text = esc(cell_text(row[col]))
            low = text.lower()
            tone = "bad" if low in ("failed", "fail", "error", "timeout", "false", "drift") else (
                "good" if low in ("success", "ok", "passed") else "")
            cells.append(f'<td class="{tone}" title="{text}">{text}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div class="twrap glass" style="max-height:{height}px"><table class="gt">'
            f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>")


def chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=20, r=20, t=50, b=24), font=dict(family="Figtree, sans-serif", size=13, color="#e2e8f0"))
    try:
        st.plotly_chart(fig, theme=None, **WIDE)  # theme=None keeps the dark template instead of the page theme
    except TypeError:  # very old Streamlit without the theme argument
        st.plotly_chart(fig, **WIDE)


def select(label, options, index=0):
    box = st.selectbox(label, options, index=index)
    return box


# ----------------------------------------------------------------------------- styling
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600;700&family=Figtree:wght@400;500;600;700&display=swap');
.stApp { background: __BG__; font-family: 'Figtree', sans-serif; color: #fff; }
header[data-testid="stHeader"] { visibility: hidden; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.block-container { max-width: 1180px !important; padding: 1.3rem 1.2rem 2.4rem !important; }
.stApp p, .stApp label { color: #fff; }

/* ---- top bar ---- */
.brand, .orb { width: 46px; height: 46px; border-radius: 50%; display: grid; place-items: center; font-size: 22px; flex: none;
  background: rgba(12,28,54,.58); border: 1px solid rgba(255,255,255,.38); backdrop-filter: blur(14px);
  box-shadow: 0 8px 20px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.28); }
.orb { position: relative; margin-left: auto; }
.orb::after { content: ""; position: absolute; right: 1px; bottom: 1px; width: 12px; height: 12px; border-radius: 50%;
  background: #4ade80; border: 2px solid #0b1426; }
.orb.warn::after { background: #fbbf24; }
.orb.bad::after { background: #f87171; }
.topbar { display: flex; align-items: center; gap: 14px; min-height: 46px; }
.city { font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.95rem; line-height: 1; text-shadow: 0 2px 16px rgba(0,0,0,.65); }
.country { font-size: .82rem; opacity: .9; margin-top: 3px; text-shadow: 0 1px 8px rgba(0,0,0,.7); }

/* ---- pill navigation (new markup: Streamlit >= 1.69 renders st.pills as a button group) ---- */
[data-testid="stButtonGroup"] { margin: 0 !important; }
[data-testid="stButtonGroup"] > label { display: none; }
[data-testid="stButtonGroup"] [role="radiogroup"] { gap: 8px !important; flex-wrap: nowrap !important; }
[data-testid="stButtonGroup"] button[role="radio"],
[data-testid="stPills"] [role="radio"] { height: 38px !important; padding: 0 14px !important; border-radius: 999px !important;
  background: rgba(12,28,54,.62) !important; color: #fff !important; border: 1px solid rgba(255,255,255,.32) !important;
  font-weight: 600 !important; font-size: .9rem !important; backdrop-filter: blur(12px);
  box-shadow: 0 6px 16px rgba(0,0,0,.3), inset 0 1px 0 rgba(255,255,255,.2); transition: background .15s, box-shadow .15s; }
[data-testid="stButtonGroup"] button[role="radio"] p, [data-testid="stPills"] [role="radio"] p,
[data-testid="stButtonGroup"] button[role="radio"] div { color: #fff !important; }
[data-testid="stButtonGroup"] button[role="radio"]:hover,
[data-testid="stPills"] [role="radio"]:hover { background: rgba(47,111,219,.5) !important; }
[data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"],
[data-testid="stPills"] [role="radio"][aria-checked="true"] { background: rgba(96,165,250,.45) !important;
  border-color: rgba(191,219,254,.95) !important; box-shadow: 0 0 18px rgba(96,165,250,.65); }
/* ---- pill navigation (older markup) ---- */
[data-testid="stPills"] { padding-top: 0 !important; margin: 0 !important; }
[data-testid="stPills"] > label { display: none; }
[data-testid="stPills"] [role="radiogroup"] { gap: 8px !important; flex-wrap: nowrap; }

/* ---- glass ---- */
.glass { background: rgba(12,28,54,.58); border: 1px solid rgba(255,255,255,.24); border-radius: 22px;
  backdrop-filter: blur(16px) saturate(140%); -webkit-backdrop-filter: blur(16px) saturate(140%);
  box-shadow: 0 14px 34px rgba(0,0,0,.32), inset 0 1px 0 rgba(255,255,255,.2); }
.section-label { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; font-size: .82rem;
  font-weight: 700; letter-spacing: .08em; text-transform: uppercase; margin: 8px 4px 10px;
  text-shadow: 0 1px 8px rgba(0,0,0,.7); }
.section-label span { opacity: .85; letter-spacing: .02em; text-transform: none; font-weight: 500; }

/* ---- metric rows (left list) ---- */
.rows { display: flex; flex-direction: column; gap: 9px; }
.row { display: grid; grid-template-columns: 44px 1fr auto auto; align-items: center; gap: 12px; padding: 8px 16px 8px 8px; }
.thumb { width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center; font-size: 21px;
  background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.3); box-shadow: inset 0 1px 0 rgba(255,255,255,.3); }
.name { font-weight: 700; font-size: .92rem; }
.sub { font-size: .72rem; opacity: .78; }
.val { font-family: 'Fraunces', serif; font-size: 1.45rem; font-weight: 700; min-width: 72px; text-align: right; line-height: 1; }
.val small { font-family: 'Figtree', sans-serif; font-size: .8rem; font-weight: 600; opacity: .85; margin-left: 3px; }
.spark { opacity: .95; }

/* ---- weather card ---- */
.wx { padding: 18px 22px 20px; width: fit-content; min-width: 250px; margin-left: auto; }
.wx .label { font-size: .8rem; opacity: .85; }
.wx .temp { font-family: 'Fraunces', serif; font-size: 3.1rem; font-weight: 700; line-height: 1.05; display: flex; align-items: center; gap: 12px; }
.wx .cicon { font-size: 2.2rem; }
.wx .cond { font-size: 1rem; margin-top: 4px; }
.wx .date { font-size: .8rem; opacity: .8; margin-top: 10px; }

/* ---- map card ---- */
.map-card { padding: 16px; }
.map-title { font-weight: 700; margin: 2px 2px 10px; }
.map-wrap { position: relative; border-radius: 16px; overflow: hidden; aspect-ratio: 16 / 10; border: 1px solid rgba(255,255,255,.2); }
.map-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; opacity: .85; }
.pulse { position: absolute; left: 52%; top: 44%; width: 22px; height: 22px; margin: -11px 0 0 -11px; border-radius: 50%;
  background: rgba(59,130,246,.55); animation: pulse 2.2s ease-out infinite; }
.pin { position: absolute; left: 52%; top: 44%; width: 22px; height: 22px; margin: -11px 0 0 -11px; border-radius: 50% 50% 50% 0;
  transform: rotate(-45deg); background: #3b82f6; border: 2px solid #fff; box-shadow: 0 4px 14px rgba(0,0,0,.5); }
.pin::after { content: ""; position: absolute; inset: 5px; border-radius: 50%; background: #fff; }
@keyframes pulse { 0% { transform: scale(.5); opacity: .9; } 100% { transform: scale(2.8); opacity: 0; } }
.map-caption { font-size: .82rem; opacity: .92; margin-top: 10px; display: flex; justify-content: space-between; gap: 10px; }

/* ---- alerts ---- */
.alert { display: flex; gap: 12px; align-items: flex-start; padding: 10px 14px; border-radius: 16px; margin-bottom: 8px;
  background: rgba(12,28,54,.6); border: 1px solid rgba(255,255,255,.2); border-left-width: 4px;
  backdrop-filter: blur(14px); box-shadow: 0 10px 24px rgba(0,0,0,.28); }
.alert .ico { font-size: 20px; line-height: 1.2; }
.alert b { display: block; font-size: .98rem; }
.alert .body { font-size: .9rem; opacity: .92; line-height: 1.5; }
.alert.warn { border-left-color: #fbbf24; }
.alert.danger { border-left-color: #f87171; }
.alert.info { border-left-color: #60a5fa; }
.alert.ok { border-left-color: #4ade80; }

/* ---- newspaper ---- */
.paper { background: rgba(255,251,242,.97); color: #17233a; border-radius: 22px; padding: 24px 28px; margin-top: 26px;
  line-height: 1.7; box-shadow: 0 18px 40px rgba(0,0,0,.4), inset 0 1px 0 #fff;
  display: grid; grid-template-columns: 1fr 1.45fr; gap: 0 32px; }
.paper-head { border-right: 2px solid #17233a; padding-right: 28px; }
.paper .kicker { font-size: .7rem; letter-spacing: .2em; text-transform: uppercase; font-weight: 700; color: #6b7280; }
.paper .headline { font-family: 'Fraunces', serif; font-weight: 700; font-size: 1.75rem; line-height: 1.15; margin: 6px 0 8px; }
.paper .dateline { font-size: .74rem; text-transform: uppercase; letter-spacing: .1em; color: #6b7280; }
.paper .story { white-space: normal; overflow-wrap: anywhere; align-self: center; }

/* ---- bottom platform ---- */
.shelf { margin-top: 30px; border-radius: 36px; padding: 18px 20px 20px; display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px;
  background: linear-gradient(180deg, rgba(255,255,255,.26) 0%, rgba(255,255,255,.08) 45%, rgba(12,20,40,.42) 100%);
  border: 1px solid rgba(255,255,255,.34); border-bottom-color: rgba(255,255,255,.12);
  backdrop-filter: blur(18px) saturate(150%); -webkit-backdrop-filter: blur(18px) saturate(150%);
  box-shadow: 0 30px 50px -20px rgba(110,160,255,.35), inset 0 1px 0 rgba(255,255,255,.4), inset 0 -18px 24px -16px rgba(0,0,0,.5); }
.pill { display: flex; flex-direction: column; align-items: center; gap: 4px; padding: 14px 8px 12px; border-radius: 22px; text-align: center;
  background: rgba(12,28,54,.5); border: 1px solid rgba(255,255,255,.22);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.22), 0 10px 20px rgba(0,0,0,.25); }
.pill .ico { font-size: 22px; line-height: 1.1; filter: drop-shadow(0 2px 6px rgba(0,0,0,.4)); }
.pill b { font-size: .92rem; }
.pill small { font-size: .74rem; opacity: .8; }
.pill.active { border-color: rgba(191,219,254,.9); box-shadow: 0 0 22px rgba(96,165,250,.5), inset 0 1px 0 rgba(255,255,255,.3); }
.pill.warn { border-color: rgba(251,191,36,.75); }
.pill.bad { border-color: rgba(248,113,113,.85); }
.shelf-foot { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin: 14px 8px 0; font-size: .82rem; opacity: .92;
  text-shadow: 0 1px 8px rgba(0,0,0,.7); }

/* ---- stat tiles ---- */
.tiles { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 22px; }
.tile { display: flex; align-items: center; gap: 14px; padding: 16px 18px; }
.tile .ico { font-size: 28px; }
.tile .v { font-family: 'Fraunces', serif; font-size: 1.9rem; font-weight: 700; line-height: 1; }
.tile .l { font-size: .8rem; opacity: .85; margin-top: 4px; }
.tile .s { font-size: .74rem; opacity: .7; }

/* ---- tables ---- */
.twrap { overflow: auto; }
.twrap::-webkit-scrollbar { width: 8px; height: 8px; }
.twrap::-webkit-scrollbar-thumb { background: rgba(255,255,255,.2); border-radius: 8px; }
table.gt { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .86rem; }
.gt th, .gt td { border: 0 !important; border-radius: 0 !important; background-image: none !important; }
.gt th { position: sticky; top: 0; z-index: 1; text-align: left; padding: 11px 14px; background: rgba(8,18,40,.96) !important; color: #cbd5e1;
  font-weight: 700; font-size: .72rem; text-transform: uppercase; letter-spacing: .05em; border-bottom: 1px solid rgba(255,255,255,.18) !important; }
.gt td { padding: 9px 14px; border-bottom: 1px solid rgba(255,255,255,.08) !important; white-space: nowrap; max-width: 360px; overflow: hidden; text-overflow: ellipsis; }
.gt tbody tr:hover td { background: rgba(255,255,255,.06); }
.gt td.bad { color: #fca5a5; font-weight: 700; }
.gt td.good { color: #86efac; }
.empty { padding: 22px 26px; opacity: .9; }

/* ---- widgets on the backdrop ---- */
/* selectbox, current markup (react-aria combobox) */
[data-testid="stSelectbox"] [role="group"] { background: rgba(12,28,54,.66) !important; border-color: rgba(255,255,255,.32) !important;
  border-radius: 12px !important; backdrop-filter: blur(12px); }
[data-testid="stSelectbox"] input[role="combobox"] { color: #fff !important; }
[data-testid="stSelectbox"] input::placeholder { color: rgba(255,255,255,.6) !important; }
[data-testid="stSelectbox"] button svg { color: #fff !important; }
[data-testid="stSelectboxVirtualDropdown"] { background: #0b1426 !important; border-color: rgba(255,255,255,.3) !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"], [data-testid="stSelectboxVirtualDropdown"] li { color: #e2e8f0 !important; background: transparent; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover, [data-testid="stSelectboxVirtualDropdown"] li:hover,
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] { background: rgba(96,165,250,.3) !important; }
/* selectbox, older baseweb markup */
[data-baseweb="select"] > div { background-color: rgba(12,28,54,.66) !important; border-color: rgba(255,255,255,.32) !important; }
[data-baseweb="select"] > div > div { color: #fff !important; }
[data-baseweb="select"] svg { color: #fff !important; }
[data-baseweb="popover"] [role="listbox"] { background: #0b1426 !important; border-color: rgba(255,255,255,.3) !important; }
[data-baseweb="popover"] li { background: transparent !important; color: #e2e8f0 !important; }
[data-baseweb="popover"] li:hover { background: rgba(96,165,250,.3) !important; }
[data-testid="stPlotlyChart"] { background: rgba(12,28,54,.6); border: 1px solid rgba(255,255,255,.24); border-radius: 22px;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); box-shadow: 0 14px 34px rgba(0,0,0,.3), inset 0 1px 0 rgba(255,255,255,.2); }
[data-testid="stImage"] { background: rgba(12,28,54,.6); border: 1px solid rgba(255,255,255,.24); border-radius: 22px; padding: 10px;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); box-shadow: 0 14px 34px rgba(0,0,0,.3), inset 0 1px 0 rgba(255,255,255,.2); }
[data-testid="stImage"] img { border-radius: 14px; }

@media (max-width: 760px) {
  [data-testid="stButtonGroup"] [role="radiogroup"], [data-testid="stPills"] [role="radiogroup"] { flex-wrap: wrap !important; }
  [data-testid="stButtonGroup"] button[role="radio"], [data-testid="stPills"] [role="radio"] { height: 34px !important; padding: 0 11px !important; font-size: .82rem !important; }
  .row { grid-template-columns: 44px 1fr auto; }
  .spark { display: none; }
  .tiles { grid-template-columns: 1fr; }
  .shelf { grid-template-columns: 1fr 1fr; }
  .wx { width: 100%; }
  .paper { grid-template-columns: 1fr; gap: 14px 0; }
  .paper-head { border-right: 0; padding-right: 0; border-bottom: 2px solid #17233a; padding-bottom: 14px; }
}
"""


# ----------------------------------------------------------------------------- pages
def top_bar(default):
    title, nav, orb = cols([1.0, 2.3, 0.14], vertical_alignment="center", gap="small")
    title.markdown(f'<div class="topbar"><div class="brand">🌤️</div><div><div class="city">{CITY}</div>'
                   f'<div class="country">📍 {COUNTRY}</div></div></div>', unsafe_allow_html=True)
    if hasattr(st, "pills"):
        page = nav.pills("Section", PAGES, default=default, key="nav", label_visibility="collapsed")
    else:  # Streamlit < 1.40
        page = nav.radio("Section", PAGES, default=default, key="nav", horizontal=True, label_visibility="collapsed")
    health, note = "ok", "Pipeline healthy"
    if failed_calls(calls).shape[0]:
        health, note = "bad", "Failed agent calls in the log"
    elif len(drift):
        health, note = "warn", "Drift events logged"
    orb.markdown(f'<div class="orb {health}" title="{note}">🤖</div>', unsafe_allow_html=True)
    return page or default


def page_forecast():
    ts = run_time(state)
    updated = ts.astimezone(PKT).strftime("%d %b, %I:%M %p PKT") if ts else "time unknown"
    date_line = f"{ts.astimezone(PKT).strftime('%A')}, {ts.astimezone(PKT).day} {ts.astimezone(PKT).strftime('%B %Y')}" if ts else "—"
    if not state:
        md(alert("warn", "No forecast yet", "Run the agent pipeline first; the dashboard reads data/logs/latest_agent_state.json."))

    # Reference composition: compact list on the left, the city visible in the middle,
    # weather + map cards on the right, newspaper below, glass platform at the bottom.
    left, center, right = cols([1.05, 0.95, 0.82], gap="medium")
    with left:
        md(section("24-hour forecast", "Six metrics · next 24 h"))
        rows = []
        for icon, label, key, unit, digits, column in METRIC_DEFS:
            rows.append(f'<div class="row glass"><div class="thumb">{icon}</div><div><div class="name">{label}</div>'
                        f'<div class="sub">next 24 h</div></div>{sparkline(last_24h(features, column), 84, 26)}'
                        f'<div class="val">{fmt(fc.get(key), digits)}<small>{unit}</small></div></div>')
        md('<div class="rows">' + "".join(rows) + "</div>")
        md(section("Alerts"))
        alert_blocks(state, compact=True)
    with center:
        st.markdown("")  # left open on purpose: this is where the city backdrop shows through
    with right:
        cond, icon = condition(state, fc) if fc else ("Awaiting the first run", "⏳")
        md(f'<div class="wx glass"><div class="label">Weather</div><div class="temp">{fmt(fc.get("temperature"))}°C '
           f'<span class="cicon">{icon}</span></div><div class="cond">{esc(cond)}</div><div class="date">{esc(date_line)}</div></div>')
        md('<div style="height:210px"></div>')
        map_src = b64_uri(ASSETS / "map_tile.png") if (ASSETS / "map_tile.png").exists() else ""
        map_img = f'<img src="{map_src}" alt="Map of Islamabad">' if map_src else ""
        md(f'<div class="map-card glass"><div class="map-title">Explore map</div><div class="map-wrap">{map_img}'
           f'<div class="pulse"></div><div class="pin"></div></div>'
           f'<div class="map-caption"><span>📍 {LANDMARK}</span><span>33.73° N, 73.04° E</span></div></div>')

    report = esc(state.get("weather_report") or "No report yet.").replace("\n", "<br>")
    headline = (f"{CITY}: {cond_text} heading into {date_line}" if fc
                else "Awaiting the first forecast run")
    md('<div class="paper"><div class="paper-head"><div class="kicker">The SkySense Daily · Weather desk</div>'
       f'<div class="headline">{esc(headline)}</div>'
       f'<div class="dateline">{esc(CITY)} · updated {esc(updated)}</div></div>'
       f'<div class="story">{report}</div></div>')

    models = [str(i.get("best_model")) for i in metrics.get("targets", {}).values()
              if isinstance(i, dict) and i.get("best_model")]
    if models:
        top = max(set(models), key=models.count)
        best_text = f"{top.replace('_', ' ').title()} · best on {models.count(top)} of {len(models)} targets"
    else:
        best_text = "not trained yet"
    n_fail = len(failed_calls(calls))
    shelf_items = [("🧠", "Best model", best_text, ""),
                   ("🤖", "Agent calls", f"{len(calls):,} logged", ""),
                   ("🚨", "Drift events", f"{len(drift):,} logged", "warn" if len(drift) else ""),
                   ("⚠️", "Failed calls", f"{n_fail:,} found", "bad" if n_fail else "")]
    md('<div class="shelf">' + "".join(
        f'<div class="pill {tone}"><span class="ico">{i}</span><b>{esc(l)}</b><small>{esc(s)}</small></div>'
        for i, l, s, tone in shelf_items) + "</div>")
    backdrop_note = " · AI-generated backdrop" if backdrop_file == "islamabad_bg.png" else ""
    md(f'<div class="shelf-foot"><span>⏱ Updated {esc(updated)} · 📍 {LANDMARK}, {esc(CITY)}{backdrop_note}</span>'
       f'<span>SkySense AI</span></div>')


def alert_blocks(state, compact=False):
    alerts = state.get("alerts") if isinstance(state.get("alerts"), dict) else {}
    briefing = alerts.get("combined_llm_alert")
    if briefing:
        md(alert("info", "Agent briefing", briefing))
    shown = 0
    for h in hazards:
        if isinstance(h, dict):
            title = f"{h.get('label', 'Hazard')} · {h.get('level', '')}"
            body = f"Forecast value: {h.get('value', '--')}" if not compact else ""
            if compact:
                title += f"  ·  {h.get('value', '--')}"
            md(alert(level_kind(h.get("level")), title, body))
            shown += 1
        else:
            md(alert("warn", "Hazard", h))
            shown += 1
    if not briefing and not shown:
        md(alert("ok", "No hazards", "Nothing unusual flagged for the next 24 hours."))


def page_agent():
    md(section("Agent activity", f"Updated {updated}"))
    failed = failed_calls(calls)
    agents = calls["agent"].nunique() if "agent" in calls else 0
    md(tiles([tile("🤖", f"{len(calls):,}", "Agent calls", "logged in agent_call_log.jsonl"),
              tile("⚠️", f"{len(failed):,}", "Failed calls", "status failed, error or timeout"),
              tile("🧩", f"{agents}", "Agents seen", "distinct agent names")]))
    md(section("Alerts"))
    alert_blocks(state)
    md(section("Recent agent calls", "last 20"))
    md(glass_table(calls, rows=20))


def page_eda():
    if features.empty:
        md(alert("info", "features.parquet not found", "Run the feature builder step of the pipeline first."))
        return
    df = features.copy()
    cols_ = [c for _, _, _, _, _, c in METRIC_DEFS if c in df]
    if "timestamp_utc" not in df:
        md(alert("warn", "No timestamp_utc column", "The EDA charts need a timestamp_utc column in features.parquet."))
        return
    df["time"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time")
    names = {c: label for _, label, _, _, _, c in METRIC_DEFS}
    metric = select("Metric", [names.get(c, c) for c in cols_]) if cols_ else None
    if metric is None:
        md(alert("warn", "No known metric columns", f"Found columns: {', '.join(df.columns)}"))
        return
    col = next(c for c in cols_ if names.get(c, c) == metric)
    md(section("Last 336 records", metric))
    chart(px.area(df.tail(336), x="time", y=col, labels={col: metric}))
    left, right = cols(2)
    with left:
        md(section("Distribution", metric))
        chart(px.histogram(df, x=col, labels={col: metric}))
    with right:
        md(section("Average by hour (PKT)", metric))
        hourly = df.groupby(df["time"].dt.tz_convert(PKT).dt.hour)[col].mean().reset_index()
        chart(px.bar(hourly, x="time", y=col, labels={"time": "hour", col: metric}))
    md(section("Correlation"))
    chart(px.imshow(df[cols_].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1))


def page_shap():
    images = sorted(SHAP_DIR.glob("*.png")) if SHAP_DIR.exists() else []
    if not images:
        md(alert("info", "No explanation plots yet", "Save SHAP or LIME plots as PNG files in reports/shap/."))
        return
    pick = st.selectbox("Explanation", images, format_func=lambda p: p.stem.replace("_", " "))
    st.image(str(pick), **WIDE)
    md('<div class="section-label" style="margin-top:12px"><span>Features with larger SHAP values moved the model\'s prediction more.</span></div>')


def page_drift():
    failed = failed_calls(calls)
    md(section("Drift & failures", "Model health and agent reliability"))
    md(tiles([tile("🚨", f"{len(drift):,}", "Drift log entries", "drift_log.jsonl"),
              tile("🤖", f"{len(calls):,}", "Agent calls", "agent_call_log.jsonl"),
              tile("⚠️", f"{len(failed):,}", "Failed calls", "see table below" if len(failed) else "none found")]))
    md(section("Drift events", "newest first"))
    md(glass_table(drift) if not drift.empty else alert("info", "No drift events logged yet", ""))
    md(section("Failed agent calls", "newest first"))
    md(glass_table(failed) if not failed.empty else alert("ok", "No failed calls found in the log", ""))
    md(section("Model metrics", "best model per target"))
    rows = [{"target": t, "model": i.get("best_model"), **(i.get("best_metrics", {}) if isinstance(i.get("best_metrics"), dict) else {})}
            for t, i in metrics.get("targets", {}).items() if isinstance(i, dict)]
    md(glass_table(pd.DataFrame(rows)) if rows else alert("info", "model_metrics.json not found or empty", ""))


# ----------------------------------------------------------------------------- app
BG_CSS, backdrop_file = backdrop()
st.markdown(f"<style>{CSS.replace('__BG__', BG_CSS)}</style>", unsafe_allow_html=True)

state = load_json(LOGS / "latest_agent_state.json")
calls = load_jsonl(LOGS / "agent_call_log.jsonl")
drift = load_jsonl(LOGS / "drift_log.jsonl")
metrics = load_json(METRICS)
features = load_features()
fc = state.get("forecasts", {}) if isinstance(state.get("forecasts"), dict) else {}
hazards = state.get("hazards") if isinstance(state.get("hazards"), list) else []
_ts = run_time(state)
updated = _ts.astimezone(PKT).strftime("%d %b, %I:%M %p PKT") if _ts else "time unknown"
cond_text = condition(state, fc)[0]

page = top_bar(PAGES[0])
if page == PAGES[0]:
    page_forecast()
elif page == PAGES[1]:
    page_agent()
elif page == PAGES[2]:
    page_eda()
elif page == PAGES[3]:
    page_shap()
else:
    page_drift()
