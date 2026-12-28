import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, TypedDict

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, StateGraph
from scipy.stats import ks_2samp

load_dotenv()

MODEL_DIR = Path("models/registry")
METRICS_PATH = MODEL_DIR / "model_metrics.json"
FEATURES_PATH = Path("data/processed/features.parquet")
INFERENCE_PATH = Path("data/processed/inference_features.parquet")

LOG_DIR = Path("data/logs")
FORECAST_LEDGER_PATH = LOG_DIR / "forecast_ledger.jsonl"
AGENT_CALL_LOG_PATH = LOG_DIR / "agent_call_log.jsonl"
DRIFT_LOG_PATH = LOG_DIR / "drift_log.jsonl"
LATEST_STATE_PATH = LOG_DIR / "latest_agent_state.json"

CITY_NAME = os.getenv("CITY_NAME", "Islamabad")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.1-8b-instant"

REGRESSION_TARGETS = [
    "temperature",
    "humidity",
    "wind_speed",
    "aqi",
    "uv_index",
    "precipitation_mm",
]

# Fixed hazard thresholds for Alert Agent
HAZARD_RULES = {
    "aqi": {"warn": 100, "critical": 150, "label": "Poor Air Quality (AQI)"},
    "temperature": {"warn": 35, "critical": 40, "label": "Extreme Heat (°C)"},
    "precipitation_mm": {"warn": 10, "critical": 25, "label": "Heavy Rainfall (mm)"},
    "humidity": {"warn": 80, "critical": 90, "label": "High Humidity (%)"},
    "uv_index": {"warn": 6, "critical": 8, "label": "High UV Index"},
    "wind_speed": {"warn": 10, "critical": 15, "label": "Strong Wind (m/s)"},
}


class SimpleLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class SkySenseState(TypedDict, total=False):
    run_timestamp: str
    city: str
    forecasts: Dict[str, Any]
    hazards: List[Dict[str, Any]]
    alerts: Dict[str, str]
    weather_report: str
    drift_events: List[Dict[str, Any]]
    retrain_needed: bool


def _append_jsonl(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _call_llm(agent_name: str, prompt: str, fallback_text: str) -> str:
    """Call Groq API and log prompt, response, latency, status, and failures."""
    start = time.time()
    status = "success"
    error_msg = None
    response_text = ""

    try:
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is missing in .env")
        client = Groq(api_key=GROQ_API_KEY)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=400,
        )
        response_text = completion.choices[0].message.content.strip()
    except Exception as e:
        status = "failed_fallback_used"
        error_msg = str(e)
        response_text = fallback_text

    latency_ms = round((time.time() - start) * 1000, 1)
    _append_jsonl(
        AGENT_CALL_LOG_PATH,
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "agent": agent_name,
            "model": GROQ_MODEL,
            "prompt": prompt,
            "response": response_text,
            "latency_ms": latency_ms,
            "status": status,
            "error": error_msg,
        },
    )
    return response_text


def _predict_single(model_obj, model_type: str, X_row: np.ndarray) -> float:
    if model_type == "lstm":
        scaler = model_obj["scaler"]
        model = SimpleLSTM(input_size=model_obj["input_size"], hidden_size=32)
        model.load_state_dict(model_obj["model"])
        model.eval()
        X_scaled = scaler.transform(X_row)
        X_t = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            return float(model(X_t).numpy()[0])
    return float(model_obj.predict(X_row)[0])


# ============================================================
# NODE 1: FORECAST AGENT
# ============================================================
def forecast_node(state: SkySenseState) -> SkySenseState:
    print("[Agent 1] Forecast Agent running...")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics_meta = json.load(f)

    feature_cols = metrics_meta["feature_columns"]
    inf_df = pd.read_parquet(INFERENCE_PATH).sort_values("timestamp_utc")
    latest_row = inf_df.iloc[[-1]].copy()

    # Ensure all expected feature columns exist
    for col in feature_cols:
        if col not in latest_row.columns:
            latest_row[col] = 0.0
    X_row = np.nan_to_num(latest_row[feature_cols].values, nan=0.0)

    forecasts = {}
    now_iso = datetime.now(timezone.utc).isoformat()

    for target in REGRESSION_TARGETS:
        model_info = metrics_meta["targets"][target]
        best_type = model_info["best_model"]
        model_path = MODEL_DIR / f"{target}_best.joblib"
        model_obj = joblib.load(model_path)

        val = _predict_single(model_obj, best_type, X_row)
        if target in ("humidity", "aqi", "uv_index", "precipitation_mm", "wind_speed"):
            val = max(0.0, val)
        if target == "humidity":
            val = min(100.0, val)

        forecasts[target] = round(val, 2)
        _append_jsonl(
            FORECAST_LEDGER_PATH,
            {
                "timestamp_utc": now_iso,
                "city": CITY_NAME,
                "metric": target,
                "model": best_type,
                "forecast_24h": round(val, 2),
            },
        )

    # Rain probability classifier
    clf = joblib.load(MODEL_DIR / "rain_probability_best.joblib")
    rain_prob = float(clf.predict_proba(X_row)[0][1]) * 100.0
    forecasts["rain_probability_pct"] = round(rain_prob, 1)

    # Wind direction (pass through latest available degree or N/A)
    wd = latest_row.get("wind_direction_deg")
    if wd is not None and pd.notna(wd.values[0]):
        forecasts["wind_direction_deg"] = round(float(wd.values[0]), 1)
    else:
        forecasts["wind_direction_deg"] = None

    _append_jsonl(
        FORECAST_LEDGER_PATH,
        {
            "timestamp_utc": now_iso,
            "city": CITY_NAME,
            "metric": "rain_probability_pct",
            "model": "random_forest_classifier",
            "forecast_24h": round(rain_prob, 1),
        },
    )

    state["run_timestamp"] = now_iso
    state["city"] = CITY_NAME
    state["forecasts"] = forecasts
    print("  Forecasts:", forecasts)
    return state


# ============================================================
# NODE 2: ALERT AGENT
# ============================================================
def alert_node(state: SkySenseState) -> SkySenseState:
    print("[Agent 2] Alert Agent running...")
    fc = state["forecasts"]
    hazards = []

    for metric, rule in HAZARD_RULES.items():
        val = fc.get(metric, 0.0)
        if val >= rule["critical"]:
            hazards.append({"metric": metric, "value": val, "level": "CRITICAL", "label": rule["label"]})
        elif val >= rule["warn"]:
            hazards.append({"metric": metric, "value": val, "level": "WARNING", "label": rule["label"]})

    state["hazards"] = hazards

    if not hazards:
        msg = "No hazardous weather or air-quality levels forecasted for the next 24 hours."
        state["alerts"] = {
            "general_public": msg,
            "sensitive_groups": msg,
            "outdoor_workers": msg,
        }
        return state

    hazard_summary = "; ".join(f"{h['label']}: {h['value']} ({h['level']})" for h in hazards)
    prompt = (
        f"City: {CITY_NAME}. Next 24-hour hazards detected: {hazard_summary}. "
        "Write 3 concise, actionable safety alerts (1-2 sentences each) for:\n"
        "1) General Public\n2) Sensitive Groups\n3) Outdoor Workers."
    )
    fallback = (
        f"Hazards detected in {CITY_NAME}: {hazard_summary}. "
        "General Public: limit unnecessary exposure. "
        "Sensitive Groups: stay indoors and monitor symptoms. "
        "Outdoor Workers: take frequent breaks and use protective gear."
    )
    llm_alert = _call_llm("alert_agent", prompt, fallback)
    state["alerts"] = {"combined_llm_alert": llm_alert, "summary": hazard_summary}
    return state


# ============================================================
# NODE 3: WEATHER REPORT AGENT
# ============================================================
def report_node(state: SkySenseState) -> SkySenseState:
    print("[Agent 3] Weather Report Agent running...")
    fc = state["forecasts"]
    hazards = state.get("hazards", [])
    hazard_str = "None" if not hazards else ", ".join(f"{h['label']} ({h['level']})" for h in hazards)

    prompt = (
        f"Write a brief, engaging news-style 24-hour weather and air-quality report for {CITY_NAME} "
        f"based on this forecast: Temperature {fc['temperature']}°C, Humidity {fc['humidity']}%, "
        f"AQI {fc['aqi']}, UV Index {fc['uv_index']}, Wind Speed {fc['wind_speed']} m/s, "
        f"Precipitation {fc['precipitation_mm']} mm (Rain chance {fc['rain_probability_pct']}%). "
        f"Active hazards: {hazard_str}. Keep it under 120 words."
    )
    fallback = (
        f"{CITY_NAME} 24-Hour Outlook: Expect temperatures around {fc['temperature']}°C with "
        f"{fc['humidity']}% humidity and winds near {fc['wind_speed']} m/s. Air quality is forecasted "
        f"at an AQI of {fc['aqi']} with a UV index of {fc['uv_index']}. Rain chance stands at "
        f"{fc['rain_probability_pct']}% ({fc['precipitation_mm']} mm expected). Active hazards: {hazard_str}."
    )
    state["weather_report"] = _call_llm("weather_report_agent", prompt, fallback)
    return state


# ============================================================
# NODE 4: DRIFT AGENT
# ============================================================
def drift_node(state: SkySenseState) -> SkySenseState:
    print("[Agent 4] Drift Agent running...")
    train_df = pd.read_parquet(FEATURES_PATH)
    live_df = pd.read_parquet(INFERENCE_PATH)

    drift_events = []
    retrain_needed = False
    now_iso = datetime.now(timezone.utc).isoformat()
    check_cols = ["temperature", "humidity", "aqi", "wind_speed", "uv_index"]

    for col in check_cols:
        if col in train_df.columns and col in live_df.columns:
            tr_vals = train_df[col].dropna().values
            lv_vals = live_df[col].dropna().values
            if len(tr_vals) > 0 and len(lv_vals) > 0:
                stat, p_val = ks_2samp(tr_vals, lv_vals)
                is_drift = stat > 0.35
                action = "flag_retrain" if is_drift else "none"
                if is_drift:
                    retrain_needed = True

                event = {
                    "timestamp_utc": now_iso,
                    "metric": col,
                    "drift_type": "data_drift_ks",
                    "score": round(float(stat), 4),
                    "p_value": round(float(p_val), 4),
                    "threshold": 0.35,
                    "drift_detected": bool(is_drift),
                    "action_taken": action,
                }
                drift_events.append(event)
                _append_jsonl(DRIFT_LOG_PATH, event)

    state["drift_events"] = drift_events
    state["retrain_needed"] = retrain_needed
    print(f"  Drift check complete. Retrain needed: {retrain_needed}")
    return state


# ============================================================
# BUILD & RUN LANGGRAPH
# ============================================================
def build_graph():
    workflow = StateGraph(SkySenseState)
    workflow.add_node("forecast", forecast_node)
    workflow.add_node("alert", alert_node)
    workflow.add_node("report", report_node)
    workflow.add_node("drift", drift_node)

    workflow.set_entry_point("forecast")
    workflow.add_edge("forecast", "alert")
    workflow.add_edge("alert", "report")
    workflow.add_edge("report", "drift")
    workflow.add_edge("drift", END)
    return workflow.compile()


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    app = build_graph()
    final_state = app.invoke({})

    with open(LATEST_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(final_state, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("WEATHER REPORT:")
    print(final_state["weather_report"])
    print("=" * 60)
    print(f"Saved latest agent state & logs to {LOG_DIR}")


if __name__ == "__main__":
    main()