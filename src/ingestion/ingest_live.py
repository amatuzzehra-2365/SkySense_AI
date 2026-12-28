import os
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
AQICN_API_KEY = os.getenv("AQICN_API_KEY")
CITY_NAME = os.getenv("CITY_NAME", "Islamabad")
CITY_LAT = float(os.getenv("CITY_LAT", "33.6844"))
CITY_LON = float(os.getenv("CITY_LON", "73.0479"))

RAW_PATH = Path("data/raw/history/hourly_raw.parquet")


def fetch_openweather(lat: float, lon: float, api_key: str) -> dict:
    """Fetch current weather from OpenWeather API."""
    if not api_key:
        raise ValueError("OPENWEATHER_API_KEY is missing in .env")

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": lat, "lon": lon, "appid": api_key, "units": "metric"}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    rain_1h = data.get("rain", {}).get("1h", 0.0)
    wind = data.get("wind", {})
    main = data.get("main", {})

    return {
        "temperature": main.get("temp"),
        "humidity": main.get("humidity"),
        "rain_mm": float(rain_1h),
        "pressure": main.get("pressure"),
        "wind_speed": wind.get("speed"),
        "wind_direction": wind.get("deg"),  # degrees 0-360
        "ow_status": "ok",
    }


def fetch_aqicn(lat: float, lon: float, api_key: str) -> dict:
    """Fetch current air quality from AQICN API."""
    if not api_key:
        raise ValueError("AQICN_API_KEY is missing in .env")

    url = f"https://api.waqi.info/feed/geo:{lat};{lon}/"
    params = {"token": api_key}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    if payload.get("status") != "ok":
        raise RuntimeError(f"AQICN returned status: {payload.get('status')}")

    data = payload.get("data", {})
    iaqi = data.get("iaqi", {})

    def _val(key: str):
        v = iaqi.get(key, {}).get("v")
        return float(v) if isinstance(v, (int, float)) else None

    aqi_raw = data.get("aqi")
    aqi = float(aqi_raw) if isinstance(aqi_raw, (int, float)) else None

    return {
        "aqi": aqi,
        "pm25": _val("pm25"),
        "pm10": _val("pm10"),
        "uv_index": _val("uv"),  # AQICN may omit UV depending on station
        "aq_status": "ok",
    }


def fuse_and_align(ow_data: dict, aq_data: dict) -> pd.DataFrame:
    """Fuse OpenWeather and AQICN into a single UTC hour-aligned record."""
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    record = {
        "timestamp_utc": pd.Timestamp(now_utc),
        "temperature": ow_data.get("temperature"),
        "humidity": ow_data.get("humidity"),
        "rain_mm": ow_data.get("rain_mm", 0.0),
        "pressure": ow_data.get("pressure"),
        "wind_speed": ow_data.get("wind_speed"),
        "wind_direction": ow_data.get("wind_direction"),
        "pm25": aq_data.get("pm25"),
        "pm10": aq_data.get("pm10"),
        "aqi": aq_data.get("aqi"),
        "uv_index": aq_data.get("uv_index"),
    }
    return pd.DataFrame([record])


def append_to_raw_store(new_row: pd.DataFrame, path: Path = RAW_PATH) -> pd.DataFrame:
    """Append new hourly row locally and deduplicate by timestamp_utc."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        df = pd.read_parquet(path)
        combined = pd.concat([df, new_row], ignore_index=True)
    else:
        combined = new_row.copy()

    combined["timestamp_utc"] = pd.to_datetime(combined["timestamp_utc"], utc=True)
    combined = (
        combined.sort_values("timestamp_utc")
        .drop_duplicates(subset=["timestamp_utc"], keep="last")
        .reset_index(drop=True)
    )
    combined.to_parquet(path, index=False)
    return combined


def main():
    print(f"Fetching live data for {CITY_NAME} ({CITY_LAT}, {CITY_LON})...")
    ow_data = fetch_openweather(CITY_LAT, CITY_LON, OPENWEATHER_API_KEY)
    aq_data = fetch_aqicn(CITY_LAT, CITY_LON, AQICN_API_KEY)

    new_row = fuse_and_align(ow_data, aq_data)
    updated_df = append_to_raw_store(new_row)

    print("Saved fused record:")
    print(new_row.to_string(index=False))
    print(f"\nTotal rows in {RAW_PATH}: {len(updated_df)}")


if __name__ == "__main__":
    main()