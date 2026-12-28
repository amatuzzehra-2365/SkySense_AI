import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

LAT = os.getenv("CITY_LAT")
LON = os.getenv("CITY_LON")
TOKEN = os.getenv("AQICN_API_KEY")
RAW_DIR = Path("data/raw/aqicn")


def fetch_with_retry(url, params, retries=3, wait=5):
    """Call an API with timeout and simple retry."""
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=15)
            r.raise_for_status()
            data = r.json()
            # AQICN returns HTTP 200 even for errors, so check its own status field
            if data.get("status") != "ok":
                raise requests.RequestException(f"AQICN status: {data.get('status')} {data.get('data')}")
            return data
        except requests.RequestException as e:
            print(f"Attempt {attempt}/{retries} failed: {e}")
            if attempt == retries:
                raise
            time.sleep(wait)


def fetch_current_aqi():
    return fetch_with_retry(
        f"https://api.waqi.info/feed/geo:{LAT};{LON}/",
        {"token": TOKEN},
    )


def save_raw(data):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = RAW_DIR / f"current_{stamp}.json"
    path.write_text(json.dumps(data, indent=2))
    return path


def pollutant(iaqi, name):
    """Return a pollutant value, or None if this station does not report it."""
    return iaqi.get(name, {}).get("v")


def extract_record(data):
    """Pick only the fields we need from the raw response."""
    d = data["data"]
    iaqi = d.get("iaqi", {})
    return {
        "timestamp_utc": d["time"]["iso"],
        "station": d.get("city", {}).get("name"),
        "aqi": d.get("aqi"),
        "pm25": pollutant(iaqi, "pm25"),
        "pm10": pollutant(iaqi, "pm10"),
        "o3": pollutant(iaqi, "o3"),
        "no2": pollutant(iaqi, "no2"),
        "so2": pollutant(iaqi, "so2"),
        "co": pollutant(iaqi, "co"),
    }


if __name__ == "__main__":
    raw = fetch_current_aqi()
    print("Saved raw:", save_raw(raw))
    print(extract_record(raw))