
"""
Download historical hourly weather and air-quality data
for Islamabad using Open-Meteo APIs.

Run:
python -m src.ingestion.backfill --days 90
"""

import os
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

# Islamabad coordinates from .env
LAT = os.getenv("CITY_LAT")
LON = os.getenv("CITY_LON")

# API endpoints
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# Output location
OUTPUT_PATH = Path("data/raw/history/hourly_raw.parquet")


def fetch_data(url, params):
    """Fetch data from Open-Meteo with basic retries."""

    for attempt in range(1, 4):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=60
            )

            response.raise_for_status()
            return response.json()

        except requests.RequestException as error:
            print(f"Attempt {attempt}/3 failed: {error}")

            if attempt == 3:
                raise

    return None


def get_date_range(days):
    """Create a historical date range in UTC."""

    # Keep a five-day buffer for historical archive updates.
    end_date = datetime.now(timezone.utc).date() - timedelta(days=5)
    start_date = end_date - timedelta(days=days - 1)

    return start_date.isoformat(), end_date.isoformat()


def fetch_weather(start_date, end_date):
    """Download hourly historical weather data."""

    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "rain,"
            "surface_pressure,"
            "wind_speed_10m"
        ),
        "timezone": "UTC"
    }

    print("\nDownloading historical weather data...")

    data = fetch_data(WEATHER_URL, params)

    hourly = data["hourly"]

    df = pd.DataFrame({
        "timestamp_utc": hourly["time"],
        "temperature": hourly["temperature_2m"],
        "humidity": hourly["relative_humidity_2m"],
        "rain_mm": hourly["rain"],
        "pressure": hourly["surface_pressure"],
        "wind_speed": hourly["wind_speed_10m"]
    })

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True
    )

    print("Weather rows:", len(df))

    return df


def fetch_air_quality(start_date, end_date):
    """Download hourly historical air-quality data."""

    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": (
            "pm2_5,"
            "pm10,"
            "us_aqi,"
            "uv_index"
        ),
        "timezone": "UTC"
    }

    print("\nDownloading historical air-quality data...")

    data = fetch_data(AIR_URL, params)

    hourly = data["hourly"]

    df = pd.DataFrame({
        "timestamp_utc": hourly["time"],
        "pm25": hourly["pm2_5"],
        "pm10": hourly["pm10"],
        "aqi": hourly["us_aqi"],
        "uv_index": hourly["uv_index"]
    })

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True
    )

    print("Air-quality rows:", len(df))

    return df


def run(days=90):
    """Download, combine and save historical data."""

    if not LAT or not LON:
        raise ValueError(
            "CITY_LAT or CITY_LON missing in .env file."
        )

    start_date, end_date = get_date_range(days)

    print("\n========== SKYSENSE BACKFILL ==========")
    print("Location: Islamabad")
    print("Start date:", start_date)
    print("End date:", end_date)

    # Step 1: Fetch weather
    weather_df = fetch_weather(start_date, end_date)

    # Step 2: Fetch air quality
    air_df = fetch_air_quality(start_date, end_date)

    # Step 3: Combine both datasets by timestamp
    df = pd.merge(
        weather_df,
        air_df,
        on="timestamp_utc",
        how="outer"
    )

    # Step 4: Sort chronologically
    df = df.sort_values("timestamp_utc")
    df = df.drop_duplicates(
        subset=["timestamp_utc"]
    ).reset_index(drop=True)

    # Step 5: Create output directory
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Step 6: Save as Parquet
    df.to_parquet(OUTPUT_PATH, index=False)

    print("\n========== BACKFILL SUMMARY ==========")
    print("Total rows:", len(df))
    print("Total columns:", len(df.columns))
    print("\nMissing values:")
    print(df.isna().sum())

    print("\nSaved successfully:", OUTPUT_PATH)
    print("\nFirst five rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--days",
        type=int,
        default=90,
        help="Number of historical days to download"
    )

    args = parser.parse_args()

    if args.days < 1:
        parser.error("--days must be at least 1")

    run(days=args.days)
