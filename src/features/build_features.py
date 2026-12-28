import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# 1. FILE PATHS
# ============================================================

RAW_PATH = Path("data/raw/history/hourly_raw.parquet")
OUTPUT_PATH = Path("data/processed/features.parquet")
INFERENCE_OUTPUT_PATH = Path("data/processed/inference_features.parquet")

LOCAL_TIMEZONE = "Asia/Karachi"


# ============================================================
# 2. REQUIRED COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "timestamp_utc",
    "temperature",
    "humidity",
    "rain_mm",
    "pressure",
    "wind_speed",
    "pm25",
    "pm10",
    "aqi",
    "uv_index",
]

OPTIONAL_COLUMNS = [
    "wind_direction",
]

NUMERIC_COLUMNS = [
    "temperature",
    "humidity",
    "rain_mm",
    "pressure",
    "wind_speed",
    "pm25",
    "pm10",
    "aqi",
    "uv_index",
]

LAG_COLUMNS = NUMERIC_COLUMNS


# ============================================================
# 3. TARGET COLUMNS
# ============================================================

REGRESSION_TARGETS = [
    "target_temperature_24h",
    "target_humidity_24h",
    "target_wind_speed_24h",
    "target_aqi_24h",
    "target_uv_index_24h",
    "target_precipitation_mm_24h",
]

OPTIONAL_TARGETS = [
    "target_wind_dir_sin_24h",
    "target_wind_dir_cos_24h",
]

CLASSIFICATION_TARGETS = [
    "target_rain_24h",
]

TARGET_COLUMNS = REGRESSION_TARGETS + CLASSIFICATION_TARGETS


# ============================================================
# 4. MAIN FEATURE ENGINEERING FUNCTION
# ============================================================

def build_features():
    print("\n" + "=" * 60)
    print("SKYSENSE AI - FEATURE ENGINEERING")
    print("=" * 60)

    # 1. Load raw data
    print("\n1. Loading historical dataset...")
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

    df = pd.read_parquet(RAW_PATH)
    print("Original dataset shape:", df.shape)

    # 2. Validate required columns
    print("\n2. Validating required columns...")
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    for col in OPTIONAL_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    keep_cols = REQUIRED_COLUMNS + OPTIONAL_COLUMNS
    df = df[keep_cols].copy()
    print("All required columns are available.")

    # 3. Clean timestamps
    print("\n3. Cleaning timestamps...")
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    print("Invalid timestamps:", df["timestamp_utc"].isna().sum())
    df = df.dropna(subset=["timestamp_utc"])

    duplicate_count = df["timestamp_utc"].duplicated().sum()
    print("Duplicate timestamps:", duplicate_count)
    df = df.drop_duplicates(subset=["timestamp_utc"], keep="last")
    df = df.sort_values("timestamp_utc").set_index("timestamp_utc")

    # 4. Continuous hourly grid
    print("\n4. Checking hourly frequency...")
    original_rows = len(df)
    df = df.asfreq("h")
    print("Rows introduced by hourly alignment:", len(df) - original_rows)
    print("Hourly dataset shape:", df.shape)

    # 5. Convert numerical columns
    for col in NUMERIC_COLUMNS + OPTIONAL_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 6. Handle missing values
    print("\n5. Handling missing values...")
    print("Missing values before imputation:\n", df[NUMERIC_COLUMNS + OPTIONAL_COLUMNS].isna().sum())

    interpolation_columns = [
        "temperature", "humidity", "pressure", "wind_speed",
        "pm25", "pm10", "aqi", "uv_index",
    ]
    df[interpolation_columns] = df[interpolation_columns].interpolate(
        method="time", limit=2, limit_area="inside"
    )

    # Convert UTC to local time early so we can impute missing UV by local hour median
    local_time = df.index.tz_convert(LOCAL_TIMEZONE)
    df["hour"] = local_time.hour
    df["day"] = local_time.day
    df["month"] = local_time.month
    df["day_of_week"] = local_time.dayofweek

    # Fallback imputation for uv_index (live AQICN/OpenWeather free tier may omit UV)
    if df["uv_index"].isna().any():
        hour_uv_median = df.groupby("hour")["uv_index"].transform("median")
        df["uv_index"] = df["uv_index"].fillna(hour_uv_median).fillna(0.0)

    print("Missing values after imputation:\n", df[NUMERIC_COLUMNS + OPTIONAL_COLUMNS].isna().sum())

    # 7. Cyclical time features
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # 8. Cyclical wind direction encoding (0-360 deg -> sin/cos)
    # Historical rows without wind_direction get 0.0 placeholders + flag
    df["wind_dir_available"] = df["wind_direction"].notna().astype("int8")
    wind_rad = np.deg2rad(df["wind_direction"].fillna(0.0))
    df["wind_dir_sin"] = np.sin(wind_rad)
    df["wind_dir_cos"] = np.cos(wind_rad)

    # 9. Lag features
    lag_periods = [1, 3, 6, 12, 24]
    for col in LAG_COLUMNS:
        for lag in lag_periods:
            df[f"{col}_lag_{lag}h"] = df[col].shift(lag)

    # 10. Rolling averages (shift(1) prevents leakage)
    for col in LAG_COLUMNS:
        df[f"{col}_rolling_6h"] = df[col].shift(1).rolling(window=6, min_periods=6).mean()
        df[f"{col}_rolling_24h"] = df[col].shift(1).rolling(window=24, min_periods=24).mean()

    # 11. Rate-of-change features
    for col in LAG_COLUMNS:
        df[f"{col}_change_1h"] = df[col].diff(periods=1)

    # 12. 24-hour regression targets
    target_mapping = {
        "temperature": "target_temperature_24h",
        "humidity": "target_humidity_24h",
        "wind_speed": "target_wind_speed_24h",
        "aqi": "target_aqi_24h",
        "uv_index": "target_uv_index_24h",
    }
    for source_col, target_col in target_mapping.items():
        df[target_col] = df[source_col].shift(-24)

    # Optional wind direction targets (only populated when live wind_direction exists)
    df["target_wind_dir_sin_24h"] = np.where(
        df["wind_direction"].shift(-24).notna(),
        df["wind_dir_sin"].shift(-24),
        np.nan,
    )
    df["target_wind_dir_cos_24h"] = np.where(
        df["wind_direction"].shift(-24).notna(),
        df["wind_dir_cos"].shift(-24),
        np.nan,
    )

    # 13. 24-hour precipitation amount target
    future_rain = df["rain_mm"].shift(-1)
    df["target_precipitation_mm_24h"] = (
        future_rain.rolling(window=24, min_periods=24).sum().shift(-23)
    )

    # 14. Rain occurrence classification target
    df["target_rain_24h"] = np.where(
        df["target_precipitation_mm_24h"].notna(),
        (df["target_precipitation_mm_24h"] > 0).astype("int8"),
        np.nan,
    )

    # 15. Separate features and targets
    feature_columns = [
        col for col in df.columns
        if not col.startswith("target_") and col != "wind_direction"
    ]

    # 16. Separate training and inference datasets
    feature_complete = df[feature_columns].notna().all(axis=1)
    target_complete = df[TARGET_COLUMNS].notna().all(axis=1)

    training_df = df.loc[feature_complete & target_complete].copy()
    if training_df.empty:
        raise ValueError("No complete training rows available.")

    training_df["target_rain_24h"] = training_df["target_rain_24h"].astype("int8")

    last_training_timestamp = training_df.index.max()
    inference_mask = (
        feature_complete
        & df[TARGET_COLUMNS].isna().any(axis=1)
        & (df.index > last_training_timestamp)
    )
    inference_df = df.loc[inference_mask, feature_columns].copy()

    # Keep raw wind_direction in inference_df for dashboard display if needed
    inference_df["wind_direction_deg"] = df.loc[inference_mask, "wind_direction"]

    training_df = training_df.reset_index()
    inference_df = inference_df.reset_index()

    # 17. Save outputs
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    training_df.to_parquet(OUTPUT_PATH, index=False)
    inference_df.to_parquet(INFERENCE_OUTPUT_PATH, index=False)

    print("\n" + "=" * 60)
    print("SKYSENSE AI - FEATURE ENGINEERING SUMMARY")
    print("=" * 60)
    print(f"Training dataset:  {training_df.shape}")
    print(f"Inference dataset: {inference_df.shape}")
    print(f"Input features:    {len(feature_columns)}")
    print(f"Missing in train:  {training_df[feature_columns + TARGET_COLUMNS].isna().sum().sum()}")
    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    build_features()