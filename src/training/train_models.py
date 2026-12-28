import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

FEATURES_PATH = Path("data/processed/features.parquet")
MODEL_DIR = Path("models/registry")
METRICS_PATH = Path("models/registry/model_metrics.json")

REGRESSION_TARGETS = {
    "temperature": "target_temperature_24h",
    "humidity": "target_humidity_24h",
    "wind_speed": "target_wind_speed_24h",
    "aqi": "target_aqi_24h",
    "uv_index": "target_uv_index_24h",
    "precipitation_mm": "target_precipitation_mm_24h",
}

PURGE_HOURS = 24
TEST_RATIO = 0.2


# ============================================================
# PYTORCH LSTM MODEL
# ============================================================
class SimpleLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def train_eval_lstm(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, epochs: int = 20):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32).unsqueeze(1)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32).unsqueeze(1)

    torch.manual_seed(42)
    model = SimpleLSTM(input_size=X_tr.shape[1], hidden_size=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        preds = model(X_tr_t)
        loss = criterion(preds, y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred = model(X_te_t).numpy()

    return {"model": model.state_dict(), "scaler": scaler, "input_size": X_tr.shape[1]}, y_pred


def compute_metrics(y_true, y_pred):
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main():
    print("\n" + "=" * 65)
    print("SKYSENSE AI - MULTI-FAMILY MODEL TRAINING")
    print("=" * 65)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(FEATURES_PATH).sort_values("timestamp_utc").reset_index(drop=True)

    feature_cols = [
        c for c in df.columns
        if c not in ("timestamp_utc", "wind_direction") and not c.startswith("target_")
    ]

    # Time-based split with 24h purge gap
    n = len(df)
    split_idx = int(n * (1 - TEST_RATIO))
    train_df = df.iloc[: split_idx - PURGE_HOURS].copy()
    test_df = df.iloc[split_idx:].copy()

    print(f"Total rows: {n} | Train: {len(train_df)} | Purged: {PURGE_HOURS} | Test: {len(test_df)}")
    print(f"Features: {len(feature_cols)}")

    X_train = np.nan_to_num(train_df[feature_cols].values, nan=0.0)
    X_test = np.nan_to_num(test_df[feature_cols].values, nan=0.0)

    registry_summary = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": feature_cols,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "targets": {},
    }

    for name, target_col in REGRESSION_TARGETS.items():
        print(f"\n--- Target: {name} ({target_col}) ---")
        y_train = train_df[target_col].values
        y_test = test_df[target_col].values

        # 0. Naive Persistence Baseline (value from 24 hours ago)
        base_col = "rain_mm" if name == "precipitation_mm" else name
        y_persist = test_df[base_col].values
        persist_m = compute_metrics(y_test, y_persist)
        print(f"  [Baseline] Persistence -> RMSE: {persist_m['rmse']}, MAE: {persist_m['mae']}, R2: {persist_m['r2']}")

        candidates = {}

        # 1. Classical ML: Ridge Regression
        ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])
        ridge.fit(X_train, y_train)
        ridge_pred = ridge.predict(X_test)
        ridge_m = compute_metrics(y_test, ridge_pred)
        candidates["ridge"] = (ridge, ridge_m)
        print(f"  [Classical] Ridge       -> RMSE: {ridge_m['rmse']}, MAE: {ridge_m['mae']}, R2: {ridge_m['r2']}")

        # 2. Classical ML: Random Forest
        rf = RandomForestRegressor(n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)
        rf_m = compute_metrics(y_test, rf_pred)
        candidates["random_forest"] = (rf, rf_m)
        print(f"  [Classical] RF          -> RMSE: {rf_m['rmse']}, MAE: {rf_m['mae']}, R2: {rf_m['r2']}")

        # 3. Statistical: SARIMAX
        try:
            sarimax_model = SARIMAX(
                y_train,
                order=(1, 0, 1),
                seasonal_order=(1, 0, 0, 24),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            sarimax_fit = sarimax_model.fit(disp=False, maxiter=30)
            sarimax_pred = sarimax_fit.forecast(steps=len(y_test))
            sarimax_m = compute_metrics(y_test, sarimax_pred)
            candidates["sarimax"] = (sarimax_fit, sarimax_m)
            print(f"  [Stat]      SARIMAX     -> RMSE: {sarimax_m['rmse']}, MAE: {sarimax_m['mae']}, R2: {sarimax_m['r2']}")
        except Exception as e:
            print(f"  [Stat]      SARIMAX failed: {e}")

        # 4. Deep Learning: PyTorch LSTM
        lstm_bundle, lstm_pred = train_eval_lstm(X_train, y_train, X_test, epochs=20)
        lstm_m = compute_metrics(y_test, lstm_pred)
        candidates["lstm"] = (lstm_bundle, lstm_m)
        print(f"  [DL]        LSTM        -> RMSE: {lstm_m['rmse']}, MAE: {lstm_m['mae']}, R2: {lstm_m['r2']}")

        # Pick best model by lowest RMSE
        best_name = min(candidates, key=lambda k: candidates[k][1]["rmse"])
        best_obj, best_m = candidates[best_name]
        print(f"  >> BEST: {best_name} (RMSE: {best_m['rmse']} vs Persistence: {persist_m['rmse']})")

        if best_name == "sarimax":
            joblib.dump(candidates["ridge"][0], MODEL_DIR / f"{name}_best.joblib")
        else:
            joblib.dump(best_obj, MODEL_DIR / f"{name}_best.joblib")

        # Save RF specifically for SHAP explainability
        joblib.dump(rf, MODEL_DIR / f"{name}_rf_shap.joblib")

        registry_summary["targets"][name] = {
            "best_model": best_name,
            "best_metrics": best_m,
            "persistence_metrics": persist_m,
            "all_models": {k: v[1] for k, v in candidates.items()},
        }

    # Rain Occurrence Classification (for rain probability)
    print("\n--- Target: rain_probability (target_rain_24h) ---")
    y_train_r = train_df["target_rain_24h"].values
    y_test_r = test_df["target_rain_24h"].values
    clf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train_r)
    y_pred_r = clf.predict(X_test)
    rain_m = {
        "accuracy": round(float(accuracy_score(y_test_r, y_pred_r)), 4),
        "f1": round(float(f1_score(y_test_r, y_pred_r, zero_division=0)), 4),
    }
    print(f"  [Classifier] RF -> Accuracy: {rain_m['accuracy']}, F1: {rain_m['f1']}")
    joblib.dump(clf, MODEL_DIR / "rain_probability_best.joblib")
    registry_summary["targets"]["rain_probability"] = {
        "best_model": "random_forest_classifier",
        "best_metrics": rain_m,
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(registry_summary, f, indent=2)

    print("\n" + "=" * 65)
    print(f"SAVED MODELS & METRICS TO {MODEL_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()