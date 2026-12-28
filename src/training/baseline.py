
"""
SkySense AI - Baseline Training and Evaluation

Compares:
1. Persistence baseline (previous 24-hour values)
2. Random Forest regression
3. Random Forest rain classification

Six regression targets and one classification target.

Run:
python -m src.training.baseline
"""

import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)


FEATURES_PATH = "data/processed/features.parquet"

# Six regression targets
REG_TARGETS = [
    "temperature",
    "humidity",
    "wind_speed",
    "aqi",
    "uv_index",
    "precipitation_mm"
]


def run(path=FEATURES_PATH, test_frac=0.2):

    # 1. Load processed dataset
    print("\n" + "=" * 55)
    print("SKYSENSE AI - BASELINE TRAINING")
    print("=" * 55)

    print("\n1. Loading processed features...")

    df = pd.read_parquet(path)

    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    print("Dataset shape:", df.shape)

    # 2. Validate required columns
    print("\n2. Validating target columns...")

    target_cols = [
        f"target_{col}_24h" for col in REG_TARGETS
    ] + ["target_rain_24h"]

    required_cols = target_cols + ["rain_mm", "timestamp_utc"]

    missing_cols = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}"
        )

    print("All seven targets are available.")

    # 3. Remove missing target values
    df = df.dropna(subset=target_cols).reset_index(drop=True)

    # 4. Select numerical input features
    feature_cols = [
        col
        for col in df.select_dtypes(include="number").columns
        if not col.startswith("target_")
    ]

    print("\n3. Dataset information")
    print("Total rows:", len(df))
    print("Input features:", len(feature_cols))
    print("Regression targets:", len(REG_TARGETS))
    print("Classification targets: 1")

    # 5. Chronological train-test split
    print("\n4. Performing chronological split...")

    split = int(len(df) * (1 - test_frac))

    purge = 24

    train = df.iloc[:split - purge].copy()
    test = df.iloc[split:].copy()

    if len(train) == 0 or len(test) == 0:
        raise ValueError("Insufficient rows for train/test split.")

    print("Training rows:", len(train))
    print("Purged rows:", purge)
    print("Testing rows:", len(test))

    print("Training period:",
          train["timestamp_utc"].min(),
          "to",
          train["timestamp_utc"].max())

    print("Testing period:",
          test["timestamp_utc"].min(),
          "to",
          test["timestamp_utc"].max())

    # 6. Calculate previous 24-hour rainfall
    # Used only for precipitation persistence.
    # This is not added as a new model input feature.

    precipitation_history = (
        df["rain_mm"]
        .rolling(window=24, min_periods=24)
        .sum()
    )

    # 7. Regression: Persistence vs Random Forest
    print("\n" + "=" * 55)
    print("5. REGRESSION RESULTS")
    print("=" * 55)

    results = []

    for target in REG_TARGETS:

        target_column = f"target_{target}_24h"

        y_train = train[target_column]
        y_test = test[target_column]

        # Persistence baseline
        if target == "precipitation_mm":

            persistence_pred = (
                precipitation_history.iloc[split:].to_numpy()
            )

        else:

            # Current value is the value from 24 hours
            # before the forecast's target time.
            persistence_pred = test[target].to_numpy()

        if pd.isna(persistence_pred).any():
            raise ValueError(
                f"Missing persistence values for {target}"
            )

        persistence_mae = mean_absolute_error(
            y_test,
            persistence_pred
        )

        persistence_rmse = mean_squared_error(
            y_test,
            persistence_pred
        ) ** 0.5

        # Random Forest regression
        model = RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=42
        )

        model.fit(
            train[feature_cols],
            y_train
        )

        predictions = model.predict(
            test[feature_cols]
        )

        rf_mae = mean_absolute_error(
            y_test,
            predictions
        )

        rf_rmse = mean_squared_error(
            y_test,
            predictions
        ) ** 0.5

        rf_r2 = r2_score(
            y_test,
            predictions
        )

        improvement = (
            (persistence_mae - rf_mae)
            / persistence_mae * 100
            if persistence_mae != 0 else 0
        )

        results.append({
            "Target": target,
            "Persistence MAE": persistence_mae,
            "Persistence RMSE": persistence_rmse,
            "RF MAE": rf_mae,
            "RF RMSE": rf_rmse,
            "RF R2": rf_r2,
            "Improvement %": improvement
        })

    results_df = pd.DataFrame(results)

    print("\n")
    print(results_df.round(3).to_string(index=False))

    # 8. Rain classification
    print("\n" + "=" * 55)
    print("6. RAIN CLASSIFICATION")
    print("=" * 55)

    y_train = train["target_rain_24h"]
    y_test = test["target_rain_24h"]

    print("Training rain rate:", round(y_train.mean(), 3))
    print("Testing rain rate:", round(y_test.mean(), 3))

    if y_train.nunique() < 2:

        print("Classifier skipped: training has only one class.")

    else:

        classifier = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        )

        classifier.fit(
            train[feature_cols],
            y_train
        )

        probabilities = classifier.predict_proba(
            test[feature_cols]
        )

        positive_index = list(classifier.classes_).index(1)

        probabilities = probabilities[:, positive_index]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        print("\nClassification metrics:")

        if y_test.nunique() == 2:

            auc = roc_auc_score(
                y_test,
                probabilities
            )

            print(f"ROC-AUC: {auc:.3f}")

        else:

            print("ROC-AUC: Not available (only one test class)")

        print(f"F1 Score: {f1:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

    print("\n" + "=" * 55)
    print("BASELINE TRAINING COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    run()
