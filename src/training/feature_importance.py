
"""
SkySense AI - Random Forest Feature Importance Analysis.

Trains one Random Forest regression model for each of the
five 24-hour prediction targets and extracts feature importance.

Run:
python -m src.training.feature_importance
"""

from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

FEATURES_PATH = "data/processed/features.parquet"

OUTPUT_DIR = Path("reports/feature_importance")

REG_TARGETS = [
    "temperature",
    "humidity",
    "wind_speed",
    "aqi",
    "uv_index"
]

TOP_N = 15


# --------------------------------------------------
# 2. Main function
# --------------------------------------------------

def run(path=FEATURES_PATH, test_frac=0.2):

    print("Loading processed features...")

    df = pd.read_parquet(path)

    # Remove rows with missing target values
    target_cols = [
        f"target_{col}_24h" for col in REG_TARGETS
    ]

    df = df.dropna(subset=target_cols)

    # Select numerical input features only.
    # Exclude all prediction target columns.
    feature_cols = [
        col
        for col in df.select_dtypes(include="number").columns
        if not col.startswith("target_")
    ]

    print("Total rows:", len(df))
    print("Input features:", len(feature_cols))

    # --------------------------------------------------
    # 3. Chronological train/test split
    # --------------------------------------------------

    split = int(len(df) * (1 - test_frac))

    # Same 24-hour purge as baseline.py
    train = df.iloc[:split - 24]
    test = df.iloc[split:]

    print("Training rows:", len(train))
    print("Purged rows:", 24)
    print("Testing rows:", len(test))

    # --------------------------------------------------
    # 4. Create output directory
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 5. Train models and calculate importance
    # --------------------------------------------------

    for target in REG_TARGETS:

        print("\n" + "=" * 55)
        print(f"FEATURE IMPORTANCE: {target.upper()}")
        print("=" * 55)

        target_col = f"target_{target}_24h"

        X_train = train[feature_cols]
        y_train = train[target_col]

        # Same Random Forest configuration as baseline.py
        model = RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=42
        )

        print("Training Random Forest...")

        model.fit(X_train, y_train)

        # Extract feature importance
        importance_df = pd.DataFrame({
            "Feature": feature_cols,
            "Importance": model.feature_importances_
        })

        # Sort from highest to lowest importance
        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).reset_index(drop=True)

        # --------------------------------------------------
        # 6. Display top features
        # --------------------------------------------------

        top_features = importance_df.head(TOP_N)

        print(f"\nTop {TOP_N} important features:")

        print(
            top_features.to_string(
                index=False,
                formatters={
                    "Importance": "{:.5f}".format
                }
            )
        )

        # --------------------------------------------------
        # 7. Save complete importance table
        # --------------------------------------------------

        csv_path = OUTPUT_DIR / f"{target}_importance.csv"

        importance_df.to_csv(
            csv_path,
            index=False
        )

        print(f"\nCSV saved: {csv_path}")

        # --------------------------------------------------
        # 8. Generate feature importance chart
        # --------------------------------------------------

        # Reverse order so the highest feature appears on top
        plot_data = top_features.iloc[::-1]

        plt.figure(figsize=(10, 7))

        plt.barh(
            plot_data["Feature"],
            plot_data["Importance"]
        )

        plt.xlabel("Feature Importance Score")
        plt.ylabel("Features")

        plt.title(
            f"Top {TOP_N} Feature Importances - "
            f"{target.replace('_', ' ').title()}"
        )

        plt.tight_layout()

        # Save chart
        chart_path = OUTPUT_DIR / f"{target}_importance.png"

        plt.savefig(
            chart_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Chart saved: {chart_path}")

    print("\n" + "=" * 55)
    print("FEATURE IMPORTANCE ANALYSIS COMPLETED!")
    print("=" * 55)

    print(f"\nAll outputs saved in: {OUTPUT_DIR}")


# --------------------------------------------------
# 9. Entry point
# --------------------------------------------------

if __name__ == "__main__":
    run()
