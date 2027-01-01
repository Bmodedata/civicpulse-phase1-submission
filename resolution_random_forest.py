
import duckdb
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from mlflow_tracking import log_model_run, RESOLUTION_EXPERIMENT

DATA_PATH = "data/warehouse/clean_dockets.parquet"

# 1. Load the prepared Phase 1 dataset.
con = duckdb.connect()

df = con.execute(
    """
    SELECT
        logged_ts,
        closed_ts,
        nature_clean,
        subdivision_clean,
        CONS_CAT,
        MODE,
        is_batch_closed,
        UPPER(TRIM(STATUS)) AS status
    FROM read_parquet(?)
    """,
    [DATA_PATH],
).fetchdf()

con.close()

# 2. Keep valid closed records in mapped subdivisions.
df = df[
    (df["status"] == "CLOSED")
    & (df["subdivision_clean"].notna())
    & (df["subdivision_clean"] != "Unallocated")
    & (df["logged_ts"].notna())
    & (df["closed_ts"].notna())
    & (df["closed_ts"] >= df["logged_ts"])
].copy()

# 3. Calculate resolution time in hours.
df["resolution_hours"] = (
    df["closed_ts"] - df["logged_ts"]
).dt.total_seconds() / 3600

df = df[
    (df["resolution_hours"] >= 0)
    & (df["nature_clean"].notna())
].copy()

# 4. Create features available at complaint intake.
df["intake_hour"] = df["logged_ts"].dt.hour
df["intake_day_of_week"] = df["logged_ts"].dt.day_of_week
df["intake_month"] = df["logged_ts"].dt.month

categorical_features = [
    "nature_clean",
    "subdivision_clean",
    "CONS_CAT",
    "MODE",
]

numeric_features = [
    "intake_hour",
    "intake_day_of_week",
    "intake_month",
]

for col in categorical_features:
    df[col] = df[col].fillna("UNKNOWN").astype(str).str.strip()
    df[col] = df[col].replace("", "UNKNOWN")

feature_columns = categorical_features + numeric_features
df = df.sort_values("logged_ts").reset_index(drop=True)


def run_random_forest(data, run_label):

    # 5. Chronological 80/20 split.
    split_index = int(len(data) * 0.8)

    train = data.iloc[:split_index].copy()
    test = data.iloc[split_index:].copy()

    X_train = train[feature_columns]
    X_test = test[feature_columns]

    y_train = train["resolution_hours"]
    y_test = test["resolution_hours"]

    # 6. Preprocess categorical and numeric features.
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical_features,
            ),
            (
                "numeric",
                SimpleImputer(strategy="median"),
                numeric_features,
            ),
        ]
    )

    # 7. Build and train the Random Forest model.
    model = Pipeline([
        ("preprocessing", preprocessing),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=120,
                max_depth=18,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    print(f"\nTraining {run_label} ...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # 8. Subdivision-level error analysis.
    subdivision_results = test[["subdivision_clean"]].copy()

    subdivision_results["actual_hours"] = y_test.values
    subdivision_results["predicted_hours"] = predictions

    subdivision_results["absolute_error"] = (
        subdivision_results["actual_hours"]
        - subdivision_results["predicted_hours"]
    ).abs()

    subdivision_report = (
        subdivision_results
        .groupby("subdivision_clean")
        .agg(
            test_records=("absolute_error", "count"),
            MAE_hours=("absolute_error", "mean"),
            P90_error_hours=(
                "absolute_error",
                lambda values: values.quantile(0.90),
            ),
        )
        .reset_index()
        .sort_values("MAE_hours", ascending=False)
    )

    print("\nSUBDIVISION-LEVEL ERROR ANALYSIS")
    print(subdivision_report.round(2).to_string(index=False))

    Path("reports").mkdir(exist_ok=True)

    report_name = run_label + "_subdivision_errors.csv"
    report_path = Path("reports") / report_name

    subdivision_report.to_csv(report_path, index=False)

    print(f"Subdivision report saved: {report_path}")

    # 9. Calculate model metrics.
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    p90 = np.percentile(np.abs(y_test - predictions), 90)

    # 10. Calculate the median baseline on the same split.
    overall_median = y_train.median()

    category_medians = train.groupby(
        "nature_clean"
    )["resolution_hours"].median()

    baseline_predictions = (
        test["nature_clean"]
        .map(category_medians)
        .fillna(overall_median)
    )

    baseline_mae = mean_absolute_error(y_test, baseline_predictions)
    baseline_rmse = np.sqrt(
        mean_squared_error(y_test, baseline_predictions)
    )

    print(f"\nTraining records: {len(train)}")
    print(f"Testing records: {len(test)}")
    print(f"Random Forest MAE: {mae:.2f} hours")
    print(f"Random Forest RMSE: {rmse:.2f} hours")
    print(f"Random Forest P90 error: {p90:.2f} hours")
    print(f"Median baseline MAE: {baseline_mae:.2f} hours")
    print(f"Median baseline RMSE: {baseline_rmse:.2f} hours")

    improvement = (
        (baseline_mae - mae) / baseline_mae * 100
        if baseline_mae else 0
    )

    print(f"MAE improvement over baseline: {improvement:.2f}%")

    # 11. Record the experiment in MLflow.
    run_id = log_model_run(
        experiment_name=RESOLUTION_EXPERIMENT,
        run_name=run_label,
        model_type="Random Forest Regressor",
        params={
            "n_estimators": 120,
            "max_depth": 18,
            "min_samples_leaf": 5,
            "split_method": "Chronological 80/20",
            "features": "nature, subdivision, customer category, mode, intake time",
            "batch_closures_included": run_label.endswith("including_batch"),
        },
        metrics={
            "MAE_hours": float(mae),
            "RMSE_hours": float(rmse),
            "P90_absolute_error_hours": float(p90),
            "median_baseline_MAE_hours": float(baseline_mae),
            "median_baseline_RMSE_hours": float(baseline_rmse),
            "MAE_improvement_percent": float(improvement),
            "test_records": float(len(test)),
            "train_records": float(len(train)),
        },
        data_version="clean_dockets_30475_phase1",
        extra_tags={
            "evaluation": "chronological_holdout",
            "sensitivity": run_label,
        },
    )

    print(f"MLflow run ID: {run_id}")


# 12. Run with and without flagged batch closures.
print(f"Valid mapped closed records: {len(df)}")

run_random_forest(
    df,
    "random_forest_including_batch",
)

without_batch = df[
    ~df["is_batch_closed"].fillna(False)
].copy()

run_random_forest(
    without_batch,
    "random_forest_excluding_batch",
)

print("\nBoth Random Forest experiments completed.")
