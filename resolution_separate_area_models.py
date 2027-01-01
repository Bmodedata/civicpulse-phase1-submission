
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
CLASSIFICATION_PATH = "data/warehouse/subdivision_classification.csv"

# 1. Load the prepared complaint data.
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

# 2. Load Phase 1 subdivision classifications.
classification = pd.read_csv(CLASSIFICATION_PATH)

df = df.merge(
    classification,
    on="subdivision_clean",
    how="left",
    validate="many_to_one",
)

# 3. Keep valid closed complaints with a known classification.
df = df[
    (df["status"] == "CLOSED")
    & (df["area_classification"].notna())
    & (df["logged_ts"].notna())
    & (df["closed_ts"].notna())
    & (df["closed_ts"] >= df["logged_ts"])
    & (df["nature_clean"].notna())
].copy()

df["resolution_hours"] = (
    df["closed_ts"] - df["logged_ts"]
).dt.total_seconds() / 3600

df = df[df["resolution_hours"] >= 0].copy()

# 4. Create intake-time features only.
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

feature_columns = categorical_features + numeric_features

for col in categorical_features:
    df[col] = df[col].fillna("UNKNOWN").astype(str).str.strip()
    df[col] = df[col].replace("", "UNKNOWN")

df = df.sort_values("logged_ts").reset_index(drop=True)

Path("reports").mkdir(exist_ok=True)


def train_area_model(data, area, batch_label):

    run_label = f"{area.lower()}_random_forest_{batch_label}"

    # 5. Chronological 80/20 split within this area.
    data = data.sort_values("logged_ts").reset_index(drop=True)

    split_index = int(len(data) * 0.8)

    train = data.iloc[:split_index].copy()
    test = data.iloc[split_index:].copy()

    if len(train) == 0 or len(test) == 0:
        print(f"Insufficient records for {run_label}. Skipping.")
        return

    X_train = train[feature_columns]
    X_test = test[feature_columns]

    y_train = train["resolution_hours"]
    y_test = test["resolution_hours"]

    # 6. Preprocess features.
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

    # 7. Train the Random Forest model.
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

    # 8. Calculate Random Forest metrics.
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    p90 = np.percentile(np.abs(y_test - predictions), 90)

    # 9. Calculate median baseline using training data only.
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

    improvement = (
        (baseline_mae - mae) / baseline_mae * 100
        if baseline_mae else 0
    )

    print(f"Training records: {len(train)}")
    print(f"Testing records: {len(test)}")
    print(f"Random Forest MAE: {mae:.2f} hours")
    print(f"Random Forest RMSE: {rmse:.2f} hours")
    print(f"Random Forest P90 error: {p90:.2f} hours")
    print(f"Median baseline MAE: {baseline_mae:.2f} hours")
    print(f"Median baseline RMSE: {baseline_rmse:.2f} hours")
    print(f"MAE improvement: {improvement:.2f}%")

    # 10. Save individual test predictions for analysis.
    prediction_report = test[
        [
            "subdivision_clean",
            "classification_status",
            "nature_clean",
            "logged_ts",
        ]
    ].copy()

    prediction_report["actual_hours"] = y_test.values
    prediction_report["predicted_hours"] = predictions
    prediction_report["absolute_error"] = np.abs(
        prediction_report["actual_hours"]
        - prediction_report["predicted_hours"]
    )

    prediction_report.to_csv(
        f"reports/{run_label}_predictions.csv",
        index=False,
    )

    # 11. Save subdivision-level errors.
    subdivision_report = (
        prediction_report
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

    subdivision_report.to_csv(
        f"reports/{run_label}_subdivision_errors.csv",
        index=False,
    )

    # 12. Log the experiment in MLflow.
    run_id = log_model_run(
        experiment_name=RESOLUTION_EXPERIMENT,
        run_name=run_label,
        model_type="Random Forest Regressor",
        params={
            "area_model": area,
            "n_estimators": 120,
            "max_depth": 18,
            "min_samples_leaf": 5,
            "split_method": "Chronological 80/20 within area",
            "features": "nature, subdivision, customer category, mode, intake time",
            "batch_closures_included": batch_label == "including_batch",
            "classification_source": "Phase 1 documented subdivision lookup",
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
            "area": area,
            "sensitivity": batch_label,
            "provisional_urban_included": "Umred, Katol, Saoner",
        },
    )

    print(f"MLflow run ID: {run_id}")
    print(f"Prediction report saved for {run_label}.")


# 13. Run separate models with and without batch closures.
print("Total classified closed records:", len(df))

for area in ["Rural", "Urban"]:

    area_data = df[
        df["area_classification"] == area
    ].copy()

    print(f"\n{'=' * 55}")
    print(f"{area.upper()} MODEL")
    print(f"Records: {len(area_data)}")
    print("Subdivision counts:")
    print(area_data["subdivision_clean"].value_counts().to_string())

    train_area_model(
        area_data,
        area,
        "including_batch",
    )

    without_batch = area_data[
        ~area_data["is_batch_closed"].fillna(False)
    ].copy()

    train_area_model(
        without_batch,
        area,
        "excluding_batch",
    )

print("\nSeparate Rural and Urban model evaluations completed.")
