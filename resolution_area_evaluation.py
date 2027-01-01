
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

DATA_PATH = "data/warehouse/clean_dockets.parquet"
CLASSIFICATION_PATH = "data/warehouse/subdivision_classification.csv"

# 1. Load complaint data.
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

# 2. Load the documented Phase 1 classification.
classification = pd.read_csv(CLASSIFICATION_PATH)

df = df.merge(
    classification,
    on="subdivision_clean",
    how="left",
    validate="many_to_one",
)

# 3. Keep valid closed records.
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

# 4. Create intake-time features.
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


def evaluate_area(data, run_label):

    # 5. Use the same chronological 80/20 split.
    split_index = int(len(data) * 0.8)
    train = data.iloc[:split_index].copy()
    test = data.iloc[split_index:].copy()

    X_train = train[feature_columns]
    X_test = test[feature_columns]

    y_train = train["resolution_hours"]
    y_test = test["resolution_hours"]

    # 6. Train the same Random Forest model.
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

    print(f"\nTraining evaluation: {run_label}")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results = test[
        [
            "subdivision_clean",
            "area_classification",
            "classification_status",
        ]
    ].copy()

    results["actual_hours"] = y_test.values
    results["predicted_hours"] = predictions
    results["absolute_error"] = (
        results["actual_hours"] - results["predicted_hours"]
    ).abs()

    # 7. Overall rural/urban performance.
    area_report = (
        results.groupby(
            "area_classification",
            as_index=False,
        )
        .agg(
            test_records=("absolute_error", "count"),
            MAE_hours=("absolute_error", "mean"),
            RMSE_hours=(
                "absolute_error",
                lambda x: np.sqrt(np.mean(x ** 2)),
            ),
            P90_error_hours=(
                "absolute_error",
                lambda x: x.quantile(0.90),
            ),
        )
    )

    # 8. Separate confirmed, provisional and documented classifications.
    status_report = (
        results.groupby(
            ["area_classification", "classification_status"],
            as_index=False,
        )
        .agg(
            test_records=("absolute_error", "count"),
            MAE_hours=("absolute_error", "mean"),
            P90_error_hours=(
                "absolute_error",
                lambda x: x.quantile(0.90),
            ),
        )
    )

    print("\nRURAL VS URBAN MODEL PERFORMANCE")
    print(area_report.round(2).to_string(index=False))

    print("\nCLASSIFICATION STATUS PERFORMANCE")
    print(status_report.round(2).to_string(index=False))

    # 9. Save reports.
    Path("reports").mkdir(exist_ok=True)

    area_report.to_csv(
        f"reports/{run_label}_area_errors.csv",
        index=False,
    )

    status_report.to_csv(
        f"reports/{run_label}_classification_status_errors.csv",
        index=False,
    )

    print(f"\nReports saved for {run_label}.")


print("Mapped closed records:", len(df))
print("\nClassification counts:")
print(
    df.groupby(
        ["area_classification", "classification_status"]
    ).size().to_string()
)

# 10. Evaluate with and without flagged batch closures.
evaluate_area(df, "area_evaluation_including_batch")

without_batch = df[
    ~df["is_batch_closed"].fillna(False)
].copy()

evaluate_area(without_batch, "area_evaluation_excluding_batch")

print("\nRural/urban evaluation completed.")
